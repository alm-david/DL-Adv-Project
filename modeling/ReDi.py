from typing import NamedTuple, Optional

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn

from modeling.SiT import PatchEmbedding, SiT, apply_cfg

# The subclasses reuse SiT's layers but deliberately change the signature and return type
# of `__call__` / `forward_with_cfg` (extra inputs, extra outputs), so they are not drop-in
# substitutes for SiT. That is harmless at runtime; this silences the type checker's
# (Pylance / pyright) override check for this file:
# pyright: reportIncompatibleMethodOverride=false

# ---- utility functions ----

def _duplicate_first_half(a):
    half = a[: len(a) // 2]
    return jnp.concatenate([half, half], axis=0)

# ---- PCA ----

class PCA(NamedTuple):
    """A fitted PCA projection, as returned by `ReDi.fit_pca`."""
    mean: jax.Array                 # (C,) feature mean
    components: jax.Array           # (K, C) orthonormal principal axes, largest variance first
    scale: jax.Array                # (K,) projected coordinates are divided by this (ones if not normalized)
    explained_variance: jax.Array   # (K,) variance of the data along each axis, before scaling


def pca_transform(pca: PCA, features):
    """(..., C) -> (..., K)"""
    return (features - pca.mean) @ pca.components.T / pca.scale


def pca_inverse(pca: PCA, z):
    """(..., K) -> (..., C), the best rank-K reconstruction."""
    return (z * pca.scale) @ pca.components + pca.mean


def save_pca(path: str, pca: PCA):
    np.savez(path, mean=np.asarray(pca.mean), components=np.asarray(pca.components),
             scale=np.asarray(pca.scale), explained_variance=np.asarray(pca.explained_variance))


def load_pca(path: str) -> PCA:
    with np.load(path) as f:
        return PCA(**{k: jnp.asarray(f[k]) for k in PCA._fields})


@jax.jit
def _sum_and_outer(x):
    return jnp.sum(x, axis=0), x.T @ x

# ---- ReDi ----

class ReDi(SiT):
    """
    Joint image-representation generation (ReDi, arXiv:2504.16064, Sec. 3.2-3.5, App. A.2).
    Written from the paper only. The model takes the noised VAE latent x_t and the noised,
    PCA-reduced visual representation z_t (same spatial size as x_t) and predicts a
    velocity for each:

        L = ||v_x - target_x||^2 + lambda_z * ||v_z - target_z||^2,  lambda_z = 1   (Eq. 18)

    Token fusion (Sec. 3.3):
      merge_tokens=True   embeddings are summed, h = x W_x + z W_z            (Eq. 7, paper default)
      merge_tokens=False  embeddings are concatenated along the sequence      (Eq. 9)

    PCA (Sec. 3.4). ReDi does not diffuse the raw encoder features but their first
    `z_channels` principal components (the paper: 8 components of DINOv2-B). The projection
    is fitted once on features from the training set and then stays fixed. It is not a
    network parameter: `fit_pca` returns it and you keep it next to the params.
    With the files written by encode_data.py:

        model = ReDi(**SiT_configs["SiT-B/2"], num_classes=101, z_channels=8)
        tokens = np.load("data/food101/train_dinov2_s.npy", mmap_mode="r")   # [N, 257, 384], token 0 = class token
        pca = model.fit_pca(tokens[i:i + 256, 1:] for i in range(0, len(tokens), 256))   # pre-fit, streaming
        save_pca("data/food101/dinov2_s_pca8.npz", pca)                      # later: pca = load_pca(path)

        z0 = model.features_to_z(pca, tokens[idx, 1:])   # (B, 8, 32, 32), the `z` of `redi_loss`
        feats_hat = model.z_to_features(pca, z)          # (B, 32, 32, 384), e.g. for visualisation

    These three methods need no params and are called directly on the model object.

    For Representation Guidance (Sec. 3.5), zero out z_t with probability p_drop (0.2)
    during training and set lambda_z = 0 for those samples (`redi_loss(z_drop_prob=0.2)`).
    """
    z_channels: int = 8          # channels of z_t, i.e. number of PCA components
    merge_tokens: bool = True

    def setup(self):
        super().setup()
        # Modality-specific embedding W_emb^z and prediction head W_dec^z.
        self.z_embedder = PatchEmbedding(self.patch_size, self.hidden_size, bias=True)
        # o_t W_dec^z (Eq. 8, 10): z shares SiT's adaLN final norm and gets its own
        # zero-initialized linear head. This matches the paper's unchanged parameter counts.
        self.z_final_linear = nn.Dense(
            self.patch_size * self.patch_size * self.z_channels,
            kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros,
        )

    # ---------------------------------------------------------------------------
    # PCA pre-fitting and conversion between encoder features and z. `nn.nowrap`
    # marks them as plain helpers that work on the model object without params.
    # jax does the heavy lifting; numpy is used only where float64 is needed
    # (accumulating the covariance over millions of tokens, the eigendecomposition).
    # ---------------------------------------------------------------------------

    @nn.nowrap
    def fit_pca(self, features, normalize: str = "none", chunk_size: int = 65536) -> PCA:
        """
        Fit the PCA with `z_channels` components.

        features: one array (..., C) of encoder patch tokens, or any iterable of such arrays
            (a list, or a generator over the training set, so the features never have to fit
            in memory). Pass patch tokens only, no class or register tokens.
        normalize: how to scale the projected coordinates. The paper is silent on this.
            "none"       plain PCA projection (default, the literal reading of the paper)
            "global"     divide all components by one constant so their average variance is 1
            "component"  divide each component by its own standard deviation (whitening)
            The components of a raw projection can have a standard deviation far from 1, while
            the diffusion noise has exactly 1: check `explained_variance` before choosing.
        """
        if normalize not in ("none", "global", "component"):
            raise ValueError(f"unknown normalize={normalize!r}")
        batches = [features] if hasattr(features, "shape") else features
        count = 0
        total: Optional[np.ndarray] = None       # (C,) float64 sum of the vectors
        outer: Optional[np.ndarray] = None       # (C, C) float64 sum of their outer products
        for batch in batches:
            x = jnp.asarray(batch, jnp.float32)
            x = x.reshape(-1, x.shape[-1])
            if total is None or outer is None:
                total = np.zeros(x.shape[-1], np.float64)
                outer = np.zeros((x.shape[-1], x.shape[-1]), np.float64)
            for start in range(0, x.shape[0], chunk_size):
                s, o = _sum_and_outer(x[start:start + chunk_size])
                total += np.asarray(s, np.float64)
                outer += np.asarray(o, np.float64)
            count += x.shape[0]
        if total is None or outer is None or count < 2:
            raise ValueError("fit_pca needs at least two feature vectors")

        mean = total / count
        cov = (outer - count * np.outer(mean, mean)) / (count - 1)
        eigval, eigvec = np.linalg.eigh(cov)                              # ascending
        order = np.argsort(eigval)[::-1][:self.z_channels]
        var = np.maximum(eigval[order], 0.0)
        comps = eigvec[:, order].T                                        # (K, C)
        # Fix the sign so results are reproducible: largest-magnitude entry of each axis is positive.
        comps = comps * np.sign(comps[np.arange(len(comps)), np.argmax(np.abs(comps), axis=1)])[:, None]
        if normalize == "none":
            scale = np.ones_like(var)
        elif normalize == "global":
            scale = np.full_like(var, np.sqrt(var.mean()))
        else:
            scale = np.sqrt(var)
        return PCA(*(jnp.asarray(a, jnp.float32) for a in (mean, comps, scale, var)))

    @nn.nowrap
    def features_to_z(self, pca: PCA, features):
        """
        Encoder patch features -> clean representation z_0 for this model.
        features: (N, h, w, C), or (N, T, C) with a square token grid (patch tokens only)
        returns: (N, z_channels, input_size, input_size); PCA first, then bilinear resizing
                 to the latent resolution, as in the paper (Sec. 4.1).
        """
        assert pca.components.shape[0] == self.z_channels, "PCA was fitted for a different z_channels"
        features = jnp.asarray(features, jnp.float32)
        if features.ndim == 3:
            n, t, c = features.shape
            g = int(round(t ** 0.5))
            assert g * g == t, "token grid is not square: drop the class token, or pass (N, h, w, C)"
            features = features.reshape(n, g, g, c)
        z = pca_transform(pca, features)                                  # (N, h, w, K)
        z = jax.image.resize(z, (z.shape[0], self.input_size, self.input_size, z.shape[-1]), method="bilinear")
        return jnp.transpose(z, (0, 3, 1, 2))                             # (N, K, H, W)

    @nn.nowrap
    def z_to_features(self, pca: PCA, z):
        """(N, z_channels, H, W) generated representation -> (N, H, W, C) features in the encoder's space."""
        return pca_inverse(pca, jnp.transpose(z, (0, 2, 3, 1)))

    # ---------------------------------------------------------------------------
    # Network
    # ---------------------------------------------------------------------------

    def __call__(self, x, t, y, z, train: bool = False):
        """
        z: (N, z_channels, H, W) noised visual representation.
        Returns (model_out, z_out): (N, C, H, W) and (N, z_channels, H, W).
        """
        assert z.shape[2:] == x.shape[2:], "z must have the same spatial size as x"
        num_patches = self.pos_embed.shape[1]
        x = self.embed_inputs(x)                                   # (N, T, D), includes pos_embed
        z = self.z_embedder(z)                                     # (N, T, D)
        if self.merge_tokens:
            h = x + z                                              # (N, T, D)
        else:
            # Paper is silent on positions for separate tokens; our choice: both
            # modalities share the same spatial positional embedding.
            h = jnp.concatenate([x, z + self.pos_embed], axis=1)   # (N, 2T, D)
        c = self.embed_condition(t, y, train)                      # (N, D)
        h = self.apply_blocks(h, c)
        hx, hz = (h, h) if self.merge_tokens else (h[:, :num_patches], h[:, num_patches:])
        z_out = self.z_final_linear(self.final_layer.normalize(hz, c))  # (N, T, patch_size ** 2 * z_channels)
        z_out = self.unpatchify(z_out, channels=self.z_channels)
        return self.decode(hx, c), z_out

    def forward_with_cfg(self, x, t, y, z, cfg_scale):
        """
        Batched classifier-free guidance applied to the VAE latents only (Sec. 4.1):
        the z prediction is taken from the class-conditional pass. `x` and `z` are
        taken from the first half. Returns (model_out, z_out).
        """
        model_out, z_out = self(_duplicate_first_half(x), t, y, _duplicate_first_half(z), train=False)
        return apply_cfg(model_out, cfg_scale, channels=3), _duplicate_first_half(z_out)

    def forward_with_rep_guidance(self, x, t, y, z, rep_scale):
        """
        Representation Guidance (Eq. 13), no batch duplication needed by the caller:

            v_hat = v(x_t, t) + w_r * (v(x_t, z_t, t) - v(x_t, t)),   v(x_t, t) := v(x_t, 0, t)

        Returns (model_out, z_out). Eq. 13 is derived for the score w.r.t. x_t, so it is
        applied to the image prediction; z_out comes from the z-conditioned pass.
        The paper reports this separately from classifier-free guidance.
        """
        n = len(x)
        model_out, z_out = self(
            jnp.concatenate([x, x], axis=0),
            jnp.concatenate([t, t], axis=0),
            jnp.concatenate([y, y], axis=0),
            jnp.concatenate([z, jnp.zeros_like(z)], axis=0),
            train=False,
        )
        with_z, without_z = model_out[:n], model_out[n:]
        return without_z + rep_scale * (with_z - without_z), z_out[:n]
