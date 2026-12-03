import jax.numpy as jnp
import flax.linen as nn

from modeling.SiT import SiT, apply_cfg
from modeling.REPA import REPA

# The subclasses reuse SiT's layers but deliberately change the signature and return type
# of `__call__` / `forward_with_cfg` (extra inputs, extra outputs), so they are not drop-in
# substitutes for SiT. That is harmless at runtime; this silences the type checker's
# (Pylance / pyright) override check for this file:
# pyright: reportIncompatibleMethodOverride=false

# ---- utility functions ----

def _duplicate_first_half(a):
    half = a[: len(a) // 2]
    return jnp.concatenate([half, half], axis=0)

# ---- REG ----

class REG(REPA):
    """
    Representation Entanglement for Generation (Sec. 3.2). On top of REPA, the noised
    class token of the vision encoder, cls_t = alpha_t cls* + sigma_t eps_cls (Eq. 8), is
    embedded by a linear layer and prepended to the patch tokens: h_t = [cls'_t; z'_t].
    The model predicts a velocity for the latents and for the class token:

        L = ||v_z - target_z||^2 + beta * ||v_cls - target_cls||^2 + lambda * L_REPA   (Eq. 10-11)

    where L_REPA aligns all N+1 projected tokens with [cls*; f*]. Paper defaults:
    beta = 0.03, lambda = 0.5. At inference cls_t starts from Gaussian noise and is
    denoised jointly with the latents.
    """

    def setup(self):
        super().setup()
        # "the class token cls_t is projected into the same embedding space via a linear layer"
        self.cls_embedder = nn.Dense(self.hidden_size)
        # Paper is silent on the class-token output head. Its parameter counts (Tab. 4, 12: about +2M over SiT-XL/2) fit a single linear layer, so: the class token shares SiT's adaLN final norm and gets its own linear projection back to z_dim.
        self.cls_final_linear = nn.Dense(self.z_dim)

    def __call__(self, x, t, y, cls_token, train: bool = False):
        """
        cls_token: (N, z_dim) noised class token.
        Returns (model_out, cls_out, proj):
        model_out: (N, C, H, W) velocity for the latents
        cls_out: (N, z_dim) velocity for the class token
        proj: (N, 1 + T, z_dim) projected hidden states, class token first
        """
        x = self.embed_inputs(x)                                   # (N, T, D)
        # Paper is silent on a positional embedding for the class token; none is added.
        cls = self.cls_embedder(cls_token)[:, None, :]             # (N, 1, D)
        x = jnp.concatenate([cls, x], axis=1)                      # (N, 1 + T, D)
        c = self.embed_condition(t, y, train)                      # (N, D)
        x = self.apply_blocks(x, c, stop=self.encoder_depth)
        proj = self.projector(x)                                   # (N, 1 + T, z_dim)
        x = self.apply_blocks(x, c, start=self.encoder_depth)
        cls_out = self.cls_final_linear(self.final_layer.normalize(x[:, :1], c)[:, 0])  # (N, z_dim)
        return self.decode(x[:, 1:], c), cls_out, proj

    def forward_with_cfg(self, x, t, y, cls_token, cfg_scale):
        """
        Batched classifier-free guidance; `x` and `cls_token` are taken from the first half.
        Returns (model_out, cls_out). Paper is silent on how guidance treats the class token;
        my choice: latents as in SiT, class-token velocity guided with the same scale.
        """
        model_out, cls_out, _ = self(
            _duplicate_first_half(x), t, y, _duplicate_first_half(cls_token), train=False
        )
        return apply_cfg(model_out, cfg_scale, channels=3), apply_cfg(cls_out, cfg_scale, channels=None)
    
    