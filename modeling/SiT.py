"""
    SiT backbone
    
    Reimplementation of https://github.com/willisma/SiT/blob/main/models.py in JAX/Flax
    
    x_0 noise
    x_1 data

"""

import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.linen.initializers import xavier_uniform
from typing import Optional

# --- MLP ---

class MLP(nn.Module):
    """
    MLP as used in Vision Transformer (timm.layers.Mlp) with GELU(approximate="tanh").
    """
    hidden_features: int
    out_features: int

    def setup(self):
        self.fc1 = nn.Dense(self.hidden_features, kernel_init=xavier_uniform())
        self.fc2 = nn.Dense(self.out_features, kernel_init=xavier_uniform())

    def __call__(self, x):
        x = self.fc1(x)
        x = nn.gelu(x, approximate=True)
        x = self.fc2(x)
        return x
    
# --- apply CFG ---

def apply_cfg(model_out, cfg_scale, channels: Optional[int] = 3):
    """
    Classifier-free guidance on a batch laid out as [conditional half; unconditional half].
    Guidance is applied to the first `channels` channels (axis 1) and the result is written
    to both halves; the remaining channels are passed through. `channels=None` guides all.
    """
    # For exact reproducibility reasons, SiT applies classifier-free guidance on only
    # three channels by default. The standard approach to cfg applies it to all channels
    # (`channels=None`, or `channels=in_channels`).
    if channels is None:
        channels = model_out.shape[1]
    eps, rest = model_out[:, :channels], model_out[:, channels:]
    cond_eps, uncond_eps = jnp.split(eps, 2, axis=0)
    half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
    eps = jnp.concatenate([half_eps, half_eps], axis=0)
    return jnp.concatenate([eps, rest], axis=1)

# --- Adaptive Normalization ---

def modulate(x, shift, scale):
    return x * (1 + scale[:, None, :]) + shift[:, None, :]

# --- Initialization Functions ---

def normal_init(stddev=0.02):
    return nn.initializers.normal(stddev)

# --- Time and Label Embedding ---

class TimestepEmbedding(nn.Module): 
    hidden_size: int
    freq_embedding_size: int = 256
    
    def setup(self):
        self.fc1 = nn.Dense(self.hidden_size, use_bias = True, kernel_init=normal_init())
        self.fc2 = nn.Dense(self.hidden_size, use_bias = True, kernel_init=normal_init())
    
    @staticmethod
    def timestep_embedding(t, dim, max_period=10000): 
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element. These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2 
        freqs = jnp.exp(
            -jnp.log(max_period) * jnp.arange(0, half, dtype=jnp.float32) / half
        )
        args = t[:, None] * freqs[None]
        embedding = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
        if dim % 2:
            embedding = jnp.concatenate([embedding, jnp.zeros_like(embedding[:, :1])], axis=-1)
        return embedding
        
    def __call__(self, t):
        t_freq = self.timestep_embedding(t, self.freq_embedding_size)
        x = self.fc1(t_freq)
        x = nn.silu(x)
        x = self.fc2(x)
        return x
    
class LabelEmbedding(nn.Module):
    num_classes: int
    hidden_size: int
    dropout_prob: float
    
    def setup(self):
        use_cfg_embedding = int(self.dropout_prob > 0)
        self.embedding_table = nn.Embed(self.num_classes + use_cfg_embedding, self.hidden_size, embedding_init=normal_init())
        
    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable CFG
        """
        if force_drop_ids is None:
            rng = self.make_rng("dropout")
            drop_ids = jax.random.uniform(rng, (labels.shape[0],)) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = jnp.where(drop_ids, self.num_classes, labels)
        return labels
        
    def __call__(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (use_dropout and train) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids=force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings

# --- Patch Embedding ---

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = jnp.arange(grid_size, dtype=jnp.float32)
    grid_w = jnp.arange(grid_size, dtype=jnp.float32)
    grid = jnp.meshgrid(grid_w, grid_h)  # here w goes first
    grid = jnp.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = jnp.concatenate([jnp.zeros([extra_tokens, embed_dim], pos_embed.dtype), pos_embed], axis=0)
    return pos_embed

def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = jnp.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    # The reference computes this table in float64 and casts to float32 afterwards. JAX
    # defaults to float32, so the table is computed in float32 directly (differences ~1e-6).
    omega = jnp.arange(embed_dim // 2, dtype=jnp.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = jnp.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = jnp.sin(out)  # (M, D/2)
    emb_cos = jnp.cos(out)  # (M, D/2)

    emb = jnp.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

class PatchEmbedding(nn.Module):
    """
    2D image to patch embedding (timm.layers.PatchEmbed with flatten=True, no norm).
    """
    
    patch_size: int
    embed_dim: int
    bias: bool = True
    
    def setup(self):
        self.proj = nn.Conv(
            features=self.embed_dim,
            kernel_size=(self.patch_size, self.patch_size),
            strides=(self.patch_size, self.patch_size),
            padding="VALID",
            use_bias=self.bias
        )
    
    def __call__(self, x):
        # x: [B, C, H, W] as in PyTorch, flax convs are channel-last
        x = jnp.transpose(x, (0, 2, 3, 1))  # [B, H, W, C]
        x = self.proj(x)  # [B, H/P, W/P, D]
        x = x.reshape(x.shape[0], -1, self.embed_dim)  # [B, T, D]
        return x

# --- Core Model ---

class SiTBlock(nn.Module):
    """
    A SiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    hidden_size: int
    num_heads: int
    mlp_ratio: float = 4.0

    def setup(self):
        self.norm1 = nn.LayerNorm(epsilon=1e-6, use_scale=False, use_bias=False, use_fast_variance=False)
        
        # timm's Attention(hidden_size, num_heads, qkv_bias=True): plain multi-head self-attention.
        self.attn = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, qkv_features=self.hidden_size, out_features=self.hidden_size,
            use_bias=True)
        
        self.norm2 = nn.LayerNorm(epsilon=1e-6, use_scale=False, use_bias=False, use_fast_variance=False)
        
        mlp_hidden_dim = int(self.hidden_size * self.mlp_ratio)
        self.mlp = MLP(hidden_features=mlp_hidden_dim, out_features=self.hidden_size)
        
        # nn.Sequential(SiLU, Linear) -> `adaLN_modulation.1` in the state_dict. Zero-initialized.
        self.adaLN_modulation_1 = nn.Dense(6 * self.hidden_size, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)

    def __call__(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(
            self.adaLN_modulation_1(nn.silu(c)), 6, axis=1
        )
        x = x + gate_msa[:, None, :] * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp[:, None, :] * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
    
class FinalLayer(nn.Module):
    """
    The final layer of SiT.
    """
    hidden_size: int
    patch_size: int
    out_channels: int

    def setup(self):
        self.norm_final = nn.LayerNorm(epsilon=1e-6, use_scale=False, use_bias=False, use_fast_variance=False)
        # Output layers are zero-initialized.
        self.linear = nn.Dense(
            self.patch_size * self.patch_size * self.out_channels, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros
        )
        self.adaLN_modulation_1 = nn.Dense(2 * self.hidden_size, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)
    
    def normalize(self, x, c):
        shift, scale = jnp.split(self.adaLN_modulation_1(nn.silu(c)), 2, axis=1)
        return modulate(self.norm_final(x), shift, scale)

    def __call__(self, x, c):
        x = self.normalize(x, c)
        x = self.linear(x)
        return x

class SiT(nn.Module):
    input_size: int = 32
    patch_size: int = 2
    in_channels: int = 4
    hidden_size: int = 1152
    depth: int = 28
    num_heads: int = 16
    mlp_ratio: float = 4.0
    class_dropout_prob: float = 0.1
    num_classes: int = 1000
    learn_sigma: bool = True

    @property
    def out_channels(self):
        return self.in_channels * 2 if self.learn_sigma else self.in_channels
    
    def setup(self):
        self.x_embedder = PatchEmbedding(self.patch_size, self.hidden_size, bias=True)
        self.t_embedder = TimestepEmbedding(self.hidden_size)
        self.y_embedder = LabelEmbedding(self.num_classes, self.hidden_size, self.class_dropout_prob)
        
        # Fixed (non-trainable) sin-cos embedding, stored as a constant instead of a parameter:
        grid_size = self.input_size // self.patch_size
        self.pos_embed = get_2d_sincos_pos_embed(self.hidden_size, grid_size)[None]

        self.blocks = [
            SiTBlock(self.hidden_size, self.num_heads, mlp_ratio=self.mlp_ratio) for _ in range(self.depth)
        ]
        self.final_layer = FinalLayer(self.hidden_size, self.patch_size, self.out_channels)
        
    def unpatchify(self, x, channels=None):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, C, H, W)
        `channels` defaults to `self.out_channels`.
        """
        c = self.out_channels if channels is None else channels
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = jnp.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(x.shape[0], c, h * p, w * p)
        return imgs

    # ---------------------------------------------------------------------------
    # The forward pass in four steps. Subclasses override or recombine these.
    # ---------------------------------------------------------------------------

    def embed_inputs(self, x):
        """(N, C, H, W) spatial inputs -> (N, T, D) tokens with positional embedding, T = H * W / patch_size ** 2."""
        assert x.shape[2] == x.shape[3] == self.input_size, (
            f"Input size {x.shape[2:]} doesn't match model ({self.input_size})."
        )
        return self.x_embedder(x) + self.pos_embed

    def embed_condition(self, t, y, train: bool = False):
        """Timesteps (N,) and class labels (N,) -> (N, D) conditioning vector for the adaLN layers."""
        t = self.t_embedder(t)                   # (N, D)
        y = self.y_embedder(y, train)            # (N, D)
        return t + y

    def apply_blocks(self, x, c, start=0, stop=None):
        """Run tokens (N, T, D) through `self.blocks[start:stop]`; T may differ from the number of patches."""
        for block in self.blocks[start:stop]:
            x = block(x, c)
        return x

    def decode(self, x, c):
        """Patch tokens (N, T, D) -> (N, in_channels, H, W) model output."""
        x = self.final_layer(x, c)               # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        if self.learn_sigma:
            x, _ = jnp.split(x, 2, axis=1)
        return x

    def __call__(self, x, t, y, train: bool = False):
        """
        Forward pass of SiT.
        x: (N, C, H, W) array of spatial inputs (images or latent representations of images)
        t: (N,) array of diffusion timesteps
        y: (N,) integer array of class labels
        train: enables label dropout (requires `rngs={"dropout": key}` in `apply`)
        """
        x = self.embed_inputs(x)                 # (N, T, D)
        c = self.embed_condition(t, y, train)    # (N, D)
        x = self.apply_blocks(x, c)              # (N, T, D)
        return self.decode(x, c)                 # (N, in_channels, H, W)

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of SiT, but also batches the unconditional forward pass for classifier-free guidance.
        Call with `model.apply(variables, x, t, y, cfg_scale, method="forward_with_cfg")`.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = jnp.concatenate([half, half], axis=0)
        model_out = self(combined, t, y, train=False)
        # Guidance on only three channels, as in the reference (see `apply_cfg`).
        return apply_cfg(model_out, cfg_scale, channels=3)

# ---- SiT Configs ----

SiT_configs = {
    'SiT-XL/2': dict(depth=28, hidden_size=1152, patch_size=2, num_heads=16),
    'SiT-XL/4': dict(depth=28, hidden_size=1152, patch_size=4, num_heads=16),
    'SiT-XL/8': dict(depth=28, hidden_size=1152, patch_size=8, num_heads=16),
    'SiT-L/2':  dict(depth=24, hidden_size=1024, patch_size=2, num_heads=16),
    'SiT-L/4':  dict(depth=24, hidden_size=1024, patch_size=4, num_heads=16),
    'SiT-L/8':  dict(depth=24, hidden_size=1024, patch_size=8, num_heads=16),
    'SiT-B/2':  dict(depth=12, hidden_size=768, patch_size=2, num_heads=12),
    'SiT-B/4':  dict(depth=12, hidden_size=768, patch_size=4, num_heads=12),
    'SiT-B/8':  dict(depth=12, hidden_size=768, patch_size=8, num_heads=12),
    'SiT-S/2':  dict(depth=12, hidden_size=384, patch_size=2, num_heads=6),
    'SiT-S/4':  dict(depth=12, hidden_size=384, patch_size=4, num_heads=6),
    'SiT-S/8':  dict(depth=12, hidden_size=384, patch_size=8, num_heads=6),
}

def SiT_XL_2(**kwargs):
    return SiT(**SiT_configs['SiT-XL/2'], **kwargs)

def SiT_XL_4(**kwargs):
    return SiT(**SiT_configs['SiT-XL/4'], **kwargs)

def SiT_XL_8(**kwargs):
    return SiT(**SiT_configs['SiT-XL/8'], **kwargs)

def SiT_L_2(**kwargs):
    return SiT(**SiT_configs['SiT-L/2'], **kwargs)

def SiT_L_4(**kwargs):
    return SiT(**SiT_configs['SiT-L/4'], **kwargs)

def SiT_L_8(**kwargs):
    return SiT(**SiT_configs['SiT-L/8'], **kwargs)

def SiT_B_2(**kwargs):
    return SiT(**SiT_configs['SiT-B/2'], **kwargs)

def SiT_B_4(**kwargs):
    return SiT(**SiT_configs['SiT-B/4'], **kwargs)

def SiT_B_8(**kwargs):
    return SiT(**SiT_configs['SiT-B/8'], **kwargs)

def SiT_S_2(**kwargs):
    return SiT(**SiT_configs['SiT-S/2'], **kwargs)

def SiT_S_4(**kwargs):
    return SiT(**SiT_configs['SiT-S/4'], **kwargs)

def SiT_S_8(**kwargs):
    return SiT(**SiT_configs['SiT-S/8'], **kwargs)