import jax.numpy as jnp
import flax.linen as nn

from modeling.SiT import SiT, apply_cfg

# The subclasses reuse SiT's layers but deliberately change the signature and return type
# of `__call__` / `forward_with_cfg` (extra inputs, extra outputs), so they are not drop-in
# substitutes for SiT. That is harmless at runtime; this silences the type checker's
# (Pylance / pyright) override check for this file:
# pyright: reportIncompatibleMethodOverride=false

# ---- utility functions ----

def _duplicate_first_half(a):
    half = a[: len(a) // 2]
    return jnp.concatenate([half, half], axis=0)

# ---- projection head ----

class ProjectionHead(nn.Module):
    """
    Trainable projection h_phi of hidden states into the target representation space:
    "three-layer MLP with SiLU activations" (REPA, App. D).
    """
    hidden_dim: int
    out_dim: int

    def setup(self):
        self.fc1 = nn.Dense(self.hidden_dim)
        self.fc2 = nn.Dense(self.hidden_dim)
        self.fc3 = nn.Dense(self.out_dim)

    def __call__(self, x):
        x = nn.silu(self.fc1(x))
        x = nn.silu(self.fc2(x))
        return self.fc3(x)
    
# ---- REPA ----

class REPA(SiT):
    """
    SiT with REPresentation Alignment (Sec. 3.3): the tokens after block
    `encoder_depth` are projected by an MLP and returned, to be aligned patch-wise
    with the features y* = f(x*) of a pretrained encoder:

        L = L_velocity + lambda * L_REPA,   L_REPA = -mean_n sim(y*[n], proj[n])   (Eq. 8-9)

    Paper defaults: lambda = 0.5, cosine similarity, alignment depth 8 (4 for SiT-B),
    DINOv2-S targets (z_dim = 384).
    """

    encoder_depth: int = 4      # "alignment depth": tokens are taken after this many blocks
    z_dim: int = 384            # embedding dimension D of the target encoder
    projector_dim: int = 1024   # width of the MLP's hidden layers. Paper is silent, our choice.
    

    def setup(self):
        super().setup()
        self.projector = ProjectionHead(self.projector_dim, self.z_dim)

    def __call__(self, x, t, y, train: bool = False):
        """
        Returns (model_out, proj):
        model_out: (N, C, H, W) as in SiT
        proj: (N, T, z_dim) projected hidden states for the alignment loss. Only needed
              in training; when unused it is dead code that `jax.jit` removes.
        """
        x = self.embed_inputs(x)                                   # (N, T, D)
        c = self.embed_condition(t, y, train)                      # (N, D)
        x = self.apply_blocks(x, c, stop=self.encoder_depth)
        proj = self.projector(x)                                   # (N, T, z_dim)
        x = self.apply_blocks(x, c, start=self.encoder_depth)
        return self.decode(x, c), proj

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """As `SiT.forward_with_cfg`; returns only the guided model output."""
        model_out, _ = self(_duplicate_first_half(x), t, y, train=False)
        return apply_cfg(model_out, cfg_scale, channels=3)

        


        
        
        
        