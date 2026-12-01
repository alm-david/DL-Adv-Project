# --------------------------------------------------------
# Training losses for SiT, REPA, REG and ReDi (flax models from models_flax*.py).
#
# The SiT loss follows the official SiT code (linear path, velocity prediction).
# The REPA / REG / ReDi losses are written from the papers only:
#   REPA arXiv:2410.06940 (Eq. 8-9), REG arXiv:2507.01467 (Eq. 8-11),
#   ReDi arXiv:2504.16064 (Eq. 17-18, Sec. 3.5).
# --------------------------------------------------------
"""
Every loss has the signature ``loss_fn(params, model, key, *batch, **weights)`` and
returns ``(loss, aux)`` where ``aux`` is a dict of the scalar terms, so it plugs into::

    (loss, aux), grads = jax.value_and_grad(sit_loss, has_aux=True)(params, model, key, x, y)

Pass a fresh ``key`` every step: it drives the timestep, the noise and label dropout.

Conventions (shared with sampling.py)
-------------------------------------
* Time runs from noise to data, as in the SiT code:  x_t = t * x_1 + (1 - t) * x_0,
  with x_1 the data, x_0 ~ N(0, I), t ~ U[0, 1], and velocity target x_1 - x_0.
  (The REPA and REG papers write the same path with t reversed.)
* Squared errors are averaged over all non-batch elements and then over the batch, as in
  the SiT code. The papers write unnormalized norms; with this reading the weights
  lambda / beta / lambda_z compare per-element means.
* `x` are clean latents in the scale the model should generate (e.g. SD-VAE latents
  times 0.18215); `y` are integer class labels.
"""

from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp

Aux = Dict[str, jax.Array]


#################################################################################
#                               Building blocks                                 #
#################################################################################

def mean_flat(a):
    """Mean over all non-batch dimensions: (N, ...) -> (N,)"""
    return jnp.mean(a.reshape(a.shape[0], -1), axis=1)


def sample_timesteps(key, n):
    """t ~ U[0, 1], shape (N,)."""
    return jax.random.uniform(key, (n,))


def interpolate(x1, x0, t):
    """
    Linear interpolant between noise x0 (t=0) and data x1 (t=1).
    Returns (x_t, velocity target) = (t * x1 + (1 - t) * x0,  x1 - x0).
    """
    t = t.reshape((-1,) + (1,) * (x1.ndim - 1))
    return t * x1 + (1.0 - t) * x0, x1 - x0


def negative_cosine_similarity(proj, target, eps: float = 1e-8):
    """
    REPA alignment term for token sequences (N, T, D): minus the cosine similarity
    between matching tokens, averaged over tokens. Returns (N,).
    """
    proj = proj * jax.lax.rsqrt(jnp.sum(proj ** 2, axis=-1, keepdims=True) + eps)
    target = target * jax.lax.rsqrt(jnp.sum(target ** 2, axis=-1, keepdims=True) + eps)
    return -jnp.mean(jnp.sum(proj * target, axis=-1), axis=-1)


def _apply(model, params, key, *args):
    return model.apply({"params": params}, *args, train=True, rngs={"dropout": key})


#################################################################################
#                                     SiT                                       #
#################################################################################

def sit_loss(params, model: Any, key, x, y) -> Tuple[jax.Array, Aux]:
    """
    Velocity-matching loss.
    x: (N, C, H, W) clean latents, y: (N,) labels.
    """
    k_t, k_x, k_drop = jax.random.split(key, 3)
    t = sample_timesteps(k_t, x.shape[0])
    x_t, target = interpolate(x, jax.random.normal(k_x, x.shape, x.dtype), t)
    out = _apply(model, params, k_drop, x_t, t, y)
    loss = jnp.mean(mean_flat((out - target) ** 2))
    return loss, {"loss": loss, "velocity": loss}


#################################################################################
#                                     REPA                                      #
#################################################################################

def repa_loss(params, model: Any, key, x, y, feats, *, lam: float = 0.5) -> Tuple[jax.Array, Aux]:
    """
    L = L_velocity + lam * L_REPA   (Eq. 9), with L_REPA the negative cosine similarity (Eq. 8).
    feats: (N, T, z_dim) patch features y* = f(x*) of the frozen encoder for the clean
           images, with T equal to the model's number of patch tokens.
    """
    k_t, k_x, k_drop = jax.random.split(key, 3)
    t = sample_timesteps(k_t, x.shape[0])
    x_t, target = interpolate(x, jax.random.normal(k_x, x.shape, x.dtype), t)
    out, proj = _apply(model, params, k_drop, x_t, t, y)
    assert proj.shape == feats.shape, f"projected tokens {proj.shape} vs encoder features {feats.shape}"
    velocity = jnp.mean(mean_flat((out - target) ** 2))
    align = jnp.mean(negative_cosine_similarity(proj, feats))
    loss = velocity + lam * align
    return loss, {"loss": loss, "velocity": velocity, "align": align}


#################################################################################
#                                      REG                                      #
#################################################################################

def reg_loss(params, model: Any, key, x, y, feats, cls_token, *,
             lam: float = 0.5, beta: float = 0.03) -> Tuple[jax.Array, Aux]:
    """
    L = L_v(latents) + beta * L_v(class token) + lam * L_REPA   (Eq. 10-11).
    The class token is noised with the same t as the latents and its own noise (Eq. 8);
    the alignment target is [cls*; f*], i.e. N + 1 tokens (Eq. 9).
    feats: (N, T, z_dim) encoder patch features, cls_token: (N, z_dim) encoder class token.
    """
    k_t, k_x, k_c, k_drop = jax.random.split(key, 4)
    t = sample_timesteps(k_t, x.shape[0])
    x_t, target = interpolate(x, jax.random.normal(k_x, x.shape, x.dtype), t)
    cls_t, cls_target = interpolate(cls_token, jax.random.normal(k_c, cls_token.shape, cls_token.dtype), t)
    out, cls_out, proj = _apply(model, params, k_drop, x_t, t, y, cls_t)
    align_target = jnp.concatenate([cls_token[:, None, :], feats], axis=1)        # (N, 1 + T, z_dim)
    assert proj.shape == align_target.shape, f"projected tokens {proj.shape} vs target {align_target.shape}"
    velocity = jnp.mean(mean_flat((out - target) ** 2))
    velocity_cls = jnp.mean(mean_flat((cls_out - cls_target) ** 2))
    align = jnp.mean(negative_cosine_similarity(proj, align_target))
    loss = velocity + beta * velocity_cls + lam * align
    return loss, {"loss": loss, "velocity": velocity, "velocity_cls": velocity_cls, "align": align}


#################################################################################
#                                      ReDi                                     #
#################################################################################

def redi_loss(params, model: Any, key, x, y, z, *,
              lambda_z: float = 1.0, z_drop_prob: float = 0.0) -> Tuple[jax.Array, Aux]:
    """
    L = L_v(latents) + lambda_z * L_v(representation)   (Eq. 18); both are noised with the same t.
    z: (N, z_channels, H, W) clean PCA-reduced representation at the latent resolution
       (see ReDi.features_to_z).
    z_drop_prob: p_drop of Sec. 3.5. With this probability a sample's z_t is zeroed and its
       representation loss is switched off, which is what trains the z-free model that
       Representation Guidance needs. The paper uses 0.2; it must be > 0 if you intend to
       sample with representation guidance. Default 0 is the plain Eq. 18.
    """
    k_t, k_x, k_z, k_drop, k_zdrop = jax.random.split(key, 5)
    t = sample_timesteps(k_t, x.shape[0])
    x_t, target = interpolate(x, jax.random.normal(k_x, x.shape, x.dtype), t)
    z_t, z_target = interpolate(z, jax.random.normal(k_z, z.shape, z.dtype), t)
    keep = jnp.ones((x.shape[0],), x.dtype)
    if z_drop_prob > 0:
        keep = (jax.random.uniform(k_zdrop, (x.shape[0],)) >= z_drop_prob).astype(x.dtype)
        z_t = z_t * keep[:, None, None, None]
    out, z_out = _apply(model, params, k_drop, x_t, t, y, z_t)
    velocity = jnp.mean(mean_flat((out - target) ** 2))
    velocity_z = jnp.mean(keep * mean_flat((z_out - z_target) ** 2))
    loss = velocity + lambda_z * velocity_z
    return loss, {"loss": loss, "velocity": velocity, "velocity_z": velocity_z}
