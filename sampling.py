# --------------------------------------------------------
# Samplers for SiT, REPA, REG and ReDi (flax models from models_flax*.py), with and
# without classifier-free guidance, for a given array of class labels.
#
# The integrators follow the official SiT code (transport/); the handling of REG's class
# token and ReDi's representation is written from the papers only.
# --------------------------------------------------------
"""
    latents = sample_sit(model, params, key, labels)                       # no guidance
    latents = sample_sit(model, params, key, labels, cfg_scale=1.5)        # CFG
    latents = sample_repa(model, params, key, labels, cfg_scale=1.8, guidance_interval=(0.3, 1.0))
    latents, cls_tokens = sample_reg(model, params, key, labels, cfg_scale=2.3)
    latents, z = sample_redi(model, params, key, labels, cfg_scale=2.4)
    latents, z = sample_redi(model, params, key, labels, rep_scale=1.1)    # representation guidance

`labels` is any 1-D integer array (the "test set"); it is processed in chunks of `batch_size`.
The result is in latent space, in the scale the model was trained on: decode with the VAE.

Conventions (shared with losses.py): time runs from noise (t=0) to data (t=1),
x_t = t * x_1 + (1 - t) * x_0, and the model predicts the velocity x_1 - x_0.

Samplers
--------
sampler="sde" (default): Euler-Maruyama on
    dx = [v + 0.5 * w_t * s] dt + sqrt(w_t) dW,   w_t = diffusion_scale * sigma_t,  sigma_t = 1 - t,
with the score s obtained from the velocity. As in SiT, the SDE is integrated on `num_steps`
grid points up to t = 1 - last_step_size and finished with one noise-free step, so the number of
network evaluations is `num_steps` (the papers use 250 and last_step_size 0.04).
`diffusion_scale=1` is "w_t = sigma_t" as written in the papers; the official SiT code's
"sigma" setting corresponds to `diffusion_scale=2`.

sampler="ode": fixed-step Heun (or Euler) on dx = v dt from t=0 to t=1. The official SiT code
uses the adaptive dopri5 solver here instead.

Guidance
--------
cfg_scale > 1 calls each model's `forward_with_cfg` (so SiT's three-channel rule and each
method's own rule apply) and needs a model trained with class_dropout_prob > 0.
guidance_interval=(lo, hi) restricts guidance to lo <= t <= hi in this file's time axis.
The papers report intervals on the reversed axis: their [0, 0.7] is (0.3, 1.0) here.
"""

from typing import Any, Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp

tree_map = jax.tree_util.tree_map
State = Tuple[jax.Array, ...]
VelocityFn = Callable[[Any, jax.Array], Any]      # (state, scalar t) -> velocity with the state's structure


#################################################################################
#                                  Integrators                                  #
#################################################################################

def integrate_ode(velocity_fn: VelocityFn, state, *, num_steps: int = 50, method: str = "heun"):
    """Integrate dx/dt = v(x, t) from t=0 to t=1 with `num_steps` uniform steps."""
    if method not in ("euler", "heun"):
        raise ValueError(f"unknown ODE method {method!r}")
    ts = jnp.linspace(0.0, 1.0, num_steps + 1)

    def step(state, i):
        t, t_next = ts[i], ts[i + 1]
        dt = t_next - t
        v = velocity_fn(state, t)
        new = tree_map(lambda x, vi: x + dt * vi, state, v)
        if method == "heun":
            v_next = velocity_fn(new, t_next)
            new = tree_map(lambda x, a, b: x + 0.5 * dt * (a + b), state, v, v_next)
        return new, None

    state, _ = jax.lax.scan(step, state, jnp.arange(num_steps))
    return state


def integrate_sde(velocity_fn: VelocityFn, state, key, *, num_steps: int = 250,
                  last_step_size: float = 0.04, diffusion_scale: float = 1.0):
    """
    Euler-Maruyama for dx = [v + 0.5 * w_t * s] dt + sqrt(w_t) dW with w_t = diffusion_scale * (1 - t).
    For the linear path the score is s = (t * v - x) / (1 - t), so w_t * s = diffusion_scale * (t * v - x)
    and nothing is divided by zero.
    """
    t_end = 1.0 - last_step_size
    ts = jnp.linspace(0.0, t_end, num_steps)
    dt = ts[1] - ts[0]

    def drift(state, t):
        v = velocity_fn(state, t)
        return tree_map(lambda vi, x: vi + 0.5 * diffusion_scale * (t * vi - x), v, state)

    def step(state, inputs):
        t, k = inputs
        d = drift(state, t)
        leaves, treedef = jax.tree_util.tree_flatten(state)
        ks = jax.random.split(k, len(leaves))
        noise = treedef.unflatten([jax.random.normal(ki, x.shape, x.dtype) for ki, x in zip(ks, leaves)])
        std = jnp.sqrt(diffusion_scale * (1.0 - t) * dt)
        return tree_map(lambda x, di, n: x + di * dt + std * n, state, d, noise), None

    state, _ = jax.lax.scan(step, state, (ts[:-1], jax.random.split(key, num_steps - 1)))
    if last_step_size > 0:
        # SiT's "Mean" last step: one step with the SDE drift and no noise.
        state = tree_map(lambda x, di: x + di * last_step_size, state, drift(state, t_end))
    return state


#################################################################################
#                                Shared machinery                               #
#################################################################################

def _double(a):
    return jnp.concatenate([a, a], axis=0)


def _first_half(a):
    return a[: a.shape[0] // 2]


def _guidance_scale(t, cfg_scale, interval):
    lo, hi = interval
    return jnp.where((t >= lo) & (t <= hi), cfg_scale, 1.0)


def _check_cfg(model, cfg_scale):
    if cfg_scale != 1.0 and not model.class_dropout_prob > 0:
        raise ValueError("classifier-free guidance needs a model trained with class_dropout_prob > 0")


def _sample(model, params, key, labels, state_shapes: Sequence[Tuple[int, ...]],
            make_velocity: Callable[[Any, jax.Array], VelocityFn], *,
            sampler: str, num_steps: Optional[int], batch_size: Optional[int],
            last_step_size: float, diffusion_scale: float, ode_method: str) -> State:
    """
    state_shapes: per-sample shape of each state array (all start from N(0, I)).
    make_velocity(params, y) -> velocity_fn(state, t) for one batch of labels y.
    """
    labels = jnp.asarray(labels, jnp.int32)
    n = int(labels.shape[0])
    bs = n if batch_size is None else min(batch_size, n)
    if sampler not in ("sde", "ode"):
        raise ValueError(f"unknown sampler {sampler!r}")

    @jax.jit
    def run(params, key, y):
        k_init, k_sde = jax.random.split(key)
        ks = jax.random.split(k_init, len(state_shapes))
        state = tuple(jax.random.normal(k, (y.shape[0],) + tuple(s)) for k, s in zip(ks, state_shapes))
        velocity_fn = make_velocity(params, y)
        if sampler == "sde":
            return integrate_sde(velocity_fn, state, k_sde, num_steps=num_steps or 250,
                                 last_step_size=last_step_size, diffusion_scale=diffusion_scale)
        return integrate_ode(velocity_fn, state, num_steps=num_steps or 50, method=ode_method)

    chunks = []
    for i, start in enumerate(range(0, n, bs)):
        y = labels[start:start + bs]
        valid = int(y.shape[0])
        if valid < bs:                       # pad the last chunk so `run` is compiled only once
            y = jnp.concatenate([y, jnp.broadcast_to(y[-1:], (bs - valid,))])
        out = run(params, jax.random.fold_in(key, i), y)
        chunks.append(tuple(a[:valid] for a in out))
    return tuple(jnp.concatenate(parts, axis=0) for parts in zip(*chunks))


#################################################################################
#                              One sampler per method                           #
#################################################################################

def _sample_latents(model, params, key, labels, output_index: Optional[int], *, cfg_scale: float = 1.0,
                    guidance_interval: Tuple[float, float] = (0.0, 1.0), sampler: str = "sde",
                    num_steps: Optional[int] = None, batch_size: Optional[int] = None,
                    last_step_size: float = 0.04, diffusion_scale: float = 1.0, ode_method: str = "heun"):
    """Shared by SiT and REPA. output_index: position of the model output if `__call__` returns a tuple."""
    _check_cfg(model, cfg_scale)
    variables = lambda params: {"params": params}
    null = model.num_classes

    def make_velocity(params, y):
        def velocity_fn(state, t):
            (x,) = state
            tt = jnp.full((x.shape[0],), t)
            if cfg_scale == 1.0:
                out = model.apply(variables(params), x, tt, y)
                return (out if output_index is None else out[output_index],)
            w = _guidance_scale(t, cfg_scale, guidance_interval)
            out = model.apply(variables(params), _double(x), _double(tt),
                              jnp.concatenate([y, jnp.full_like(y, null)]), w, method="forward_with_cfg")
            return (_first_half(out),)
        return velocity_fn

    shape = (model.in_channels, model.input_size, model.input_size)
    (x,) = _sample(model, params, key, labels, [shape], make_velocity, sampler=sampler, num_steps=num_steps,
                   batch_size=batch_size, last_step_size=last_step_size, diffusion_scale=diffusion_scale,
                   ode_method=ode_method)
    return x


def sample_sit(model, params, key, labels, **kwargs):
    """
    Returns latents (N, in_channels, input_size, input_size).
    Keyword arguments: cfg_scale=1.0, guidance_interval=(0, 1), sampler="sde" | "ode", num_steps
    (default 250 for sde, 50 for ode), batch_size, last_step_size=0.04, diffusion_scale=1.0,
    ode_method="heun" | "euler".
    """
    return _sample_latents(model, params, key, labels, None, **kwargs)


def sample_repa(model, params, key, labels, **kwargs):
    """
    REPA changes training only; sampling is SiT's (the projection head is not used).
    Returns latents (N, in_channels, input_size, input_size). Same keyword arguments as `sample_sit`.
    """
    return _sample_latents(model, params, key, labels, 0, **kwargs)


def sample_reg(model, params, key, labels, *, cfg_scale: float = 1.0,
               guidance_interval: Tuple[float, float] = (0.0, 1.0), sampler: str = "sde",
               num_steps: Optional[int] = None, batch_size: Optional[int] = None,
               last_step_size: float = 0.04, diffusion_scale: float = 1.0, ode_method: str = "heun"):
    """
    The class token starts from Gaussian noise and is denoised jointly with the latents.
    Returns (latents (N, C, H, W), class tokens (N, z_dim)).
    """
    _check_cfg(model, cfg_scale)
    null = model.num_classes

    def make_velocity(params, y):
        def velocity_fn(state, t):
            x, cls = state
            tt = jnp.full((x.shape[0],), t)
            if cfg_scale == 1.0:
                out, cls_out, _ = model.apply({"params": params}, x, tt, y, cls)
                return out, cls_out
            w = _guidance_scale(t, cfg_scale, guidance_interval)
            out, cls_out = model.apply({"params": params}, _double(x), _double(tt),
                                       jnp.concatenate([y, jnp.full_like(y, null)]), _double(cls), w,
                                       method="forward_with_cfg")
            return _first_half(out), _first_half(cls_out)
        return velocity_fn

    shapes = [(model.in_channels, model.input_size, model.input_size), (model.z_dim,)]
    x, cls = _sample(model, params, key, labels, shapes, make_velocity, sampler=sampler, num_steps=num_steps,
                     batch_size=batch_size, last_step_size=last_step_size, diffusion_scale=diffusion_scale,
                     ode_method=ode_method)
    return x, cls


def sample_redi(model, params, key, labels, *, cfg_scale: float = 1.0, rep_scale: Optional[float] = None,
                guidance_interval: Tuple[float, float] = (0.0, 1.0), sampler: str = "sde",
                num_steps: Optional[int] = None, batch_size: Optional[int] = None,
                last_step_size: float = 0.04, diffusion_scale: float = 1.0, ode_method: str = "heun"):
    """
    The representation z starts from Gaussian noise and is denoised jointly with the latents.
    cfg_scale: classifier-free guidance on the VAE latents only (Sec. 4.1).
    rep_scale: Representation Guidance w_r (Eq. 13) instead of CFG; needs a model trained with
               z_drop_prob > 0. The paper does not define a combination of the two, so passing
               both raises an error.
    Returns (latents (N, C, H, W), z (N, z_channels, H, W)); map z back to encoder features with
    `model.z_to_features(pca, z)`.
    """
    _check_cfg(model, cfg_scale)
    if rep_scale is not None and cfg_scale != 1.0:
        raise ValueError("use either cfg_scale or rep_scale, not both")
    null = model.num_classes

    def make_velocity(params, y):
        def velocity_fn(state, t):
            x, z = state
            tt = jnp.full((x.shape[0],), t)
            if rep_scale is not None:
                w = _guidance_scale(t, rep_scale, guidance_interval)
                return model.apply({"params": params}, x, tt, y, z, w, method="forward_with_rep_guidance")
            if cfg_scale == 1.0:
                return model.apply({"params": params}, x, tt, y, z)
            w = _guidance_scale(t, cfg_scale, guidance_interval)
            out, z_out = model.apply({"params": params}, _double(x), _double(tt),
                                     jnp.concatenate([y, jnp.full_like(y, null)]), _double(z), w,
                                     method="forward_with_cfg")
            return _first_half(out), _first_half(z_out)
        return velocity_fn

    size = (model.input_size, model.input_size)
    shapes = [(model.in_channels,) + size, (model.z_channels,) + size]
    x, z = _sample(model, params, key, labels, shapes, make_velocity, sampler=sampler, num_steps=num_steps,
                   batch_size=batch_size, last_step_size=last_step_size, diffusion_scale=diffusion_scale,
                   ode_method=ode_method)
    return x, z
