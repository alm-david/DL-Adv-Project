"""Training losses for SiT, REPA, REG and ReDi, written from the papers.

Conventions (those of SiT.py and of the SiT reference code):

    x_t = t * data + (1 - t) * noise,  t in [0, 1]     t = 0 is pure noise, t = 1 is data
    velocity target = data - noise

REPA and REG write the same linear interpolant with time reversed (alpha_t = 1 - t, target = noise - data);
the two are the same model up to relabelling t -> 1 - t.

Every loss gets the clean inputs, the time and the noise explicitly, and returns

    total: (N,)  the per-sample training loss
    parts: dict of (N,) arrays, the terms it is made of (for logging)

so the caller decides how samples are drawn, weighted and averaged. The losses are deterministic: label
dropout for classifier-free guidance is applied to `y` beforehand with `drop_labels`, which does exactly
what `LabelEmbedding.token_drop` does inside the model, and the model is then called with train=False.
"""
import jax.numpy as jnp


def interpolate(data, noise, t):
    """(x_t, velocity target) of the linear interpolant; `t` has shape (N,)."""
    t = t.reshape((-1,) + (1,) * (data.ndim - 1))
    return t * data + (1 - t) * noise, data - noise


def mse(pred, target):
    """Squared error averaged over everything but the batch axis -> (N,). (SiT: `mean_flat`.)"""
    return jnp.mean((pred - target) ** 2, axis=tuple(range(1, pred.ndim)))


def cosine_similarity(a, b, eps=1e-8):
    """Cosine similarity along the last axis."""
    a = a / jnp.maximum(jnp.linalg.norm(a, axis=-1, keepdims=True), eps)
    b = b / jnp.maximum(jnp.linalg.norm(b, axis=-1, keepdims=True), eps)
    return jnp.sum(a * b, axis=-1)


def drop_labels(y, drop, num_classes):
    """Replace the labels where `drop` is true by the null class `num_classes` (as LabelEmbedding.token_drop)."""
    return jnp.where(drop, num_classes, y)


def sit_loss(model, variables, x, y, t, noise):
    """Velocity matching (SiT, Eq. 4 of REPA)."""
    xt, target = interpolate(x, noise, t)
    v = model.apply(variables, xt, t, y, train=False)
    denoise = mse(v, target)
    return denoise, {"denoise": denoise}


def repa_loss(model, variables, x, y, feats, t, noise, *, lam):
    """
    REPA (Eq. 8-9):  L = L_velocity + lam * L_REPA,  L_REPA = -mean over patches of cos(y*[n], h_phi(h_t)[n]).

    feats: (N, T, D) patch tokens of the pretrained encoder for the clean image.
    """
    xt, target = interpolate(x, noise, t)
    v, proj = model.apply(variables, xt, t, y, train=False)
    denoise = mse(v, target)
    cos = jnp.mean(cosine_similarity(proj, feats), axis=-1)
    return denoise + lam * -cos, {"denoise": denoise, "cos": cos}


def reg_loss(model, variables, x, y, cls, feats, t, noise, noise_cls, *, lam, beta):
    """
    REG (Eq. 8-11):  L = ||v_z - target_z||^2 + beta * ||v_cls - target_cls||^2 + lam * L_REPA.

    The class token is noised with the same t as the latents; L_REPA aligns all 1 + T projected tokens
    with [cls*; f*] (mean over the 1 + T tokens; Eq. 9 writes 1/N, which differs by the factor (N + 1) / N).

    cls: (N, D) class token, feats: (N, T, D) patch tokens of the pretrained encoder.
    """
    xt, target = interpolate(x, noise, t)
    cls_t, target_cls = interpolate(cls, noise_cls, t)
    v, v_cls, proj = model.apply(variables, xt, t, y, cls_t, train=False)
    denoise = mse(v, target)
    denoise_cls = mse(v_cls, target_cls)
    cos_tokens = cosine_similarity(proj, jnp.concatenate([cls[:, None], feats], axis=1))  # (N, 1 + T)
    cos = jnp.mean(cos_tokens, axis=-1)
    total = denoise + beta * denoise_cls + lam * -cos
    parts = {"denoise": denoise, "cls": denoise_cls, "cos": cos,
             "cos_cls": cos_tokens[:, 0], "cos_patch": jnp.mean(cos_tokens[:, 1:], axis=-1)}
    return total, parts


def redi_loss(model, variables, x, y, z, t, noise, noise_z, keep_z, *, lam_z):
    """
    ReDi (Eq. 18):  L = ||v_x - target_x||^2 + lam_z * ||v_z - target_z||^2.

    z: (N, z_channels, H, W) PCA-reduced, resized representation (`ReDi.features_to_z`).
    keep_z: (N,) 1 or 0. Where it is 0, z_t is replaced by zeros and the z term is switched off
    (Sec. 3.5, training for Representation Guidance); pass ones to disable this.
    """
    xt, target = interpolate(x, noise, t)
    zt, target_z = interpolate(z, noise_z, t)
    zt = zt * keep_z.reshape((-1, 1, 1, 1))
    v, v_z = model.apply(variables, xt, t, y, zt, train=False)
    denoise = mse(v, target)
    denoise_z = mse(v_z, target_z) * keep_z
    return denoise + lam_z * denoise_z, {"denoise": denoise, "z": denoise_z, "z_kept": keep_z}
