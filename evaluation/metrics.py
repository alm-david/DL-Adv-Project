"""FID, sFID, Inception Score, precision and recall from Inception features, computed as in ADM's evaluator
(github.com/openai/guided-diffusion, evaluations/evaluator.py).

Features, one row per image (evaluation/inception.py extracts them):
    pool      [N, 2048]  ADM's "pool_3:0"
    spatial   [N, 2023]  the first 7 channels of ADM's "mixed_6/conv:0" (17 x 17 x 7 values)
    logits    [N, 1008]  pool features times the classifier weights, without the bias

    FID   = frechet_distance(*statistics(pool_gen),    *statistics(pool_ref))
    sFID  = frechet_distance(*statistics(spatial_gen), *statistics(spatial_ref))
    IS    = inception_score(logits_gen)
    precision, recall = precision_recall(pool_ref, pool_gen)

Where this file differs from ADM's script (each is noted again at the function):
  * distances for precision / recall are computed in float64; ADM computes them in float16,
  * the Inception Score is computed in float64 from log-probabilities, and by default leaves out a last split
    that is smaller than the others,
  * the reference statistics are always those of the reference images given here. (ADM's ImageNet reference
    files carry FID statistics of the whole training set and 10,000 images for precision / recall.)
"""
import numpy as np
from scipy import linalg


# ---------------------------------------------------------------------------------------------------------
# FID and sFID
# ---------------------------------------------------------------------------------------------------------


def statistics(features):
    """Mean [D] and covariance [D, D] of the rows of `features` (np.cov, i.e. divided by N - 1, as ADM)."""
    features = np.asarray(features, np.float64)
    return features.mean(axis=0), np.cov(features, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    |mu1 - mu2|^2 + tr(sigma1) + tr(sigma2) - 2 tr(sqrt(sigma1 sigma2)), ADM's FIDStatistics.frechet_distance
    (which is the TTUR implementation): same matrix square root, same fallback, same check of the result.
    """
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError(f"statistics of different sizes: {mu1.shape}, {mu2.shape}, {sigma1.shape}, {sigma2.shape}")
    diff = mu1 - mu2
    covmean = _sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():  # the product can be almost singular
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = _sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):  # numerical error can leave a small imaginary part
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"matrix square root has an imaginary component of {np.max(np.abs(covmean.imag)):.3g}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def _sqrtm(matrix):
    out = linalg.sqrtm(matrix)
    return out[0] if isinstance(out, tuple) else out  # old SciPy versions can return (sqrtm, error estimate)


# ---------------------------------------------------------------------------------------------------------
# Inception Score
# ---------------------------------------------------------------------------------------------------------


def inception_score(logits, split_size=5000, partial_split="drop"):
    """
    exp(mean_x KL(p(y|x) || p(y))) per split of `split_size` consecutive rows, averaged over the splits (ADM's
    compute_inception_score; p = softmax of the bias-free logits over all 1008 outputs).

    The rows must be in random order with respect to the class: a split should look like the whole set.

    partial_split: what to do with a last split of fewer than `split_size` rows.
        "keep"  ADM: it counts like the others.
        "drop"  leave it out, unless it is the only split. A small split has a lower score (p(y) is estimated
                from few images), so keeping it lowers the average, e.g. 25,250 rows = 5 x 5,000 + 250.
    Computed in float64 from log-probabilities, so a probability that underflows cannot produce NaN.
    """
    if partial_split not in ("keep", "drop"):
        raise ValueError(f"partial_split must be 'keep' or 'drop', got {partial_split!r}")
    logits = np.asarray(logits, np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    scores = []
    for start in range(0, len(log_p), split_size):
        part = log_p[start : start + split_size]
        if partial_split == "drop" and len(part) < split_size and start > 0:
            break
        p = np.exp(part)
        log_marginal = np.log(p.mean(axis=0, keepdims=True))
        scores.append(np.exp(np.mean(np.sum(p * (part - log_marginal), axis=1))))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------------------------------------
# Precision and recall (Kynkaanniemi et al. 2019, as in ADM's ManifoldEstimator)
# ---------------------------------------------------------------------------------------------------------


def _squared_distances(u, v, norm_u, norm_v):
    """ADM's _batch_pairwise_distances: max(|u|^2 - 2 u.v + |v|^2, 0) for all pairs of rows."""
    return (norm_u[:, None] - 2.0 * (u @ v.T) + norm_v[None, :]).clamp_(min=0.0)


def _tensor(features, device):
    import torch

    return torch.as_tensor(np.asarray(features), dtype=torch.float64, device=device)


def manifold_radii(features, k=3, device="cpu", block=2048):
    """
    For every row, the squared distance to its k-th nearest neighbour among the other rows: entry k of the
    row's sorted distances to all rows, itself (distance 0) included, as ADM's manifold_radii. Returns [N].
    """
    import torch

    x = _tensor(features, device)
    if len(x) <= k:
        raise ValueError(f"{len(x)} feature vectors are too few for the {k}-nearest-neighbour radius")
    norms = (x * x).sum(dim=1)
    radii = []
    for start in range(0, len(x), block):
        d = _squared_distances(x[start : start + block], x, norms[start : start + block], norms)
        radii.append(torch.topk(d, k + 1, dim=1, largest=False).values[:, k])
    return torch.cat(radii).cpu().numpy()


def precision_recall(ref, gen, k=3, ref_radii=None, gen_radii=None, device="cpu", block=2048):
    """
    precision: share of generated rows that lie within the k-NN radius of at least one reference row,
    recall:    share of reference rows that lie within the k-NN radius of at least one generated row
    (ADM's compute_prec_recall / evaluate_pr with nhood_sizes=(3,)).

    ADM computes the distances in float16 and compares them in float32; here everything is float64, so a few
    borderline pairs can fall on the other side.
    ref_radii / gen_radii: results of `manifold_radii`, to avoid computing them again.
    """
    import torch

    r, g = _tensor(ref, device), _tensor(gen, device)
    r_radii = _tensor(manifold_radii(ref, k, device, block) if ref_radii is None else ref_radii, device)
    g_radii = _tensor(manifold_radii(gen, k, device, block) if gen_radii is None else gen_radii, device)
    r_norms, g_norms = (r * r).sum(dim=1), (g * g).sum(dim=1)
    gen_inside = torch.zeros(len(g), dtype=torch.bool, device=r.device)
    ref_inside = torch.zeros(len(r), dtype=torch.bool, device=r.device)
    for start in range(0, len(r), block):
        rows = slice(start, start + block)
        d = _squared_distances(r[rows], g, r_norms[rows], g_norms)  # [reference rows of the block, all generated]
        gen_inside |= (d <= r_radii[rows, None]).any(dim=0)
        ref_inside[rows] = (d <= g_radii[None, :]).any(dim=1)
    return float(gen_inside.double().mean()), float(ref_inside.double().mean())
