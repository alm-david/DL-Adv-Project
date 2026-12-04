"""Stage 2 of the evaluation, run in the PyTorch environment: decode latents with the SD-VAE, extract ADM's
Inception features, compute the metrics and write the example images. Started by evaluate.py:

    python -m evaluation.score prepare <job.json>      load both networks once (downloads them if needed)
    python -m evaluation.score reference <job.json>    statistics of the real images of one dataset split
    python -m evaluation.score unit <unit folder>      metrics and example images of one sampled checkpoint

Needs: torch, diffusers, torch-fidelity, scipy, pillow, numpy. No jax, no wandb, no torchvision.
Images are decoded as in SiT's sample_ddp.py: vae.decode(latent / latent_scale), then
clamp(127.5 * x + 128, 0, 255) cast to uint8.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

from evaluation import metrics
from evaluation.inception import InceptionFeatures


def log(*args):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


def write_json(path, obj):
    """Write via a temporary file, so that a file that exists is always complete."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def get_device(require_gpu):
    if torch.cuda.is_available():
        log(f"torch {torch.__version__}, GPU: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    if require_gpu:
        raise SystemExit(f"ERROR: torch {torch.__version__} in {sys.executable} does not see a GPU (torch.cuda.is_available() is "
                         "False). Is this a CUDA build of PyTorch that matches the node's driver? (hardware.require_gpu)")
    log(f"torch {torch.__version__}, WARNING: no GPU, running on CPU")
    return torch.device("cpu")


class Scorer:
    """The VAE decoder and the Inception network on one device."""

    def __init__(self, scoring, device, with_vae=True):
        self.cfg, self.device = scoring, device
        self.vae = None
        if with_vae:
            from diffusers.models import AutoencoderKL

            self.vae = AutoencoderKL.from_pretrained(scoring["vae"]).to(device).eval()
        self.inception = InceptionFeatures(device, scoring.get("inception_weights"))

    @torch.no_grad()
    def decode(self, latents, latent_scale):
        """latents: float array [B, C, h, w] in the model's scale -> uint8 tensor [B, 3, H, W] on the device."""
        z = torch.as_tensor(np.asarray(latents), dtype=torch.float32, device=self.device)
        images = self.vae.decode(z / latent_scale).sample
        return torch.clamp(127.5 * images + 128.0, 0, 255).to(torch.uint8)

    def features(self, batches, total=None, what="images"):
        """batches: iterable of uint8 tensors [B, 3, H, W] -> dict of numpy arrays pool, spatial, logits."""
        out, done, t0, last = {"pool": [], "spatial": [], "logits": []}, 0, time.time(), time.time()
        for images in batches:
            for start in range(0, len(images), self.cfg["inception_batch_size"]):
                pool, spatial, logits = self.inception(images[start : start + self.cfg["inception_batch_size"]])
                out["pool"].append(pool.cpu().numpy())
                out["spatial"].append(spatial.cpu().numpy())
                out["logits"].append(logits.cpu().numpy())
            done += len(images)
            if time.time() - last > 60:
                last = time.time()
                log(f"  {done}{'/' + str(total) if total else ''} {what}, {done / (time.time() - t0):.0f} per second")
        return {key: np.concatenate(parts) for key, parts in out.items()}


def array_batches(images, indices, batch_size, device):
    """Rows `indices` of a uint8 [N, H, W, 3] array (possibly memory-mapped) as uint8 [B, 3, H, W] tensors."""
    for start in range(0, len(indices), batch_size):
        batch = np.asarray(images[indices[start : start + batch_size]])
        yield torch.from_numpy(batch).to(device).permute(0, 3, 1, 2)


def score_features(feats, ref, scoring, device):
    """The five metrics of generated (or other) features against reference statistics. A metric that cannot be
    computed is NaN and named in `errors`, so that one failure does not lose the others."""
    out, errors = {}, {}

    def attempt(names, fn):
        try:
            values = fn()
        except Exception as error:  # e.g. a singular covariance when there are very few samples
            values = [float("nan")] * len(names)
            errors["/".join(names)] = f"{type(error).__name__}: {error}"
            log(f"  WARNING: could not compute {'/'.join(names)}: {type(error).__name__}: {error}")
        out.update(zip(names, values))

    attempt(["fid"], lambda: [metrics.frechet_distance(*metrics.statistics(feats["pool"]), ref["mu"], ref["sigma"])])
    attempt(["sfid"], lambda: [metrics.frechet_distance(*metrics.statistics(feats["spatial"]), ref["mu_s"], ref["sigma_s"])])
    attempt(["inception_score"], lambda: [metrics.inception_score(feats["logits"], scoring["is_split_size"], scoring["is_partial_split"])])
    attempt(["precision", "recall"], lambda: metrics.precision_recall(
        ref["pool"], feats["pool"], k=scoring["pr_neighbours"], ref_radii=ref["radii"], device=device))
    return out, errors


# ---------------------------------------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------------------------------------


def prepare(job):
    from importlib.metadata import version

    log(f"python {sys.version.split()[0]} ({sys.executable}), " + ", ".join(
        f"{name} {version(name)}" for name in ("diffusers", "torch-fidelity", "scipy", "numpy", "pillow")))
    device = get_device(job["require_gpu"])
    scorer = Scorer(job["scoring"], device)
    size = job.get("latent_size", 32)
    images = scorer.decode(np.zeros((2, scorer.vae.config.latent_channels, size, size), np.float32), 0.18215)
    pool, spatial, logits = scorer.inception(images)
    log(f"VAE {job['scoring']['vae']}: latents {size}x{size} -> images {tuple(images.shape[1:])}; "
        f"Inception features: pool {tuple(pool.shape[1:])}, spatial {tuple(spatial.shape[1:])}, logits {tuple(logits.shape[1:])}")
    if (pool.shape[1], spatial.shape[1], logits.shape[1]) != (2048, 2023, 1008):
        raise SystemExit("ERROR: unexpected Inception feature sizes, expected 2048 / 2023 / 1008")


# ---------------------------------------------------------------------------------------------------------
# reference statistics
# ---------------------------------------------------------------------------------------------------------


def reference(job):
    scoring = job["scoring"]
    device = get_device(job["require_gpu"])
    scorer = Scorer(scoring, device, with_vae=False)

    images = np.load(job["images"], mmap_mode="r")
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise SystemExit(f"ERROR: {job['images']} has shape {images.shape} {images.dtype}, expected uint8 [N, H, W, 3]")
    n = len(images)
    log(f"reference {job['dataset']}/{job['split']}: {n} images from {job['images']}")
    t0 = time.time()
    feats = scorer.features(array_batches(images, np.arange(n), scoring["inception_batch_size"], device), n, "reference images")
    mu, sigma = metrics.statistics(feats["pool"])
    mu_s, sigma_s = metrics.statistics(feats["spatial"])
    radii = metrics.manifold_radii(feats["pool"], scoring["pr_neighbours"], device)
    # The files are ordered by class; the Inception Score needs splits that look like the whole set.
    order = np.random.default_rng(0).permutation(n)
    info = dict(fingerprint=job["fingerprint"], dataset=job["dataset"], split=job["split"], num_images=n,
                inception_score=metrics.inception_score(feats["logits"][order], scoring["is_split_size"], scoring["is_partial_split"]),
                seconds=round(time.time() - t0, 1))
    log(f"  features in {info['seconds']:.0f} s; Inception Score of the reference images: {info['inception_score']:.2f}")
    ref = dict(pool=feats["pool"], mu=mu, sigma=sigma, mu_s=mu_s, sigma_s=sigma_s, radii=radii)

    base = job.get("baseline")
    if base:
        train = np.load(base["images"], mmap_mode="r")
        count = min(base["num"], len(train))
        picked = np.random.default_rng(base["seed"]).choice(len(train), size=count, replace=False)
        log(f"baseline: {count} random images of {base['images']} against the reference")
        # Read in file order (fast on a network disk), then put the features back into the random order.
        in_file_order = np.sort(picked)
        b = scorer.features(array_batches(train, in_file_order, scoring["inception_batch_size"], device), count, "training images")
        position = np.searchsorted(in_file_order, picked)
        b = {key: value[position] for key, value in b.items()}
        values, errors = score_features(b, ref, scoring, device)
        info["baseline"] = dict(values, split=base["split"], num_samples=count, errors=errors)
        log("  " + ", ".join(f"{k} {v:.4f}" for k, v in values.items()))

    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{socket.gethostname()}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **ref)
    os.replace(tmp, out)
    write_json(out.with_suffix(".json"), info)  # written last: its presence marks the reference as complete
    log(f"wrote {out} and {out.with_suffix('.json')}")


# ---------------------------------------------------------------------------------------------------------
# one sampled checkpoint
# ---------------------------------------------------------------------------------------------------------


def save_examples(images, names, folder):
    """images: uint8 [n, H, W, 3]. Writes <folder>/examples.png (the images side by side) and one file per image."""
    from PIL import Image

    (folder / "examples").mkdir(parents=True, exist_ok=True)
    for i, (image, name) in enumerate(zip(images, names)):
        Image.fromarray(image).save(folder / "examples" / f"{i}_{name}.png")
    Image.fromarray(np.concatenate(list(images), axis=1)).save(folder / "examples.png")


def unit(folder):
    folder = Path(folder)
    job = json.loads((folder / "unit.json").read_text())
    sampled = json.loads((folder / "sampled.json").read_text())
    scoring = job["scoring"]
    device = get_device(job["require_gpu"])
    scorer = Scorer(scoring, device)
    with np.load(job["reference"]) as f:
        ref = {key: f[key] for key in f.files}
    results = Path(job["results"])
    log(f"{job['run']} step {job['step']}: scoring {len(job['settings'])} setting(s) against {len(ref['pool'])} reference images")

    for setting in job["settings"]:
        name = setting["name"]
        out_dir = results / name
        if (out_dir / "metrics.json").exists():
            log(f"[{name}] already scored")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        info = sampled["settings"][name]
        shards = [folder / "latents" / name / f"shard_{i:04d}.npy" for i in range(info["num_shards"])]
        t0 = time.time()

        def decoded():
            for shard in shards:
                latents = np.load(shard)
                for start in range(0, len(latents), scoring["decode_batch_size"]):
                    yield scorer.decode(latents[start : start + scoring["decode_batch_size"]], sampled["latent_scale"])

        feats = scorer.features(decoded(), job["num_samples"], f"[{name}] images decoded")
        if len(feats["pool"]) != job["num_samples"]:
            raise SystemExit(f"ERROR: [{name}] found {len(feats['pool'])} latents, expected {job['num_samples']}")
        t1 = time.time()
        values, errors = score_features(feats, ref, scoring, device)
        t2 = time.time()

        examples = None
        if job["examples"]["labels"]:
            images = scorer.decode(np.load(folder / "latents" / name / "examples.npy"), sampled["latent_scale"])
            save_examples(images.permute(0, 2, 3, 1).cpu().numpy(), job["examples"]["names"], out_dir)
            examples = dict(file="examples.png", labels=job["examples"]["labels"], classes=job["examples"]["names"], seed=job["examples"]["seed"])

        result = dict(
            run=job["run"], step=job["step"], setting=setting, weights=job["weights"], **values,
            num_samples=job["num_samples"], num_reference=int(len(ref["pool"])),
            reference=dict(dataset=job["dataset"], split=job["split"]), errors=errors, examples=examples,
            train=job["train"], checkpoint=job["checkpoint"], sampling=job["sampling"], scoring=scoring,
            latents=info["latents"], images_per_second=info["images_per_second"],
            seconds=dict(sampling=info["seconds"], decoding_and_features=round(t1 - t0, 1), metrics=round(t2 - t1, 1)),
            created=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        write_json(out_dir / "metrics.json", result)  # written last: its presence marks the setting as done
        log(f"[{name}] FID {values['fid']:.3f}  sFID {values['sfid']:.3f}  IS {values['inception_score']:.3f}  "
            f"precision {values['precision']:.4f}  recall {values['recall']:.4f}   "
            f"(decoding + features {t1 - t0:.0f} s, metrics {t2 - t1:.0f} s)")


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "reference", "unit"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "unit":
        unit(sys.argv[2])
    else:
        {"prepare": prepare, "reference": reference}[sys.argv[1]](json.loads(Path(sys.argv[2]).read_text()))


if __name__ == "__main__":
    main()
