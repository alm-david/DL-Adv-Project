"""One-off check of evaluation/inception.py and evaluation/metrics.py against ADM's published numbers.

Downloads the files ADM's own evaluator is run on (a reference batch and a batch of 50,000 samples of a
published model, from the guided-diffusion README), computes the five metrics with this repository's code in
the way ADM's evaluator.py does, and prints them next to the published values:

    python -m evaluation.check_adm                 ImageNet 64x64, IDDPM samples      (0.7 GB download, ~5 min on a GPU)
    python -m evaluation.check_adm --case 256      ImageNet 256x256, ADM-G + ADM-U    (12 GB download, 12 GB of RAM)
    python -m evaluation.check_adm --dir FOLDER    where the downloads go (default: ./adm_check; delete it afterwards)

Run it in the PyTorch environment, on a compute node:  srun --gres=gpu:1 --mem=24G $PYTHON_TORCH -m evaluation.check_adm
As in ADM: FID and sFID against the statistics of the whole training set stored in the reference file,
precision and recall against its 10,000 images, Inception Score over splits of 5,000.
Expect agreement to about the printed digits; precision and recall can differ in the third decimal because ADM
computes distances in float16.
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from evaluation import metrics
from evaluation.inception import InceptionFeatures

BASE = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/"
CASES = {
    "64": dict(
        reference=BASE + "64/VIRTUAL_imagenet64_labeled.npz", samples=BASE + "64/iddpm_imagenet64.npz",
        published=dict(fid=2.92, sfid=3.79, precision=0.74, recall=0.62),
        source="ADM paper (arXiv 2105.05233), Table 5, ImageNet 64x64, IDDPM",
    ),
    "256": dict(
        reference=BASE + "256/VIRTUAL_imagenet256_labeled.npz", samples=BASE + "256/admnet_guided_upsampled_imagenet256.npz",
        published=dict(inception_score=215.8370361328125, fid=3.9425574129223264, sfid=6.140433703346162, precision=0.8265, recall=0.5309),
        source="guided-diffusion/evaluations/README.md, example output of evaluator.py",
    ),
}


def download(url, folder):
    path = folder / url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"downloading {url} ...", flush=True)
        tmp = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def features(inception, images, batch_size, device):
    out = [[], [], []]
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start : start + batch_size]).to(device).permute(0, 3, 1, 2)
        for parts, value in zip(out, inception(batch)):
            parts.append(value.cpu().numpy())
    return [np.concatenate(parts) for parts in out]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=sorted(CASES), default="64")
    parser.add_argument("--dir", default="adm_check")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--files", nargs=2, metavar=("REFERENCE", "SAMPLES"), help="use these .npz files instead of downloading")
    args = parser.parse_args()
    case = CASES[args.case]
    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    ref_path, sample_path = args.files or (download(case["reference"], folder), download(case["samples"], folder))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}" + ("" if device.type == "cuda" else "  (no GPU: this will take hours)"), flush=True)
    inception = InceptionFeatures(device)

    t0 = time.time()
    with np.load(ref_path) as f:
        ref_images = f["arr_0"]
        stored = {k: f[k] for k in ("mu", "sigma", "mu_s", "sigma_s") if k in f.files}
    ref_pool, ref_spatial, _ = features(inception, ref_images, args.batch_size, device)
    if len(stored) < 4:  # ADM: a reference file without statistics uses those of its images
        (stored["mu"], stored["sigma"]), (stored["mu_s"], stored["sigma_s"]) = metrics.statistics(ref_pool), metrics.statistics(ref_spatial)
    with np.load(sample_path) as f:
        samples = f["arr_0"]
    pool, spatial, logits = features(inception, samples, args.batch_size, device)
    print(f"features of {len(ref_images)} reference and {len(samples)} sample images in {time.time() - t0:.0f} s", flush=True)

    ours = dict(
        inception_score=metrics.inception_score(logits, 5000, "keep"),
        fid=metrics.frechet_distance(*metrics.statistics(pool), stored["mu"], stored["sigma"]),
        sfid=metrics.frechet_distance(*metrics.statistics(spatial), stored["mu_s"], stored["sigma_s"]),
    )
    ours["precision"], ours["recall"] = metrics.precision_recall(ref_pool, pool, k=3, device=device)
    print("" if args.files else f"\npublished values: {case['source']}")
    for key in ("inception_score", "fid", "sfid", "precision", "recall"):
        published = case["published"].get(key) if not args.files else None
        print(f"  {key:16s} this code {ours[key]:10.4f}    published {published if published is not None else 'n/a'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
