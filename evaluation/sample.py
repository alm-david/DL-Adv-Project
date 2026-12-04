"""Stage 1 of the evaluation, run in the JAX environment: load one checkpoint and generate latents with
sampling.py for every guidance setting. Started by evaluate.py:

    python -m evaluation.sample <unit folder>         (the folder holds unit.json, written by evaluate.py)

Writes into the unit folder
    latents/<setting>/shard_<i>.npy    float32 [n, C, H, W], in the model's scale (divide by latent_scale to decode)
    latents/<setting>/examples.npy     the latents of the example images
    sampled.json                       written last: sizes, timings, latent statistics
Shards that already exist are kept, so an interrupted unit continues where it stopped.

Noise: shard i of every setting, model and checkpoint uses the key fold_in(key(sampling.seed), i), and
sampling.py derives the noise of each batch from it. So the same image index starts from the same noise
everywhere, as long as sampling.batch_size and sampling.shard_size are the same.
"""
import json
import os
import sys
import time
from pathlib import Path

import jax
import numpy as np

import checkpoint
import sampling

SAMPLERS = {"sit": sampling.sample_sit, "repa": sampling.sample_repa, "reg": sampling.sample_reg, "redi": sampling.sample_redi}
EXAMPLE_STREAM = 1_000_000  # fold_in index of the example images' noise, far from any shard index


def log(*args):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def save_array(path, array):
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def load(job, folder):
    """The checkpoint of this unit: a local folder, or a W&B model artifact downloaded into the unit folder."""
    ref = job["checkpoint"]
    if ref["kind"] == "local":
        return checkpoint.load_checkpoint(ref["path"])
    root, t0 = str(folder / "checkpoint"), time.time()
    if job["weights"] == "ema":
        # The raw weights (params.npz) are half of the artifact and are not used: leave them on the server.
        try:
            import wandb

            artifact = wandb.Api().artifact(f"{ref['entity']}/{ref['project']}/{ref['name']}:{ref['version']}", type="model")
            names = [name for name in artifact.manifest.entries if name != "params.npz"]
            log(f"downloading {', '.join(names)} of {ref['name']}:{ref['version']}")
            for name in names:
                artifact.get_entry(name).download(root=root)
            ckpt = checkpoint.load_checkpoint(root)
            log(f"checkpoint ready after {time.time() - t0:.0f} s")
            return ckpt
        except Exception as error:  # any surprise here: fall back to the plain download of everything
            log(f"WARNING: could not download the files one by one ({type(error).__name__}: {error}); downloading the whole artifact")
    ckpt = checkpoint.load_from_wandb(ref["name"], ref["version"], project=ref["project"], entity=ref["entity"], root=root)
    log(f"checkpoint ready after {time.time() - t0:.0f} s")
    return ckpt


def sampler_kwargs(job, setting):
    s = job["sampling"]
    kwargs = dict(sampler=s["sampler"], num_steps=s["num_steps"], batch_size=s["batch_size"],
                  last_step_size=s["last_step_size"], diffusion_scale=s["diffusion_scale"], ode_method=s["ode_method"],
                  cfg_scale=float(setting.get("cfg_scale", 1.0)))
    if "guidance_interval" in setting:
        kwargs["guidance_interval"] = tuple(float(v) for v in setting["guidance_interval"])
    if setting.get("rep_scale") is not None:
        kwargs["rep_scale"] = float(setting["rep_scale"])
    return kwargs


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    job = json.loads((folder / "unit.json").read_text())
    devices = jax.devices()
    log(f"{job['run']} step {job['step']}: jax {jax.__version__} on {devices[0].device_kind}")
    if devices[0].platform != "gpu" and job["require_gpu"]:
        raise SystemExit("ERROR: JAX does not see a GPU (hardware.require_gpu)")

    ckpt = load(job, folder)
    config, model = ckpt["config"], ckpt["model"]
    if config["step"] != job["step"] or config["run"]["name"] != job["run"]:
        raise SystemExit(f"ERROR: the checkpoint is {config['run']['name']} step {config['step']}, expected {job['run']} step {job['step']}")
    variables = ckpt["ema_variables"] if job["weights"] == "ema" else ckpt["variables"]
    if variables is None:
        raise SystemExit("ERROR: this checkpoint has no raw weights (checkpoint.save_raw_params was false); use select.weights: ema")
    params = jax.device_put(variables["params"])
    sample = SAMPLERS[config["run"]["method"]]

    labels = np.load(job["labels"]).astype(np.int32)
    if labels.min() < 0 or labels.max() >= model.num_classes:
        raise SystemExit(f"ERROR: labels outside 0..{model.num_classes - 1} in {job['labels']}")
    shard_size, base_key = job["sampling"]["shard_size"], jax.random.key(job["sampling"]["seed"])
    num_shards = -(-len(labels) // shard_size)
    example_labels = np.asarray(job["examples"]["labels"], np.int32)
    example_key = jax.random.fold_in(jax.random.key(job["examples"]["seed"]), EXAMPLE_STREAM)

    def generate(key, y, kwargs):
        out = sample(model, params, key, y, **kwargs)
        latents = np.asarray(out[0] if isinstance(out, tuple) else out, np.float32)  # REG / ReDi also return their second state
        if not np.isfinite(latents).all():
            raise SystemExit("ERROR: the sampler produced NaN or infinite latents")
        return latents

    summary = {}
    for setting in job["settings"]:
        name, kwargs = setting["name"], sampler_kwargs(job, setting)
        out_dir = folder / "latents" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        evals = kwargs["num_steps"] * (2 if kwargs["sampler"] == "ode" and kwargs["ode_method"] == "heun" else 1)
        log(f"[{name}] {len(labels)} samples in {num_shards} shard(s), {evals} network evaluations each, "
            + ", ".join(f"{k}={v}" for k, v in kwargs.items()))

        write_json(folder / "progress.json", dict(stage="sample", setting=name, done=0, total=len(labels), images_per_second=None, time=time.time()))
        if len(example_labels) and not (out_dir / "examples.npy").exists():
            save_array(out_dir / "examples.npy", generate(example_key, example_labels, dict(kwargs, batch_size=len(example_labels))))

        total, total_sq, count, generated, seconds = 0.0, 0.0, 0, 0, 0.0
        for i in range(num_shards):
            path, y = out_dir / f"shard_{i:04d}.npy", labels[i * shard_size : (i + 1) * shard_size]
            if path.exists():
                latents = np.load(path)
                if len(latents) != len(y):
                    raise SystemExit(f"ERROR: {path} has {len(latents)} latents, expected {len(y)}: it is from other sampling settings")
            else:
                t0 = time.perf_counter()
                latents = generate(jax.random.fold_in(base_key, i), y, kwargs)
                save_array(path, latents)
                generated, seconds = generated + len(y), seconds + time.perf_counter() - t0
                done = min((i + 1) * shard_size, len(labels))
                rate = generated / seconds
                log(f"[{name}] {done}/{len(labels)}  {rate:.1f} images/s (including compilation), about {(len(labels) - done) / rate / 60:.0f} min left")
                write_json(folder / "progress.json", dict(stage="sample", setting=name, done=done, total=len(labels), images_per_second=rate, time=time.time()))
            total, total_sq, count = total + float(latents.sum(dtype=np.float64)), total_sq + float((latents.astype(np.float64) ** 2).sum()), count + latents.size
        mean = total / count
        summary[name] = dict(
            num_samples=len(labels), num_shards=num_shards, seconds=round(seconds, 1),
            images_per_second=round(generated / seconds, 2) if seconds else None,
            latents=dict(mean=round(mean, 5), std=round(float(np.sqrt(max(total_sq / count - mean**2, 0.0))), 5)),
        )
        log(f"[{name}] done; latents mean {summary[name]['latents']['mean']:+.3f}, std {summary[name]['latents']['std']:.3f} (training data: about 0 and 1)")

    write_json(folder / "sampled.json", dict(
        run=job["run"], step=job["step"], latent_scale=config["data"]["latent_scale"], settings=summary,
        device=devices[0].device_kind, jax=jax.__version__,
    ))


if __name__ == "__main__":
    main()
