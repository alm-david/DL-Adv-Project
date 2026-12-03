"""Train one model of the grid (SiT, REPA, REG or ReDi) on the GPU(s) visible to this process.

    python train.py config.yaml --run food101_SiT-S-2_repa-linear_s0 [--set train.num_steps=2000 ...]
    python train.py config.yaml --list          # the run names of the grid

Normally started by launch.py, which gives every run its own GPU(s) through CUDA_VISIBLE_DEVICES.
With several GPUs visible the batch is split over them. Continues from <output_dir>/<experiment>/<run>/state.npz
if that file exists.

Only training happens here: the script logs the losses of the training batches and uploads checkpoints. There
is no validation loss and no generation; all evaluation is left to a later stage that works on the checkpoints.

Exit codes: 0 finished, 75 stopped by a signal after saving its state (run again to continue), other = error.
"""
import argparse
import collections
import json
import os
import platform
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import checkpoint
import grid
import losses
from data import EpochSampler, LatentDataset, Prefetcher, make_layout, pad_to
from schedules import make_schedule

EXIT_INTERRUPTED = 75
AXIS = "dev"  # name of the mesh axis that runs over the GPUs
T_BUCKETS = 4  # the denoising loss is also logged per quarter of t (t = 0 is noise, t = 1 is data)
MAX_INFLIGHT = 2  # training steps handed to the GPU ahead of the one it is working on
CODE_SUFFIXES = (".py", ".yaml", ".yml", ".sbatch", ".sh", ".txt", ".md")


def log(*args):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


# ---------------------------------------------------------------------------------------------------------
# Optimizer and training step
# ---------------------------------------------------------------------------------------------------------


def make_optimizer(tc):
    """AdamW with a constant learning rate (SiT / REPA / REG / ReDi), optionally after global-norm clipping."""
    adam = optax.adamw(tc["learning_rate"], b1=tc["adam_b1"], b2=tc["adam_b2"], eps=tc["adam_eps"],
                       weight_decay=tc["weight_decay"])
    return optax.chain(optax.clip_by_global_norm(tc["grad_clip_norm"]), adam) if tc["grad_clip_norm"] else adam


def lambda_schedule(run):
    """The alignment weight as a function of the training step (0 for the methods without alignment loss)."""
    if run["run"]["method"] in grid.ALIGNED:
        return make_schedule(run["run"]["lambda_schedule"], run["train"]["num_steps"])
    return lambda step: jnp.zeros((), jnp.float32)


def build_step(model, run, layout, mesh, pca):
    """
    Returns the jit-compiled training step:

        train_step(state, batch) -> (state, metrics)     one optimizer step on `layout.batch_size` samples

    With a mesh (several GPUs) the per-GPU function runs on every GPU through `jax.shard_map`: each GPU gets
    its slice of the batch and a full copy of the state, the gradients are summed over the GPUs (`psum`) and
    every GPU then applies the same update, so the copies stay identical.
    """
    spec, tc, dc, method = run["run"], run["train"], run["data"], run["run"]["method"]
    mc = run[method]
    axis = AXIS if mesh is not None else None
    tx = make_optimizer(tc)
    lam_fn = lambda_schedule(run)
    scale, sample_posterior = dc["latent_scale"], dc["sample_posterior"]
    num_classes, feature_dim = dc["num_classes"], dc.get("feature_dim")
    p_label, size = run["model"]["class_dropout_prob"], run["model"]["input_size"]
    latent_shape = (run["model"]["in_channels"], size, size)

    def per_sample_loss(params, mb, rand, lam):
        """mb: rows of the data files, rand: their random draws. Returns (total (n,), parts dict of (n,))."""
        mean, std = jnp.split(mb["vae"], 2, axis=1)
        x = (mean + std * rand["eps"] if sample_posterior else mean) * scale
        y = losses.drop_labels(mb["y"], rand["drop_label"], num_classes)
        variables, t, noise = {"params": params}, rand["t"], rand["noise"]
        if method == "sit":
            return losses.sit_loss(model, variables, x, y, t, noise)
        feats = mb["feats"].astype(jnp.float32)  # [n, 1 + T, D], token 0 = class token
        if method == "repa":
            return losses.repa_loss(model, variables, x, y, feats[:, 1:], t, noise, lam=lam)
        if method == "reg":
            return losses.reg_loss(model, variables, x, y, feats[:, 0], feats[:, 1:], t, noise, rand["noise_cls"],
                                   lam=lam, beta=mc["beta"])
        z = model.features_to_z(pca, feats[:, 1:])
        return losses.redi_loss(model, variables, x, y, z, t, noise, rand["noise_z"], rand["keep_z"], lam_z=mc["lambda_z"])

    def draw(key):
        """The random draws of ONE training sample, from its own key."""
        k_eps, k_t, k_noise, k_label, k_extra, k_keep = jax.random.split(key, 6)
        rand = {"eps": jax.random.normal(k_eps, latent_shape), "t": jax.random.uniform(k_t),
                "noise": jax.random.normal(k_noise, latent_shape), "drop_label": jax.random.uniform(k_label) < p_label}
        if method == "reg":
            rand["noise_cls"] = jax.random.normal(k_extra, (feature_dim,))
        if method == "redi":
            rand["noise_z"] = jax.random.normal(k_extra, (mc["z_channels"], size, size))
            rand["keep_z"] = (jax.random.uniform(k_keep) >= mc["z_drop_prob"]).astype(jnp.float32)
        return rand

    def weighted_sums(total, parts, t, w):
        sums = {name: jnp.sum(value * w) for name, value in parts.items()}
        sums["loss"], sums["count"] = jnp.sum(total * w), jnp.sum(w)
        bucket = jnp.clip((t * T_BUCKETS).astype(jnp.int32), 0, T_BUCKETS - 1)
        onehot = jax.nn.one_hot(bucket, T_BUCKETS) * w[:, None]
        sums["denoise_t"], sums["count_t"] = parts["denoise"] @ onehot, jnp.sum(onehot, axis=0)
        return sums

    def device_train(state, batch):
        """Runs on every GPU. batch: this GPU's n_micro * micro slots of the global batch."""
        step, params = state["step"], state["params"]
        lam = lam_fn(step)
        # Every sample draws from its own key (seed, step, position in the batch). The result is therefore
        # the same however the batch is split into passes and over GPUs (up to floating-point summation order).
        step_key = jax.random.fold_in(jax.random.split(jax.random.key(spec["seed"]))[1], step)
        # Differentiate with respect to this GPU's own copy; the sum over GPUs is the explicit psum below.
        local = jax.tree.map(lambda p: lax.pcast(p, axis, to="varying"), params) if axis else params

        def micro_loss(p, mb):
            rand = jax.vmap(lambda slot: draw(jax.random.fold_in(step_key, slot)))(mb["slot"])
            total, parts = per_sample_loss(p, mb, rand, lam)
            sums = weighted_sums(total, parts, rand["t"], mb["w"])
            return sums["loss"] / layout.batch_size, sums  # padding has weight 0: the mean over the real samples

        def accumulate(acc, mb):
            return jax.tree.map(jnp.add, acc, jax.grad(micro_loss, has_aux=True)(local, mb)), None

        mbs = jax.tree.map(lambda a: a.reshape((layout.n_micro, layout.micro) + a.shape[1:]), batch)
        acc = jax.grad(micro_loss, has_aux=True)(local, jax.tree.map(lambda a: a[0], mbs))
        if layout.n_micro > 1:  # gradient accumulation: the gradient of one big batch at a fraction of the memory
            acc, _ = lax.scan(accumulate, acc, jax.tree.map(lambda a: a[1:], mbs))
        grads, sums = lax.psum(acc, axis) if axis else acc

        updates, opt_state = tx.update(grads, state["opt_state"], params)
        params = optax.apply_updates(params, updates)
        ema = jax.tree.map(lambda e, p: e + (1.0 - tc["ema_decay"]) * (p - e), state["ema_params"], params)
        metrics = {"sums": sums, "lam": lam, "grad_norm": optax.global_norm(grads),
                   "update_norm": optax.global_norm(updates), "param_norm": optax.global_norm(params)}
        return {"step": step + 1, "params": params, "ema_params": ema, "opt_state": opt_state}, metrics

    if mesh is None:
        return jax.jit(device_train, donate_argnums=0)
    train_step = jax.shard_map(device_train, mesh=mesh, in_specs=(P(), P(AXIS)), out_specs=(P(), P()))
    return jax.jit(train_step, donate_argnums=0)


def summarize(sums):
    """Sums over samples (numpy) -> mean losses."""
    n = max(float(sums["count"]), 1.0)
    out = {"loss": sums["loss"] / n, "loss_denoise": sums["denoise"] / n}
    for i in range(T_BUCKETS):
        name = f"loss_denoise_t{i / T_BUCKETS:.2f}-{(i + 1) / T_BUCKETS:.2f}"
        out[name] = sums["denoise_t"][i] / max(float(sums["count_t"][i]), 1.0)
    for part in ("cos", "cos_cls", "cos_patch"):
        if part in sums:
            out[part.replace("cos", "cos_sim")] = sums[part] / n
    if "cls" in sums:
        out["loss_cls"] = sums["cls"] / n
    if "z" in sums:
        out["loss_z"] = sums["z"] / max(float(sums["z_kept"]), 1.0)  # over the samples whose z was kept
        out["z_kept_fraction"] = sums["z_kept"] / n
    return {k: float(v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------
# State: init, save, load
# ---------------------------------------------------------------------------------------------------------


def init_state(model, run, tx):
    """Fresh training state as numpy arrays. EMA starts as a copy of the initial weights (SiT)."""
    init_key = jax.random.split(jax.random.key(run["run"]["seed"]))[0]
    variables = model.init(init_key, *checkpoint.example_inputs(run), train=False)
    assert set(variables) == {"params"}, f"unexpected variable collections {set(variables)}"
    params = jax.device_get(variables["params"])
    return {"step": np.int32(0), "params": params, "ema_params": jax.tree.map(np.copy, params),
            "opt_state": jax.device_get(tx.init(params))}


def save_state(path, state, meta):
    """Everything needed to continue training, in one .npz, written atomically."""
    arrays = {"meta": np.array(json.dumps(dict(meta, step=int(state["step"]))))}
    arrays.update({f"params/{k}": v for k, v in checkpoint.flatten(state["params"]).items()})
    arrays.update({f"ema/{k}": v for k, v in checkpoint.flatten(state["ema_params"]).items()})
    arrays.update({f"opt/{i:05d}": np.asarray(leaf) for i, leaf in enumerate(jax.tree.leaves(state["opt_state"]))})
    tmp = path.with_name("state.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_state(path, template):
    """Read a saved state; `template` (a fresh state) supplies the tree structures and is used to check shapes."""
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        params = checkpoint.unflatten({k[len("params/"):]: f[k] for k in f.files if k.startswith("params/")})
        ema = checkpoint.unflatten({k[len("ema/"):]: f[k] for k in f.files if k.startswith("ema/")})
        opt_leaves = [f[k] for k in sorted(f.files) if k.startswith("opt/")]
    state = {"step": np.int32(meta["step"]), "params": params, "ema_params": ema,
             "opt_state": jax.tree.unflatten(jax.tree.structure(template["opt_state"]), opt_leaves)}
    want = jax.tree.map(np.shape, template)
    if jax.tree.structure(state) != jax.tree.structure(template) or jax.tree.map(np.shape, state) != want:
        raise ValueError(f"{path} does not fit the model built from the current config")
    return state, meta


# ---------------------------------------------------------------------------------------------------------
# ReDi: PCA of the encoder features
# ---------------------------------------------------------------------------------------------------------


def load_or_fit_pca(model, run, train_set, exp_dir):
    """
    The PCA projection of ReDi, fitted once per (dataset, encoder, settings) on the training split and
    cached in <output_dir>/<experiment>/pca/, so that all runs of the experiment share the same projection.
    """
    from modeling.ReDi import PCA, load_pca, save_pca

    rc, n = run["redi"], len(train_set)
    count = n if rc["pca_num_images"] is None else min(int(rc["pca_num_images"]), n)
    name = f"{run['run']['dataset']}_{run['data']['encoder']}_pca{rc['z_channels']}_{rc['pca_normalize']}_n{count}.npz"
    path = exp_dir / "pca" / name
    if not path.exists():
        log(f"fitting the ReDi PCA on the patch tokens of {count} training images ...")
        rows = np.sort(np.random.default_rng(0).choice(n, size=count, replace=False)) if count < n else np.arange(n)
        chunks = (train_set.feats[rows[i : i + 256], 1:] for i in range(0, count, 256))
        pca = model.fit_pca(chunks, normalize=rc["pca_normalize"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{socket.gethostname()}.{os.getpid()}.npz")
        save_pca(str(tmp), pca)
        try:
            os.link(tmp, path)  # atomic and never overwrites: if another run was faster, its file is kept
        except FileExistsError:
            pass
        except OSError:  # a file system without hard links
            if not path.exists():
                os.replace(tmp, path)
        tmp.unlink(missing_ok=True)
    pca = load_pca(str(path))
    log(f"ReDi PCA: {path}")
    # numpy constants: they are baked into the compiled step, whatever devices it runs on
    return PCA(*(np.asarray(a) for a in pca))


# ---------------------------------------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------------------------------------


def runtime_info(run, layout, devices):
    """Where and with what this process runs; stored in the W&B config next to the run's config."""
    info = {
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "devices": [str(d) for d in devices],
        "device_kind": getattr(devices[0], "device_kind", None),
        "layout": dict(n_dev=layout.n_dev, n_micro=layout.n_micro, micro=layout.micro, slots=layout.slots),
        "python": platform.python_version(),
        "command": " ".join(sys.argv),
        "versions": {m.__name__: m.__version__ for m in (jax, np, optax)},
    }
    import flax

    info["versions"]["flax"] = flax.__version__
    try:
        code_dir = Path(__file__).resolve().parent
        info["git_commit"] = subprocess.run(["git", "-C", str(code_dir), "rev-parse", "HEAD"], capture_output=True,
                                            text=True, timeout=10).stdout.strip() or None
    except Exception:
        info["git_commit"] = None
    return info


def start_wandb(run, run_dir, exp_dir, extra_config, gpu_ids):
    """Start or resume the W&B run of this model. Falls back to offline mode if the server cannot be reached."""
    import wandb

    wc, spec = run["wandb"], run["run"]
    id_file = run_dir / "wandb_id.txt"
    if not id_file.exists():
        id_file.write_text(secrets.token_hex(4))  # the W&B run id; kept so that a resumed run continues the same W&B run
    schedule = spec["lambda_schedule"]["name"] if spec["lambda_schedule"] else None
    settings = dict(init_timeout=180)
    if gpu_ids:
        settings["x_stats_gpu_device_ids"] = gpu_ids  # system metrics of this run's GPUs only
    kwargs = dict(
        project=wc["project"], entity=wc["entity"], group=run["experiment"], job_type="train", name=spec["name"],
        id=id_file.read_text().strip(), resume="allow", dir=str(exp_dir), config=dict(run, **extra_config),
        allow_val_change=True, settings=wandb.Settings(**settings),
        tags=[spec["dataset"], spec["backbone"], spec["method"], f"seed-{spec['seed']}"] + ([f"lambda-{schedule}"] if schedule else []),
    )
    try:
        wb = wandb.init(mode=wc["mode"], **kwargs)
    except Exception as error:
        if wc["mode"] != "online":
            raise
        log(f"WARNING: could not start an online W&B run ({type(error).__name__}: {error}).")
        log(f"         Logging offline instead; upload later with `wandb sync {exp_dir}/wandb/offline-run-*`.")
        wb = wandb.init(mode="offline", **kwargs)
    wb.define_metric("step")
    wb.define_metric("*", step_metric="step")
    if wc["log_code"] and wc["mode"] != "disabled":
        code = wandb.Artifact(f"{run['experiment']}_code", type="code")
        for path in sorted(Path(__file__).resolve().parent.iterdir()):
            if path.is_file() and path.suffix in CODE_SUFFIXES:
                code.add_file(str(path))
        wb.log_artifact(code)
    return wb


def upload_checkpoint(wb, run, folder, step, aliases, train_metrics):
    """Log a checkpoint folder as a version of the run's model artifact and wait until it is stored."""
    import wandb

    spec = run["run"]
    metadata = dict(step=int(step), experiment=run["experiment"], **{k: spec[k] for k in ("name", "dataset", "backbone", "method", "seed")},
                    lambda_schedule=spec["lambda_schedule"], train_metrics=train_metrics)
    artifact = wandb.Artifact(checkpoint.artifact_name(run), type="model", metadata=metadata)
    artifact.add_dir(str(folder))
    wb.log_artifact(artifact, aliases=aliases)
    if not wb.offline and not wb.disabled:
        artifact.wait(timeout=3600)


# ---------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------


def is_out_of_memory(error):
    text = str(error)
    return "RESOURCE_EXHAUSTED" in text or "out of memory" in text.lower()


def data_stats(run, train_set, model, pca):
    """A few numbers on the first training samples, to catch a wrong scale early (logged to W&B)."""
    sample = train_set.take(np.arange(min(512, len(train_set))))
    mean, std = np.split(sample["vae"], 2, axis=1)
    stats = {"latent_std_scaled": float(mean.std() * run["data"]["latent_scale"]),
             "posterior_std_scaled": float(std.mean() * run["data"]["latent_scale"])}
    if "feats" in sample:
        feats = sample["feats"].astype(np.float32)
        stats["class_token_std"] = float(feats[:, 0].std())
        stats["class_token_norm"] = float(np.linalg.norm(feats[:, 0], axis=-1).mean())
        stats["patch_token_norm"] = float(np.linalg.norm(feats[:, 1:], axis=-1).mean())
        if pca is not None:
            z = np.asarray(model.features_to_z(pca, feats[:64, 1:]))
            stats["redi_z_std_per_channel"] = [float(s) for s in z.std(axis=(0, 2, 3))]
            stats["redi_pca_explained_variance"] = [float(v) for v in pca.explained_variance]
            stats["redi_pca_scale"] = [float(v) for v in pca.scale]
    return stats


def train(run, args):
    spec, tc, lc, cc = run["run"], run["train"], run["logging"], run["checkpoint"]
    method, num_steps = spec["method"], int(tc["num_steps"])
    exp_dir = Path(run["output_dir"]) / run["experiment"]
    run_dir = exp_dir / spec["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE").exists() and not args.force:
        log(f"{spec['name']}: already finished ({run_dir}/DONE exists), nothing to do")
        return 0

    stop = {"signal": None}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, lambda signum, frame: stop.update(signal=signum))

    # ---- devices ----
    devices = jax.devices()
    if jax.default_backend() != "gpu" and run["hardware"]["require_gpu"] and not args.cpu_devices:
        raise RuntimeError(
            "JAX does not see a GPU (backend: %s). Check the jax[cuda12] installation and the NVIDIA driver; "
            "set hardware.require_gpu=false to train on CPU anyway." % jax.default_backend()
        )
    n_dev = len(devices)
    mesh = Mesh(np.array(devices), (AXIS,)) if n_dev > 1 else None
    log(f"run {spec['name']} on {socket.gethostname()}: {n_dev} x {getattr(devices[0], 'device_kind', devices[0])}")

    def put(tree, split):
        """numpy -> device(s). split=True: one slice of the leading axis per GPU; False: a full copy on every GPU."""
        return jax.device_put(tree) if mesh is None else jax.device_put(tree, NamedSharding(mesh, P(AXIS) if split else P()))

    # ---- data ----
    need_feats = method != "sit"
    train_set = LatentDataset(run["data"]["dir"], spec["dataset"], spec["train_split"], run["data"]["encoder"], need_feats)
    run["data"]["num_classes"], run["data"]["num_train"] = len(train_set.classes), len(train_set)
    if need_feats:
        run["data"]["feature_tokens"], run["data"]["feature_dim"] = (int(s) for s in train_set.feats.shape[1:])
    latent_shape = (2 * run["model"]["in_channels"], run["model"]["input_size"], run["model"]["input_size"])
    if train_set.vae.shape[1:] != latent_shape:
        raise ValueError(f"VAE files have shape {train_set.vae.shape[1:]} per image, the model expects {latent_shape}")
    sampler = EpochSampler(len(train_set), tc["batch_size"], spec["seed"])

    # ---- model ----
    model = checkpoint.build_model(run)
    if method in grid.ALIGNED:
        tokens = (run["model"]["input_size"] // model.patch_size) ** 2
        if run["data"]["feature_tokens"] - 1 != tokens:
            raise ValueError(f"{method}: the model has {tokens} tokens but the encoder files have "
                             f"{run['data']['feature_tokens'] - 1} patch tokens; they must match for the alignment loss")
    pca = load_or_fit_pca(model, run, train_set, exp_dir) if method == "redi" else None
    tx = make_optimizer(tc)

    # ---- state: resume or start ----
    config_file, state_file = run_dir / "config.json", run_dir / "state.npz"
    host_state, meta = init_state(model, run, tx), {"train_seconds": 0.0}
    n_params = int(sum(np.size(p) for p in jax.tree.leaves(host_state["params"])))
    if state_file.exists():
        changes = grid.diff(json.loads(config_file.read_text())["identity"], grid.identity(run))
        if changes and not args.force:
            raise RuntimeError(
                f"{run_dir} holds a run that was started with a different config:\n  " + "\n  ".join(changes) +
                "\nUse a new `experiment` name, delete that folder, or pass --force to continue with the new values."
            )
        host_state, meta = load_state(state_file, host_state)
        log(f"resuming from step {int(host_state['step'])} ({state_file})")
    config_file.write_text(json.dumps({"identity": grid.identity(run), "run": run}, indent=2))
    start_step = int(host_state["step"])

    # ---- compile, with the first training step as the memory test ----
    microbatch = int(tc["microbatch_size"])
    while True:
        layout = make_layout(tc["batch_size"], n_dev, microbatch)
        train_step = build_step(model, run, layout, mesh, pca)

        def make_batch(step, layout=layout):
            return put(pad_to(train_set.take(sampler.indices(step)), layout.slots), split=True)

        state, loader = put(host_state, split=False), None
        if start_step >= num_steps:
            break
        loader = Prefetcher(make_batch, start_step, num_steps)
        log(f"layout: {layout.n_dev} GPU(s) x {layout.n_micro} pass(es) x {layout.micro} samples "
            f"({layout.slots - layout.batch_size} padding); compiling the training step ...")
        try:
            t0 = time.perf_counter()
            state, first_metrics = train_step(state, loader.get(start_step))
            jax.block_until_ready(first_metrics)
            log(f"first step done in {time.perf_counter() - t0:.0f} s (includes compilation)")
            break
        except Exception as error:
            loader.close()
            if not is_out_of_memory(error) or layout.micro <= 1:
                raise
            microbatch = max(layout.micro // 2, 1)
            log(f"out of GPU memory with {layout.micro} samples per pass; retrying with at most {microbatch}")
    del host_state

    # ---- W&B ----
    gpu_ids = [int(g) for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip().isdigit()]
    extra = {"runtime": runtime_info(run, layout, devices), "num_params": n_params,
             "steps_per_epoch": sampler.steps_per_epoch, "data_stats": data_stats(run, train_set, model, pca)}
    log(f"{n_params / 1e6:.2f}M parameters, {len(train_set)} training images, {sampler.steps_per_epoch} steps per epoch, "
        f"{num_steps} steps = {num_steps / sampler.steps_per_epoch:.1f} epochs; data stats: {extra['data_stats']}")
    wb = start_wandb(run, run_dir, exp_dir, extra, gpu_ids)

    def save(reason):
        t0 = time.perf_counter()
        save_state(state_file, jax.device_get(state), dict(meta, layout_micro=layout.micro))
        log(f"saved state at step {int(state['step'])} ({reason}, {time.perf_counter() - t0:.1f} s)")

    def write_checkpoint(folder, aliases):
        keys = ("step", "params", "ema_params") if cc["save_raw_params"] else ("step", "ema_params")
        current = jax.device_get({k: state[k] for k in keys})
        checkpoint.save_checkpoint(folder, run, current["step"], current.get("params"), current["ema_params"], train_set.classes, pca)
        upload_checkpoint(wb, run, folder, current["step"], aliases, last_train)
        log(f"checkpoint of step {int(current['step'])} written to {folder} and logged to W&B as {aliases}")

    # ---- training loop ----
    window, inflight, last_train = [], collections.deque(), {}  # last_train: the most recent logged training metrics
    window_start, wait_time, session_start = time.perf_counter(), 0.0, time.perf_counter()
    timed_steps, paused = 0, 0.0  # for steps/s: steps started in this window, time spent uploading / saving

    def flush(done):
        """Fetch the metrics of the steps since the last log (this waits for the GPU) and turn them into means."""
        nonlocal window, window_start, wait_time, timed_steps, paused
        host = jax.device_get(window)
        elapsed = time.perf_counter() - window_start - paused
        sums = jax.tree.map(lambda *leaves: np.sum(leaves, axis=0), *[m["sums"] for m in host])
        grad_norms = np.array([m["grad_norm"] for m in host])
        rate = timed_steps / elapsed if timed_steps else None  # None: only the compilation step so far
        out = {f"train/{k}": v for k, v in summarize(sums).items()}
        out.update({
            "train/learning_rate": float(tc["learning_rate"]),
            "train/grad_norm": float(grad_norms.mean()), "train/grad_norm_max": float(grad_norms.max()),
            "train/update_norm": float(np.mean([m["update_norm"] for m in host])),
            "train/param_norm": float(host[-1]["param_norm"]), "train/epoch": done / sampler.steps_per_epoch,
        })
        if rate:
            out.update({"perf/steps_per_sec": rate, "perf/samples_per_sec": rate * tc["batch_size"],
                        "perf/data_wait_fraction": wait_time / elapsed})
        if tc["grad_clip_norm"]:
            out["train/clipped_fraction"] = float((grad_norms > tc["grad_clip_norm"]).mean())
        if method in grid.ALIGNED:
            out["train/lambda"] = float(host[-1]["lam"])
        memory = [d.memory_stats() for d in devices]
        if all(memory):
            out["perf/gpu_mem_peak_gb"] = max(m.get("peak_bytes_in_use", 0) for m in memory) / 2**30
        if not np.isfinite(out["train/loss"]):
            raise FloatingPointError(f"the training loss is {out['train/loss']} at step {done}")
        eta = (num_steps - done) / rate / 3600 if rate else None
        log(f"step {done}/{num_steps}  loss {out['train/loss']:.4f}  denoise {out['train/loss_denoise']:.4f}  "
            f"grad {out['train/grad_norm']:.3f}" + (f"  {rate:.2f} steps/s  ETA {eta:.1f} h" if rate else ""))
        (run_dir / "progress.json").write_text(json.dumps(dict(
            step=done, num_steps=num_steps, steps_per_sec=rate, loss=out["train/loss"], eta_hours=eta, time=time.time())))
        window, window_start, wait_time, timed_steps, paused = [], time.perf_counter(), 0.0, 0, 0.0
        return out

    interrupted = False
    for step in range(start_step, num_steps):
        if step == start_step:
            metrics = first_metrics  # this step already ran above, as the memory test
        else:
            t0 = time.perf_counter()
            batch = loader.get(step)
            wait_time += time.perf_counter() - t0
            state, metrics = train_step(state, batch)
            timed_steps += 1
        window.append(metrics)
        inflight.append(metrics["grad_norm"])
        if len(inflight) > MAX_INFLIGHT:  # wait for an older step: keeps the GPU's queue short and bounded
            inflight.popleft().block_until_ready()

        done = step + 1
        final = done == num_steps
        upload = bool(cc["artifact_every"]) and done % cc["artifact_every"] == 0 and not final
        stopping = stop["signal"] is not None  # read once; a signal arriving later in this iteration waits for the next
        save_now = done % cc["state_every"] == 0 or upload or final or stopping
        if done % lc["log_every"] == 0 or save_now:
            out = flush(done)  # also checks that the loss is finite before anything is saved
            last_train = {k: v for k, v in out.items() if k.startswith("train/")}
            wb.log(dict(out, step=done))
        pause_start = time.perf_counter()
        if upload:
            folder = run_dir / "checkpoints" / f"step-{done}"
            try:
                write_checkpoint(folder, [f"step-{done}", "latest"])
                if not cc["keep_local"] and not wb.offline and not wb.disabled:
                    shutil.rmtree(folder)
            except Exception as error:  # training goes on; the checkpoint stays on disk
                log(f"WARNING: uploading the checkpoint of step {done} failed ({type(error).__name__}: {error}); kept {folder}")
        if save_now:
            meta["train_seconds"] += time.perf_counter() - session_start
            session_start = time.perf_counter()
            save(f"signal {stop['signal']}" if stopping else "final" if final else "periodic")
        paused += time.perf_counter() - pause_start
        if stopping and not final:
            interrupted = True
            break
    if loader is not None:
        loader.close()

    if interrupted:
        log(f"stopped by signal {stop['signal']} at step {int(state['step'])}; run again to continue")
        wb.finish(exit_code=EXIT_INTERRUPTED)
        return EXIT_INTERRUPTED

    # ---- final model ----
    write_checkpoint(run_dir / "final", [f"step-{num_steps}", "final", "latest"])
    wb.summary.update({"train_hours": meta["train_seconds"] / 3600, "finished_step": num_steps})
    wb.finish()
    (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    log(f"finished {spec['name']}: {num_steps} steps in {meta['train_seconds'] / 3600:.2f} h of training")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--run", help="name of the run to train (see --list)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. train.num_steps=2000")
    parser.add_argument("--list", action="store_true", help="print the run names of the grid and exit")
    parser.add_argument("--force", action="store_true", help="continue a run although its config changed (e.g. more steps), also if it had finished")
    parser.add_argument("--cpu-devices", type=int, default=0, help="testing without GPUs: run on this many virtual CPU devices")
    args = parser.parse_args()

    cfg = grid.load_config(args.config, args.set)
    if args.list:
        print("\n".join(spec["name"] for spec in grid.expand_grid(cfg)))
        return 0
    if not args.run:
        parser.error("--run is required (or --list)")
    run = grid.resolve_run(cfg, grid.find_run(cfg, args.run))

    # These must be set before JAX initialises its backend.
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(run["hardware"]["mem_fraction"]))
    if args.cpu_devices:
        jax.config.update("jax_platforms", "cpu")
        jax.config.update("jax_num_cpu_devices", args.cpu_devices)
    if run["train"]["matmul_precision"] != "default":
        jax.config.update("jax_default_matmul_precision", run["train"]["matmul_precision"])
    return train(run, args)


if __name__ == "__main__":
    sys.exit(main())
