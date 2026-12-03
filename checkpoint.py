"""Building the models and saving / loading checkpoints, locally and as W&B artifacts.

A checkpoint is a folder (and a W&B artifact of type "model") with

    config.json       the complete config of the run (grid cell, model, method, data, training) plus "step"
    params.npz        raw weights (absent if checkpoint.save_raw_params is false)
    ema_params.npz    EMA weights, the ones the papers evaluate
    classes.txt       class names, label = line index
    pca.npz           ReDi only: the PCA projection (ReDi.load_pca)

In the evaluation script:

    from checkpoint import load_from_wandb
    ckpt = load_from_wandb("sit-s-repro_food101_SiT-S-2_repa-linear_s0", "final")    # or "step-50000", "latest"
    model, variables = ckpt["model"], ckpt["ema_variables"]
    out = model.apply(variables, x, t, y, cfg_scale, method="forward_with_cfg")

Artifact name: <experiment>_<run name>; aliases: step-<n> for every upload, final for the last, latest.
Conventions needed for sampling are in ckpt["config"]["conventions"].
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
from flax import traverse_util

CONVENTIONS = {
    "time": "t = 0 is noise, t = 1 is data: x_t = t * data + (1 - t) * noise (as SiT.py and the SiT reference code)",
    "prediction": "velocity = data - noise; the model is called with t in [0, 1]",
    "latents": "model space = SD-VAE latent * data.latent_scale; divide by it before decoding",
    "null_class": "label index data.num_classes is the unconditional class (classifier-free guidance)",
    "reg_class_token": "raw DINOv2 x_norm_clstoken, noised with the same t as the latents; sample it from N(0, I) at t = 0",
    "redi_z": "ReDi.features_to_z(pca, patch tokens): PCA, then bilinear resize to the latent resolution",
}


def artifact_name(run):
    return f"{run['experiment']}_{run['run']['name']}"


def build_model(run):
    """The flax module of a run. `run` is the resolved config with data.num_classes / data.feature_dim filled in."""
    from modeling.SiT import SiT, SiT_configs
    from modeling.REPA import REPA
    from modeling.REG import REG
    from modeling.ReDi import ReDi

    spec, method = run["run"], run["run"]["method"]
    if spec["backbone"] not in SiT_configs:
        raise KeyError(f"unknown backbone '{spec['backbone']}', SiT.py defines {sorted(SiT_configs)}")
    kwargs = dict(SiT_configs[spec["backbone"]], num_classes=run["data"]["num_classes"], **run["model"])
    if method == "sit":
        return SiT(**kwargs)
    mc = run[method]
    if method in ("repa", "reg"):
        cls = REPA if method == "repa" else REG
        return cls(**kwargs, encoder_depth=mc["encoder_depth"], z_dim=run["data"]["feature_dim"],
                   projector_dim=mc["projector_dim"])
    return ReDi(**kwargs, z_channels=mc["z_channels"], merge_tokens=mc["merge_tokens"])


def example_inputs(run, n=1):
    """Zero inputs with the shapes the run's model expects: (x, t, y) plus the class token (REG) or z (ReDi)."""
    m, size = run["model"], run["model"]["input_size"]
    inputs = [np.zeros((n, m["in_channels"], size, size), np.float32), np.zeros((n,), np.float32), np.zeros((n,), np.int32)]
    if run["run"]["method"] == "reg":
        inputs.append(np.zeros((n, run["data"]["feature_dim"]), np.float32))
    if run["run"]["method"] == "redi":
        inputs.append(np.zeros((n, run["redi"]["z_channels"], size, size), np.float32))
    return inputs


def flatten(tree):
    """Nested dict of arrays -> {"a/b/c": numpy array}."""
    return {"/".join(path): np.asarray(leaf) for path, leaf in traverse_util.flatten_dict(tree).items()}


def unflatten(flat):
    return traverse_util.unflatten_dict({tuple(key.split("/")): value for key, value in flat.items()})


def save_checkpoint(folder, run, step, params, ema_params, classes, pca=None):
    """Write a checkpoint folder (first to a temporary folder, then renamed, so it is never half-written)."""
    folder = Path(folder)
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    config = dict(run, step=int(step), conventions=CONVENTIONS)
    (tmp / "config.json").write_text(json.dumps(config, indent=2))
    if params is not None:
        np.savez(tmp / "params.npz", **flatten(params))
    np.savez(tmp / "ema_params.npz", **flatten(ema_params))
    (tmp / "classes.txt").write_text("\n".join(classes) + "\n")
    if pca is not None:
        from modeling.ReDi import save_pca

        save_pca(str(tmp / "pca.npz"), pca)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(tmp, folder)
    return folder


def load_checkpoint(folder):
    """
    Load a checkpoint folder. Returns a dict with
        config          the run's config (dict), config["step"] = training step of the weights
        model           the flax module (SiT, REPA, REG or ReDi)
        variables       {"params": raw weights}, for model.apply(variables, ...); None if they were not saved
        ema_variables   {"params": EMA weights}
        classes         list of class names
        pca             ReDi.PCA or None
    """
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())

    def read(name):
        with np.load(folder / name) as f:
            return {"params": unflatten({key: f[key] for key in f.files})}

    pca = None
    if (folder / "pca.npz").exists():
        from modeling.ReDi import load_pca

        pca = load_pca(str(folder / "pca.npz"))
    return dict(
        config=config,
        model=build_model(config),
        variables=read("params.npz") if (folder / "params.npz").exists() else None,
        ema_variables=read("ema_params.npz"),
        classes=(folder / "classes.txt").read_text().splitlines(),
        pca=pca,
    )


def load_from_wandb(name, alias="final", project="DL-Adv-Project", entity=None, root=None):
    """
    Download a model artifact and load it (see `load_checkpoint`).

    name: artifact name, <experiment>_<run name>, e.g. "sit-s-repro_food101_SiT-S-2_repa-linear_s0"
    alias: "final", "latest" or "step-<n>"
    root: download folder (default: ./artifacts/<name>:<version>)
    Inside an active W&B run the artifact is recorded as an input of that run.
    """
    import wandb

    path = "/".join(part for part in (entity, project, f"{name}:{alias}") if part)
    artifact = wandb.run.use_artifact(path, type="model") if wandb.run is not None else wandb.Api().artifact(path, type="model")
    return load_checkpoint(artifact.download(root=root))
