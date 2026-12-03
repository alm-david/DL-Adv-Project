"""Config loading, grid expansion and run names.

Pure Python (no jax), so launch.py can import it without touching a GPU.

    cfg  = load_config("config.yaml", ["train.num_steps=2000"])    # YAML plus `--set a.b=value` overrides
    runs = expand_grid(cfg)                                        # one entry per model to train
    run  = resolve_run(cfg, runs[0])                               # the full config of that one model
"""
import copy
import json
import re
from pathlib import Path

import yaml

METHODS = ("sit", "repa", "reg", "redi")
ALIGNED = ("repa", "reg")  # methods with an alignment weight lambda: one model per entry of grid.lambda_schedules
# (training split, held-out split) as written by prepare_data.py. Training reads only the first; the name of
# the second is stored in every run's config for the evaluation stage.
SPLITS = {"food101": ("train", "test"), "imagenette": ("train", "val")}
SCHEDULE_ARGS = {
    "constant": ({"value"}, set()),  # (required, optional)
    "linear": ({"start", "end"}, {"begin_step", "end_step"}),
}
# Sections of a run's config that may differ between two submissions of the same run (see `identity`).
NOT_IDENTITY = ("output_dir", "logging", "checkpoint", "wandb", "hardware")

_FLOAT = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")


def _fix_floats(node):
    """PyYAML reads `1e-4` as a string (YAML 1.1 wants `1.0e-4`); turn such strings into floats."""
    if isinstance(node, dict):
        return {k: _fix_floats(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_fix_floats(v) for v in node]
    if isinstance(node, str) and _FLOAT.fullmatch(node):
        return float(node)
    return node


def _deep_update(base, extra, path=""):
    for key, value in extra.items():
        if key not in base:
            raise KeyError(f"unknown config key '{path}{key}'")
        if isinstance(value, dict) and isinstance(base[key], dict):
            _deep_update(base[key], value, f"{path}{key}.")
        else:
            base[key] = value


def load_config(path, overrides=()):
    """Read the YAML file and apply overrides of the form `section.key=value` (value parsed as YAML)."""
    cfg = _fix_floats(yaml.safe_load(Path(path).read_text()))
    for item in overrides:
        key, eq, value = item.partition("=")
        if not eq:
            raise ValueError(f"override '{item}' is not of the form key=value")
        *parents, leaf = key.strip().split(".")
        free = parents[:1] == ["dataset_overrides"]  # this section starts empty; its keys are checked in validate()
        node = cfg
        for i, part in enumerate(parents):
            if free and not isinstance(node.get(part), dict):
                node[part] = {}
            if not isinstance(node.get(part), dict):
                raise KeyError(f"override '{key}': there is no config section '{'.'.join(parents[: i + 1])}'")
            node = node[part]
        if not free and leaf not in node:
            raise KeyError(f"override '{key}': unknown key (a typo?). Known keys there: {sorted(node)}")
        node[leaf] = _fix_floats(yaml.safe_load(value))
    validate(cfg)
    return cfg


def validate(cfg):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", str(cfg["experiment"])):
        raise ValueError("experiment: use letters, digits, '.', '_' and '-' only (it becomes part of folder and W&B artifact names)")
    g = cfg["grid"]
    for key in ("datasets", "backbones", "methods", "seeds"):
        if not isinstance(g[key], list) or not g[key]:
            raise ValueError(f"grid.{key} must be a non-empty list")
        if len(set(map(str, g[key]))) != len(g[key]):
            raise ValueError(f"grid.{key} has duplicates")
    for d in g["datasets"]:
        if d not in SPLITS:
            raise ValueError(f"unknown dataset '{d}', expected one of {sorted(SPLITS)}")
    for m in g["methods"]:
        if m not in METHODS:
            raise ValueError(f"unknown method '{m}', expected one of {METHODS}")
    if any(m in ALIGNED for m in g["methods"]):
        entries = g["lambda_schedules"]
        if not isinstance(entries, list) or not entries or not all(isinstance(s, dict) and isinstance(s.get("name"), str) for s in entries):
            raise ValueError("grid.lambda_schedules must be a non-empty list of entries like "
                             "{name: const, type: constant, value: 0.5} (YAML needs the space after each colon)")
        names = [s["name"] for s in entries]
        if len(set(names)) != len(names):
            raise ValueError(f"grid.lambda_schedules: the names {names} are not unique")
        for s in g["lambda_schedules"]:
            if not re.fullmatch(r"[A-Za-z0-9.]+", s["name"]):
                raise ValueError(f"lambda schedule name '{s['name']}': use letters, digits and dots only")
            if s.get("type") not in SCHEDULE_ARGS:
                raise ValueError(f"lambda schedule '{s['name']}': type must be one of {sorted(SCHEDULE_ARGS)}")
            required, optional = SCHEDULE_ARGS[s["type"]]
            args = set(s) - {"name", "type"}
            if not required <= args or not args <= required | optional:
                raise ValueError(
                    f"lambda schedule '{s['name']}' ({s['type']}): needs {sorted(required)}, "
                    f"may have {sorted(optional)}, got {sorted(args)}"
                )
    for d in cfg.get("dataset_overrides") or {}:
        if d not in SPLITS:
            raise ValueError(f"dataset_overrides: unknown dataset '{d}'")
    for spec in expand_grid(cfg):  # resolving every run catches bad dataset_overrides and per-backbone values now
        t = resolve_run(cfg, spec)["train"]
        if t["batch_size"] < 1 or t["microbatch_size"] < 1 or t["num_steps"] < 1:
            raise ValueError("train.batch_size, train.microbatch_size and train.num_steps must be positive")


def run_name(dataset, backbone, method, seed, schedule=None):
    """e.g. food101_SiT-S-2_repa-linear_s0 (SiT and ReDi have no schedule part)."""
    tag = f"{method}-{schedule}" if schedule else method
    return f"{dataset}_{backbone.replace('/', '-')}_{tag}_s{seed}"


def expand_grid(cfg):
    """All models of the grid: datasets x backbones x seeds x (sit, repa per schedule, reg per schedule, redi)."""
    g = cfg["grid"]
    runs = []
    for dataset in g["datasets"]:
        for backbone in g["backbones"]:
            for seed in g["seeds"]:
                for method in g["methods"]:
                    for schedule in g["lambda_schedules"] if method in ALIGNED else [None]:
                        runs.append(
                            dict(
                                name=run_name(dataset, backbone, method, seed, schedule and schedule["name"]),
                                dataset=dataset,
                                backbone=backbone,
                                method=method,
                                seed=int(seed),
                                lambda_schedule=copy.deepcopy(schedule),
                            )
                        )
    return runs


def find_run(cfg, name):
    for spec in expand_grid(cfg):
        if spec["name"] == name:
            return spec
    raise KeyError(f"'{name}' is not a run of this config; `python train.py <config> --list` prints the names")


def resolve_run(cfg, spec):
    """The complete config of one model: shared sections, dataset overrides applied, only its own method section."""
    run = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in ("grid", "dataset_overrides", *METHODS)}
    run[spec["method"]] = copy.deepcopy(cfg.get(spec["method"]) or {})
    overrides = copy.deepcopy((cfg.get("dataset_overrides") or {}).get(spec["dataset"]) or {})
    _deep_update(run, {k: v for k, v in overrides.items() if k not in METHODS or k == spec["method"]})
    section = run[spec["method"]]
    for key, value in section.items():  # values given per backbone, e.g. encoder_depth: {SiT-S/2: 4, SiT-L/2: 8}
        if isinstance(value, dict):
            if spec["backbone"] not in value:
                raise KeyError(f"{spec['method']}.{key} has no entry for backbone '{spec['backbone']}'")
            section[key] = value[spec["backbone"]]
    train_split, heldout_split = SPLITS[spec["dataset"]]
    run["run"] = dict(spec, train_split=train_split, heldout_split=heldout_split)
    return run


def identity(run):
    """The part of a run's config that defines the experiment. A resumed run must have the same identity."""
    ident = {k: copy.deepcopy(v) for k, v in run.items() if k not in NOT_IDENTITY}
    for key in ("dir", "local_copy"):  # the same files may be read from the NAS or from a node-local copy
        ident["data"].pop(key, None)
    ident["train"].pop("microbatch_size", None)  # memory setting, does not change the batch
    ident["train"].pop("matmul_precision", None)
    return json.loads(json.dumps(ident))


def diff(a, b, path=""):
    """Human-readable differences between two nested dicts."""
    out = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, "<missing>"), b.get(key, "<missing>")
        if isinstance(va, dict) and isinstance(vb, dict):
            out += diff(va, vb, f"{path}{key}.")
        elif va != vb:
            out.append(f"{path}{key}: {va!r} -> {vb!r}")
    return out
