"""Evaluate the trained models: FID, sFID, Inception Score, precision and recall as in ADM's evaluator, plus
example images, for every checkpoint and guidance setting of eval.yaml.

    python evaluate.py eval.yaml --list                  what was found and what is already evaluated (no GPU needed)
    python evaluate.py eval.yaml [--set key=value ...]   evaluate what is missing, then write the tables
    python evaluate.py eval.yaml --report                only rebuild the tables / grids and log them to W&B
    python evaluate.py eval.yaml --only 'imagenette_*'   restrict to runs whose name matches

One "unit" is one checkpoint of one training run. For every unit, on one GPU:

    1. evaluation/sample.py  (this Python, JAX)       downloads the checkpoint from W&B and generates the latents of
                                                      all guidance settings with sampling.py
    2. evaluation/score.py   (--torch-python, PyTorch) decodes them with the SD-VAE, extracts ADM's Inception features,
                                                      computes the metrics against the dataset's held-out split and
                                                      writes the example images
    3. here                                           logs the numbers and images to W&B, deletes the latents

Units run in parallel, one per GPU, latest checkpoints first. A (unit, setting) with a metrics.json is never
computed again, and a unit interrupted while sampling continues from its saved latents, so submitting the job
again simply carries on. Before the first unit, score.py computes the Inception statistics of the real images
(once per dataset).

Several jobs can work on the same evaluation at once (e.g. on two nodes) if their --only patterns do not overlap:
the reference statistics are computed by whichever job comes first, and every job logs only its own runs to W&B.

Results: <output_dir>/<experiment>/<name>/   (see evaluation/report.py for the summary files)
    runs/<run>/step-<n>/<setting>/metrics.json, examples.png, examples/<i>_<class>.png
    runs/<run>/step-<n>/log.txt
    reference/<dataset>_<split>.npz, .json       Inception statistics of the real images
    labels/<dataset>.npy                         the class label of every generated sample
    summary/metrics.csv, metrics_mean_std.csv, tables.md, examples/...

Exit code: 0 everything evaluated, 75 stopped by a signal (submit again to continue), 1 something failed.
"""
import argparse
import collections
import fnmatch
import getpass
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import grid
from evaluation import report

EXIT_INTERRUPTED = 75
HERE = Path(__file__).resolve().parent
SETTING_KEYS = {"name", "cfg_scale", "rep_scale", "guidance_interval", "methods", "checkpoints"}
# Sections that define the numbers of an evaluation: they may not change under the same `name`.
IDENTITY = ("experiment", "sampling", "metrics", "reference", "decode", "examples")
NOT_IDENTITY = (("decode", "batch_size"), ("metrics", "inception_batch_size"))  # memory settings, same numbers


def log(*args):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


# ---------------------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------------------


def load_config(path, overrides=()):
    """Read the YAML file and apply overrides of the form `section.key=value` (value parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, eq, value = item.partition("=")
        if not eq:
            raise ValueError(f"override '{item}' is not of the form key=value")
        *parents, leaf = key.strip().split(".")
        node = cfg
        for i, part in enumerate(parents):
            if not isinstance(node.get(part), dict):
                raise KeyError(f"override '{key}': there is no config section '{'.'.join(parents[: i + 1])}'")
            node = node[part]
        if leaf not in node and parents != ["examples", "classes"]:
            raise KeyError(f"override '{key}': unknown key (a typo?). Known keys there: {sorted(node)}")
        node[leaf] = yaml.safe_load(value)
    validate(cfg)
    os.environ.setdefault("USER", getpass.getuser())  # for a `$USER` in the configured paths
    for key in ("output_dir", "scratch_dir"):
        if cfg[key]:
            cfg[key] = os.path.expandvars(os.path.expanduser(str(cfg[key])))
    return cfg


def validate(cfg):
    def check(condition, message):
        if not condition:
            raise ValueError(message)

    for key in ("name", "experiment"):
        check(re.fullmatch(r"[A-Za-z0-9._-]+", str(cfg[key])), f"{key}: use letters, digits, '.', '_' and '-' only")
    check(cfg["wandb"]["mode"] in ("online", "offline", "disabled"), "wandb.mode must be online, offline or disabled")
    check(cfg["source"]["kind"] in ("wandb", "local"), "source.kind must be wandb or local")
    check(cfg["source"]["kind"] == "wandb" or cfg["source"]["dir"], "source.kind: local needs source.dir")
    sel = cfg["select"]
    check(isinstance(sel["runs"], list) and sel["runs"], "select.runs must be a non-empty list of patterns")
    check(sel["checkpoints"] in ("all", "final") or (isinstance(sel["checkpoints"], list) and all(isinstance(s, int) for s in sel["checkpoints"])),
          "select.checkpoints must be all, final or a list of steps like [10000, 50000]")
    check(sel["weights"] in ("ema", "raw"), "select.weights must be ema or raw")

    settings = cfg["settings"]
    check(isinstance(settings, list) and settings and all(isinstance(s, dict) and "name" in s for s in settings),
          "settings must be a non-empty list of entries like {name: cfg1.5, cfg_scale: 1.5} (YAML needs the space after each colon)")
    names = [s["name"] for s in settings]
    check(len(set(names)) == len(names), f"settings: the names {names} are not unique")
    for s in settings:
        where = f"settings entry '{s['name']}'"
        check(re.fullmatch(r"[A-Za-z0-9._-]+", str(s["name"])), f"{where}: use letters, digits, '.', '_' and '-' only in the name")
        check(set(s) <= SETTING_KEYS, f"{where}: unknown key(s) {sorted(set(s) - SETTING_KEYS)}, known: {sorted(SETTING_KEYS)}")
        s["cfg_scale"] = float(s.get("cfg_scale", 1.0))
        check(set(s.get("methods") or []) <= set(grid.METHODS), f"{where}: methods must be among {grid.METHODS}")
        at = s.get("checkpoints", "all")
        check(at in ("all", "final") or (isinstance(at, list) and all(isinstance(v, int) for v in at)),
              f"{where}: checkpoints must be all, final or a list of steps like [10000, 50000]")
        if s.get("rep_scale") is not None:
            s["rep_scale"] = float(s["rep_scale"])
            check(s["cfg_scale"] == 1.0, f"{where}: use either cfg_scale or rep_scale (sampling.py does not combine them)")
            check(s.get("methods") == ["redi"], f"{where}: rep_scale is ReDi's Representation Guidance and needs methods: [redi]")
        if "guidance_interval" in s:
            lo, hi = (float(v) for v in s["guidance_interval"])
            check(0.0 <= lo < hi <= 1.0, f"{where}: guidance_interval must be [lo, hi] with 0 <= lo < hi <= 1")

    smp = cfg["sampling"]
    check(smp["num_samples"] == "reference" or (isinstance(smp["num_samples"], int) and smp["num_samples"] > 0),
          "sampling.num_samples must be `reference` or a positive number")
    check(smp["sampler"] in ("sde", "ode") and smp["ode_method"] in ("heun", "euler"), "sampling.sampler: sde | ode, sampling.ode_method: heun | euler")
    check(smp["batch_size"] > 0 and smp["shard_size"] % smp["batch_size"] == 0, "sampling.shard_size must be a multiple of sampling.batch_size")
    check(cfg["metrics"]["is_partial_split"] in ("keep", "drop"), "metrics.is_partial_split must be keep or drop")
    check(cfg["examples"]["num"] >= 0, "examples.num must be 0 or more")


def write_atomic(path, data):
    """Write bytes via a temporary file of this process: another job on the same evaluation never sees half a file."""
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def results_dir(cfg):
    return Path(cfg["output_dir"]) / cfg["experiment"] / cfg["name"]


def scratch_dir(cfg):
    return Path(cfg["scratch_dir"]) / cfg["experiment"] / cfg["name"] if cfg["scratch_dir"] else results_dir(cfg) / "scratch"


def scoring_config(cfg):
    """What evaluation/score.py needs to know."""
    m = cfg["metrics"]
    return dict(vae=cfg["decode"]["vae"], decode_batch_size=cfg["decode"]["batch_size"], inception_batch_size=m["inception_batch_size"],
                is_split_size=m["is_split_size"], is_partial_split=m["is_partial_split"], pr_neighbours=m["pr_neighbours"])


def check_identity(cfg, results):
    """Refuse to mix numbers computed with different parameters under one evaluation name."""
    settings = {s["name"]: {k: v for k, v in s.items() if k != "checkpoints"} for s in cfg["settings"]}  # where a setting is
    #   evaluated (its `checkpoints`) is a selection like select.checkpoints, so it may change
    current = json.loads(json.dumps({k: cfg[k] for k in IDENTITY} | {"weights": cfg["select"]["weights"], "settings": settings}))
    for section, key in NOT_IDENTITY:
        current[section].pop(key)
    path = results / "config.json"
    if path.exists():
        stored = json.loads(path.read_text())
        for setting in stored["settings"].values():
            setting.pop("checkpoints", None)
        old_settings, new_settings = stored.pop("settings"), current.pop("settings")
        changes = grid.diff(stored, current) + grid.diff({k: v for k, v in old_settings.items() if k in new_settings},
                                                         {k: v for k, v in new_settings.items() if k in old_settings}, "settings.")
        if changes:
            raise ValueError(f"the evaluation '{cfg['name']}' in {results} was computed with other parameters:\n    " + "\n    ".join(changes)
                             + "\n  Give the changed evaluation a new `name` (or delete that folder).")
        current["settings"] = old_settings | new_settings
    results.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(current, indent=2).encode())


# ---------------------------------------------------------------------------------------------------------
# Finding the checkpoints
# ---------------------------------------------------------------------------------------------------------

TRAIN_KEYS = ("name", "dataset", "backbone", "method", "seed", "lambda_schedule")


def discover_wandb(cfg):
    """All checkpoints of the experiment: versions of the model artifacts <experiment>_<run> that carry a step-<n> alias."""
    import wandb

    api = wandb.Api(timeout=60)
    entity, project = cfg["wandb"]["entity"] or api.default_entity, cfg["wandb"]["project"]
    found = []
    for collection in api.artifact_collections(f"{entity}/{project}", "model"):
        if not collection.name.startswith(cfg["experiment"] + "_"):
            continue
        for artifact in collection.artifacts():
            meta = artifact.metadata or {}
            steps = [int(m.group(1)) for alias in artifact.aliases if (m := re.fullmatch(r"step-(\d+)", alias))]
            # A version without a step alias is an older upload of a step that was uploaded again later.
            if meta.get("experiment") != cfg["experiment"] or not steps or artifact.state != "COMMITTED":
                continue
            if any(key not in meta for key in TRAIN_KEYS) or meta.get("step") != steps[0]:
                log(f"WARNING: skipping {collection.name}:{artifact.version}, unexpected metadata {sorted(meta)}")
                continue
            found.append(dict(
                run=meta["name"], step=steps[0], final="final" in artifact.aliases, train={k: meta[k] for k in TRAIN_KEYS},
                checkpoint=dict(kind="wandb", entity=entity, project=project, name=collection.name, version=artifact.version, digest=artifact.digest),
            ))
    return found


def discover_local(cfg):
    """Checkpoint folders that training left on disk: <source.dir>/<run>/final and <run>/checkpoints/step-<n>."""
    root, found = Path(cfg["source"]["dir"]), {}
    for path in sorted(root.glob("*/checkpoints/step-*/config.json")) + sorted(root.glob("*/final/config.json")):
        config = json.loads(path.read_text())
        if config["experiment"] == cfg["experiment"]:
            found[config["run"]["name"], config["step"]] = dict(
                run=config["run"]["name"], step=config["step"], final=path.parent.name == "final",
                train={k: config["run"][k] for k in TRAIN_KEYS}, checkpoint=dict(kind="local", path=str(path.parent)))
    return list(found.values())


def discover(cfg, only=()):
    found = discover_wandb(cfg) if cfg["source"]["kind"] == "wandb" else discover_local(cfg)
    patterns, want = cfg["select"]["runs"], cfg["select"]["checkpoints"]
    found = [f for f in found if any(fnmatch.fnmatch(f["run"], p) for p in patterns) and (not only or any(fnmatch.fnmatch(f["run"], p) for p in only))]
    if want == "final":
        found = [f for f in found if f["final"]]
    elif want != "all":
        found = [f for f in found if f["step"] in want]
    order = {name: i for i, name in enumerate(grid.METHODS)}
    found.sort(key=lambda f: (f["train"]["dataset"], f["train"]["backbone"], order.get(f["train"]["method"], 9), f["run"], f["step"]))
    return found


# ---------------------------------------------------------------------------------------------------------
# Labels and reference
# ---------------------------------------------------------------------------------------------------------


def dataset_info(cfg, dataset):
    """Labels of the samples to generate, classes of the example images and the reference files of one dataset."""
    train_split, split = grid.SPLITS[dataset]
    folder = Path(cfg["data"]["dir"]) / dataset
    classes = (folder / "classes.txt").read_text().splitlines()
    ref_labels = np.load(folder / f"{split}_labels.npy")
    # Random order: the files are sorted by class, and the Inception Score is computed on consecutive splits.
    rng, n = np.random.default_rng([int(cfg["sampling"]["seed"]), 1]), cfg["sampling"]["num_samples"]
    labels = rng.permutation(ref_labels) if n == "reference" else rng.permutation(np.arange(n) % len(classes))

    wanted = (cfg["examples"]["classes"] or {}).get(dataset)
    if wanted is None:
        wanted = np.round(np.linspace(0, len(classes) - 1, cfg["examples"]["num"])).astype(int).tolist()
    if len(wanted) != cfg["examples"]["num"]:
        raise ValueError(f"examples.classes.{dataset} has {len(wanted)} entries, examples.num is {cfg['examples']['num']}")
    example_labels = []
    for item in wanted:
        if isinstance(item, str) and item not in classes:
            raise ValueError(f"examples.classes.{dataset}: no class '{item}' in {folder / 'classes.txt'}")
        example_labels.append(classes.index(item) if isinstance(item, str) else int(item))
    if any(not 0 <= label < len(classes) for label in example_labels):
        raise ValueError(f"examples.classes.{dataset}: class indices must be in 0..{len(classes) - 1}")
    return dict(
        dataset=dataset, split=split, train_split=train_split, labels=labels.astype(np.int32),
        example_labels=example_labels, example_names=[re.sub(r"[^A-Za-z0-9._-]+", "_", classes[i]) for i in example_labels],
        images=folder / f"{split}_images.npy", train_images=folder / f"{train_split}_images.npy",
    )


def reference_job(cfg, info, results):
    """The job file of `score.py reference`, or None if an up-to-date reference exists."""
    out = results / "reference" / f"{info['dataset']}_{info['split']}.npz"
    stat = info["images"].stat()
    baseline = None
    if cfg["reference"]["train_baseline"]:
        if info["train_images"].exists():
            baseline = dict(images=str(info["train_images"]), split=info["train_split"], num=len(info["labels"]), seed=int(cfg["sampling"]["seed"]))
        else:
            log(f"WARNING: {info['train_images']} not found, no real-image baseline for {info['dataset']}")
    fingerprint = dict(images=str(info["images"]), size=stat.st_size, mtime=int(stat.st_mtime), baseline=baseline,
                       metrics={k: v for k, v in cfg["metrics"].items() if k != "inception_batch_size"})
    if out.exists() and out.with_suffix(".json").exists():
        if json.loads(out.with_suffix(".json").read_text()).get("fingerprint") == json.loads(json.dumps(fingerprint)):
            return None
    return dict(dataset=info["dataset"], split=info["split"], images=str(info["images"]), out=str(out), baseline=baseline,
                fingerprint=fingerprint, scoring=scoring_config(cfg), require_gpu=cfg["hardware"]["require_gpu"])


# ---------------------------------------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------------------------------------


class Unit:
    def __init__(self, cfg, found, results, scratch):
        self.run, self.step, self.train, self.checkpoint = found["run"], found["step"], found["train"], found["checkpoint"]
        self.name = f"{self.run} step {self.step}"
        self.results = results / "runs" / self.run / f"step-{self.step:08d}"
        self.folder = scratch / self.run / f"step-{self.step:08d}"
        method = self.train["method"]

        def applies(setting):  # a setting can be limited to some methods and to some checkpoints
            at = setting.get("checkpoints", "all")
            return (not setting.get("methods") or method in setting["methods"]) and (
                at == "all" or (at == "final" and found["final"]) or (isinstance(at, list) and self.step in at))

        self.settings = [s for s in cfg["settings"] if applies(s)]
        self.todo = [s for s in self.settings if not (self.results / s["name"] / "metrics.json").exists()]
        self.stage, self.proc, self.gpu, self.log_file, self.started, self.restarts = None, None, None, None, None, 0

    def write_job(self, cfg, info, reference):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.results.mkdir(parents=True, exist_ok=True)
        job = dict(
            run=self.run, step=self.step, train=self.train, checkpoint=self.checkpoint, weights=cfg["select"]["weights"],
            dataset=info["dataset"], split=info["split"], settings=self.todo, sampling=cfg["sampling"], scoring=scoring_config(cfg),
            labels=str(info["labels_file"]), num_samples=len(info["labels"]), reference=str(reference), results=str(self.results),
            examples=dict(labels=info["example_labels"], names=info["example_names"], seed=int(cfg["examples"]["seed"])),
            require_gpu=cfg["hardware"]["require_gpu"],
        )
        previous = self.folder / "unit.json"
        if previous.exists():  # latents left by an interrupted job are only reused if they were made for the same job
            old = json.loads(previous.read_text())
            if any(old.get(k) != json.loads(json.dumps(job[k])) for k in ("checkpoint", "sampling", "weights", "num_samples", "examples")):
                shutil.rmtree(self.folder)
                self.folder.mkdir(parents=True)
        (self.folder / "unit.json").write_text(json.dumps(job, indent=2))

    def sampled(self):
        """True if stage 1 finished for everything that is still to do."""
        try:
            done = json.loads((self.folder / "sampled.json").read_text())["settings"]
        except (OSError, ValueError, KeyError):
            return False
        return all(s["name"] in done for s in self.todo)

    def progress(self):
        if self.stage == "score":
            return "decoding and scoring"
        try:
            p = json.loads((self.folder / "progress.json").read_text())
            if p["time"] < self.started:
                raise ValueError
            rate = f"  {p['images_per_second']:.1f} images/s" if p["images_per_second"] else ""
            return f"sampling [{p['setting']}] {p['done']}/{p['total']}{rate}"
        except (OSError, ValueError, KeyError):
            return "sampling (loading, compiling)"


def visible_gpus():
    """GPU ids of this job: CUDA_VISIBLE_DEVICES as set by SLURM, else everything nvidia-smi lists."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=60, check=True).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def print_overview(cfg, found, units):
    settings = ", ".join(s["name"] for s in cfg["settings"])
    total, todo = sum(len(u.settings) for u in units), sum(len(u.todo) for u in units)
    log(f"evaluation '{cfg['name']}' of experiment '{cfg['experiment']}': {len({f['run'] for f in found})} run(s), {len(units)} checkpoint(s), "
        f"settings: {settings} -> {total} evaluation(s), {total - todo} done, {todo} to do")
    by_run = collections.defaultdict(list)
    for unit in units:
        by_run[unit.run].append(unit)
    for run, members in by_run.items():
        cells = [f"{u.step}{'' if not u.todo else '*' if len(u.todo) == len(u.settings) else '+'}" for u in members]
        log(f"  {run:45s} " + "  ".join(cells))
    if todo:
        log("  (* = to do, + = partly done)")


# ---------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    parser.add_argument("--only", nargs="*", default=[], metavar="PATTERN", help="evaluate only runs whose name matches, e.g. 'food101_*'")
    parser.add_argument("--list", action="store_true", help="show the checkpoints found and what is done, then exit")
    parser.add_argument("--report", action="store_true", help="only rebuild the summary from the finished evaluations and log it")
    parser.add_argument("--torch-python", default=os.environ.get("PYTHON_TORCH") or sys.executable,
                        help="Python of the environment with torch, diffusers and torch-fidelity (default: $PYTHON_TORCH, else this Python)")
    parser.add_argument("--keep-scratch", action="store_true", help="do not delete the latents of finished units")
    parser.add_argument("--status-every", type=float, default=600, help="seconds between progress tables in this log")
    parser.add_argument("--cpu", type=int, default=0, metavar="N", help="testing without GPUs: run N units at a time on the CPU")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config, args.set)
    except (ValueError, KeyError) as error:
        log(f"ERROR in {args.config}: {error.args[0] if error.args else error}")
        return 1
    if args.cpu:
        cfg["hardware"]["require_gpu"] = False
    results, scratch = results_dir(cfg), scratch_dir(cfg)

    def finish_report(to_wandb=True, runs=None):
        """Rebuild the summary from all results on disk. runs: log only these runs' results to W&B (None: all)."""
        references = {}
        for path in sorted((results / "reference").glob("*.json")):
            info = json.loads(path.read_text())
            references[info["dataset"]] = info
        rows, agg, grids = report.write_report(cfg, results, references)
        if not rows:
            log("no finished evaluation yet, nothing to report")
            return
        log(f"summary of {len(rows)} evaluation(s) written to {results / 'summary'} (tables.md, metrics.csv, metrics_mean_std.csv, {len(grids)} image grid(s))")
        if not to_wandb:  # stopped by a signal: there may be little time left; the next start or --report logs the summary
            return
        try:
            for run in sorted({r["run"] for r in rows}):
                if runs is None or run in runs:  # another job may be logging the other runs right now
                    report.log_run(cfg, results, run)
            report.log_summary(cfg, results, rows, agg, grids)
        except Exception as error:
            log(f"WARNING: logging to W&B failed ({type(error).__name__}: {error}); `python evaluate.py {args.config} --report` tries again")

    def same_parameters():
        try:
            check_identity(cfg, results)
        except ValueError as error:
            log(f"ERROR: {error}")
            return False
        return True

    if args.report:
        if not same_parameters():
            return 1
        finish_report()
        return 0

    found = discover(cfg, args.only)
    if not found:
        log(f"ERROR: no checkpoint of experiment '{cfg['experiment']}' matches `select` (source: {cfg['source']['kind']})")
        return 1
    units = [Unit(cfg, f, results, scratch) for f in found]
    mine = {u.run for u in units}
    print_overview(cfg, found, units)
    if args.list:
        return 0
    if not same_parameters():
        return 1
    # Latest checkpoints first, so the most important numbers exist first; within a step the biggest datasets first.
    pending = sorted((u for u in units if u.todo), key=lambda u: (-u.step, u.train["dataset"] != "food101", u.run))
    if not pending:
        finish_report(runs=mine)
        return 0

    gpus = [f"cpu{i}" for i in range(args.cpu)] if args.cpu else visible_gpus()
    if not gpus:
        log("ERROR: no GPU visible (CUDA_VISIBLE_DEVICES is empty and nvidia-smi found none)")
        return 1
    log(f"{len(gpus)} GPU(s): {','.join(gpus)}; results: {results}; scratch: {scratch}")

    infos = {}
    for dataset in sorted({u.train["dataset"] for u in pending}):
        info = infos[dataset] = dataset_info(cfg, dataset)
        if not info["images"].exists():
            log(f"ERROR: reference images {info['images']} not found (data.dir)")
            return 1
        (results / "labels").mkdir(parents=True, exist_ok=True)
        info["labels_file"] = results / "labels" / f"{dataset}.npy"
        if not (info["labels_file"].exists() and np.array_equal(np.load(info["labels_file"]), info["labels"])):
            buffer = io.BytesIO()
            np.save(buffer, info["labels"])
            write_atomic(info["labels_file"], buffer.getvalue())

    if cfg["wandb"]["mode"] == "online" or cfg["source"]["kind"] == "wandb":
        import wandb

        if not wandb.login(prompt=False, verify=False):
            log("ERROR: no W&B login found. Run `wandb login` once on the login node or set WANDB_API_KEY.")
            return 1
        wandb.teardown()

    stop = {"signal": None}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, lambda signum, frame: stop.update(signal=signum))
    threads = str(max(1, len(os.sched_getaffinity(0)) // len(gpus)))

    def launch(command, gpu, log_path):
        env = dict(os.environ)
        env.pop("WANDB_SERVICE", None)  # a child must not attach to a W&B service of this process
        if args.cpu:
            env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
        else:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        env.setdefault("OMP_NUM_THREADS", threads)
        env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(cfg["hardware"]["mem_fraction"]))
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
        log_file = open(log_path, "a")
        log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} on GPU {gpu}: {' '.join(command)} =====\n")
        log_file.flush()
        return subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=str(HERE)), log_file

    def run_blocking(jobs):
        """Run (name, command, log path) jobs, at most one per GPU at a time. Returns False if one fails or a signal arrives."""
        queue, running, ok = collections.deque(jobs), [], True
        free = list(gpus)
        while queue or running:
            while queue and free and not stop["signal"]:
                name, command, log_path = queue.popleft()
                gpu = free.pop(0)
                proc, log_file = launch(command, gpu, log_path)
                running.append((name, proc, log_file, gpu, log_path))
            if stop["signal"]:
                for _, proc, _, _, _ in running:
                    proc.terminate()
                queue.clear()
                ok = False
            time.sleep(1.0)
            for item in list(running):
                name, proc, log_file, gpu, log_path = item
                if proc.poll() is None:
                    continue
                running.remove(item)
                log_file.close()
                free.append(gpu)
                if proc.returncode != 0:
                    ok = False
                    if not stop["signal"]:
                        log(f"FAILED   {name} (exit code {proc.returncode}); see {log_path}")
                else:
                    log(f"finished {name}")
        return ok

    # ---- the networks of stage 2, then the statistics of the real images ----
    (results / "logs").mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    job_file = scratch / "prepare.json"
    job_file.write_text(json.dumps(dict(scoring=scoring_config(cfg), require_gpu=cfg["hardware"]["require_gpu"])))
    log(f"checking the PyTorch environment ({args.torch_python}) and loading the VAE and Inception networks")
    if not run_blocking([("PyTorch check", [args.torch_python, "-u", "-m", "evaluation.score", "prepare", str(job_file)], results / "logs" / "prepare.txt")]):
        if not stop["signal"]:
            log("ERROR: stage 2 cannot run. It needs torch (with CUDA), diffusers, torch-fidelity, scipy and pillow in the "
                "environment given by --torch-python / PYTHON_TORCH.")
        return EXIT_INTERRUPTED if stop["signal"] else 1
    # Two jobs can work on one evaluation (disjoint --only patterns). The statistics of a dataset are computed by
    # the job that creates its lock folder first; the other one waits for the result.
    told = False
    while True:
        jobs, locks, busy = [], [], []
        for dataset, info in infos.items():
            job = reference_job(cfg, info, results)
            if not job:
                continue
            lock = Path(job["out"]).with_suffix(".lock")
            lock.parent.mkdir(parents=True, exist_ok=True)
            try:
                lock.mkdir()
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > 3600:  # left behind by a job that was killed
                        lock.rmdir()
                except OSError:
                    pass
                busy.append(dataset)
                continue
            locks.append(lock)
            job_file = scratch / f"reference_{dataset}.json"
            job_file.write_text(json.dumps(job))
            jobs.append((f"reference statistics of {dataset}/{info['split']}", [args.torch_python, "-u", "-m", "evaluation.score", "reference", str(job_file)],
                         results / "logs" / f"reference_{dataset}.txt"))
        try:
            if jobs and not run_blocking(jobs):
                return EXIT_INTERRUPTED if stop["signal"] else 1
        finally:
            for lock in locks:
                try:
                    lock.rmdir()
                except OSError:
                    pass
        if not busy:
            break
        if stop["signal"]:
            return EXIT_INTERRUPTED
        if not told:
            log(f"waiting for another job to finish the reference statistics of {', '.join(busy)}")
            told = True
        time.sleep(1.0 if args.cpu else 15.0)

    # ---- the units ----
    def start(unit, stage):
        command = [sys.executable, "-u", "-m", "evaluation.sample", str(unit.folder)] if stage == "sample" else \
                  [args.torch_python, "-u", "-m", "evaluation.score", "unit", str(unit.folder)]
        unit.stage, unit.started = stage, time.time()
        unit.proc, unit.log_file = launch(command, unit.gpu, unit.results / "log.txt")

    counts = {"finished": 0, "interrupted": 0, "failed": []}
    free, waiting, active = list(gpus), collections.deque(pending), []
    signalled, last_status, t_start = False, time.time(), time.time()
    while waiting or active:
        if stop["signal"]:
            if not signalled:
                log(f"received signal {stop['signal']}: stopping {len(active)} running unit(s); finished latents are kept")
                for unit in active:
                    unit.proc.terminate()
                signalled = True
            counts["interrupted"] += len(waiting)
            waiting.clear()
        else:
            while free and waiting:
                unit = waiting.popleft()
                unit.gpu = free.pop(0)
                info = infos[unit.train["dataset"]]
                unit.write_job(cfg, info, results / "reference" / f"{info['dataset']}_{info['split']}.npz")
                start(unit, "score" if unit.sampled() else "sample")
                active.append(unit)
                log(f"started  {unit.name} on GPU {unit.gpu} ({', '.join(s['name'] for s in unit.todo)}); log: {unit.results / 'log.txt'}")
        time.sleep(1.0 if args.cpu else 5.0)
        for unit in list(active):
            code = unit.proc.poll()
            if code is None:
                continue
            unit.log_file.close()
            if code == 0 and unit.stage == "sample":
                start(unit, "score")
                continue
            active.remove(unit)
            free.append(unit.gpu)
            if code == 0:
                counts["finished"] += 1
                values = [json.loads((unit.results / s["name"] / "metrics.json").read_text()) for s in unit.todo]
                log(f"finished {unit.name}: " + ";  ".join(f"{m['setting']['name']}: FID {m['fid']:.2f}, sFID {m['sfid']:.2f}, IS {m['inception_score']:.2f}, "
                                                           f"P {m['precision']:.3f}, R {m['recall']:.3f}" for m in values))
                try:
                    report.log_run(cfg, results, unit.run)
                except Exception as error:  # the numbers are on disk; --report logs them later
                    log(f"WARNING: logging {unit.name} to W&B failed ({type(error).__name__}: {error})")
                if not args.keep_scratch:
                    shutil.rmtree(unit.folder, ignore_errors=True)
                    try:
                        unit.folder.parent.rmdir()  # the run's scratch folder, if this was its last checkpoint
                    except OSError:
                        pass
            elif stop["signal"]:
                counts["interrupted"] += 1
            elif unit.restarts < int(cfg["hardware"]["max_restarts"]):
                unit.restarts += 1
                log(f"CRASHED  {unit.name} in stage '{unit.stage}' (exit code {code}), starting that stage again; see {unit.results / 'log.txt'}")
                free.remove(unit.gpu)
                start(unit, unit.stage)
                active.append(unit)
            else:
                counts["failed"].append(unit.name)
                log(f"FAILED   {unit.name} in stage '{unit.stage}' (exit code {code}); see {unit.results / 'log.txt'}")
        if active and time.time() - last_status >= args.status_every:
            last_status = time.time()
            log(f"progress after {(time.time() - t_start) / 3600:.1f} h: {counts['finished']} unit(s) finished, {len(active)} running, {len(waiting)} waiting\n"
                + "\n".join(f"    GPU {u.gpu}  {u.name:55s} {u.progress()}" for u in active))

    log(f"summary: {counts['finished']} unit(s) finished, {counts['interrupted']} to be continued, {len(counts['failed'])} failed")
    for name in counts["failed"]:
        log(f"  failed: {name}")
    finish_report(to_wandb=not stop["signal"], runs=mine)
    if counts["failed"]:
        return 1
    return EXIT_INTERRUPTED if counts["interrupted"] else 0


if __name__ == "__main__":
    sys.exit(main())
