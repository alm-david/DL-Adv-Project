"""Tables and image grids from the finished evaluations, and their logging to W&B. Used by evaluate.py.

Reads   <results>/runs/<run>/step-<n>/<setting>/metrics.json (+ examples.png)
Writes  <results>/summary/metrics.csv             one row per run, checkpoint and setting
        <results>/summary/metrics_mean_std.csv    mean and standard deviation over the seeds of each model
        <results>/summary/tables.md               the same as readable tables
        <results>/summary/examples/<dataset>/<setting>/step-<n>.png     rows: models (first seed), columns: classes
        <results>/summary/examples/<dataset>/<setting>/<model>.png      rows: checkpoints, columns: classes

"Model" = a run without its seed, e.g. "SiT-S/2 repa-linear". The standard deviation is the sample standard
deviation (divided by n - 1) over the seeds and is empty when there is only one seed.
"""
import csv
import hashlib
import json
import math
import time
from pathlib import Path

METRICS = [  # key, title, number of decimals
    ("fid", "FID ↓", 2),
    ("sfid", "sFID ↓", 2),
    ("inception_score", "IS ↑", 2),
    ("precision", "Precision ↑", 3),
    ("recall", "Recall ↑", 3),
]
METHOD_ORDER = {"sit": 0, "repa": 1, "reg": 2, "redi": 3}


def log(*args):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


# ---------------------------------------------------------------------------------------------------------
# Collecting and averaging
# ---------------------------------------------------------------------------------------------------------


def variant(train):
    schedule = (train.get("lambda_schedule") or {}).get("name")
    return f"{train['method']}-{schedule}" if schedule else train["method"]


def collect(results):
    """One dict per finished (run, checkpoint, setting)."""
    rows = []
    for path in sorted(Path(results).glob("runs/*/step-*/*/metrics.json")):
        m = json.loads(path.read_text())
        t = m["train"]
        rows.append(dict(
            dataset=t["dataset"], backbone=t["backbone"], method=t["method"], variant=variant(t), seed=t["seed"],
            model=f"{t['backbone']} {variant(t)}", run=m["run"], step=m["step"], setting=m["setting"]["name"],
            cfg_scale=m["setting"].get("cfg_scale", 1.0), rep_scale=m["setting"].get("rep_scale"), weights=m["weights"],
            split=m["reference"]["split"], num_samples=m["num_samples"], num_reference=m["num_reference"],
            **{key: m[key] for key, _, _ in METRICS}, folder=str(path.parent),
            examples=str(path.parent / m["examples"]["file"]) if m.get("examples") else None,
            example_classes=m["examples"]["classes"] if m.get("examples") else None,
        ))
    rows.sort(key=lambda r: (r["dataset"], r["backbone"], METHOD_ORDER.get(r["method"], 9), r["variant"], r["seed"], r["step"], r["setting"]))
    return rows


def mean_std(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return float("nan"), None
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
    return mean, std


def aggregate(rows):
    """Mean and standard deviation over seeds for every (dataset, model, checkpoint, setting)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["model"], r["step"], r["setting"]), []).append(r)
    out = []
    for members in groups.values():
        first = members[0]
        entry = {k: first[k] for k in ("dataset", "backbone", "method", "variant", "model", "step", "setting", "cfg_scale",
                                        "rep_scale", "weights", "split", "num_samples", "num_reference")}
        entry["num_seeds"] = len(members)
        entry["seeds"] = " ".join(str(m["seed"]) for m in members)
        for key, _, _ in METRICS:
            entry[f"{key}_mean"], entry[f"{key}_std"] = mean_std([m[key] for m in members])
        out.append(entry)
    return out


def write_csv(path, rows, columns):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in columns})


# ---------------------------------------------------------------------------------------------------------
# Markdown tables
# ---------------------------------------------------------------------------------------------------------


def fmt(mean, std, decimals):
    if mean is None or math.isnan(mean):
        return "n/a"
    return f"{mean:.{decimals}f}" + (f" ± {std:.{decimals}f}" if std is not None else "")


def table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * 2 + ["---:"] * (len(header) - 2)) + "|"]
    return "\n".join(out + ["| " + " | ".join(line) + " |" for line in lines])


def markdown(cfg, agg, references):
    s = cfg["sampling"]
    lines = [
        f"# Evaluation `{cfg['name']}` of experiment `{cfg['experiment']}`", "",
        f"Written {time.strftime('%Y-%m-%d %H:%M')}. Metrics as in ADM's evaluator; weights: {cfg['select']['weights']}; "
        f"sampler: {s['sampler']}, {s['num_steps']} steps, seed {s['seed']}; VAE: {cfg['decode']['vae']}.",
        "Where a model has several seeds the values are mean ± standard deviation over the seeds.", "",
    ]
    for dataset in sorted({a["dataset"] for a in agg}):
        rows = [a for a in agg if a["dataset"] == dataset]
        ref = references.get(dataset) or {}
        steps, last = sorted({a["step"] for a in rows}), max(a["step"] for a in rows)
        settings = sorted({a["setting"] for a in rows}, key=[x["name"] for x in cfg["settings"]].index)
        models = list(dict.fromkeys(a["model"] for a in rows))
        lines += [f"## {dataset}", "",
                  f"Reference: the {rows[0]['split']} split, {rows[0]['num_reference']} images. Samples per evaluation: {rows[0]['num_samples']}.", ""]

        lines += [f"### Step {last}", ""]
        body = []
        base = ref.get("baseline")
        if base:
            body.append([f"real images ({base['split']} split)", "–"] + [fmt(base.get(k), None, d) for k, _, d in METRICS] + ["–"])
        for setting in settings:
            for a in rows:
                if a["step"] == last and a["setting"] == setting:
                    body.append([a["model"], setting] + [fmt(a[f"{k}_mean"], a[f"{k}_std"], d) for k, _, d in METRICS] + [str(a["num_seeds"])])
        lines += [table(["model", "setting"] + [title for _, title, _ in METRICS] + ["seeds"], body), ""]
        if base:
            lines += [f"The first row scores {base['num_samples']} real images of the {base['split']} split against the reference: "
                      "roughly what a perfect model would get with this number of samples.", ""]

        for key, title, decimals in METRICS:
            lines += [f"### {title} by training step", ""]
            body = []
            for setting in settings:
                for model in models:
                    cells = {a["step"]: fmt(a[f"{key}_mean"], a[f"{key}_std"], decimals) for a in rows if a["model"] == model and a["setting"] == setting}
                    if cells:
                        body.append([model, setting] + [cells.get(step, "") for step in steps])
            lines += [table(["model", "setting"] + [str(step) for step in steps], body), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# Example image grids
# ---------------------------------------------------------------------------------------------------------


def grid_image(strips, row_labels, column_labels, title):
    """strips: one image per row, each `len(column_labels)` square images side by side."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=16)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    images = [Image.open(path).convert("RGB") for path in strips]
    cell = images[0].height
    left = 16 + max(int(ImageDraw.Draw(images[0]).textlength(label, font=font)) for label in row_labels)
    top = 52
    canvas = Image.new("RGB", (left + cell * len(column_labels), top + cell * len(images)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title, fill="black", font=font)
    for j, label in enumerate(column_labels):
        draw.text((left + j * cell + 6, 30), label[: max(4, cell // 9)], fill="black", font=font)
    for i, (image, label) in enumerate(zip(images, row_labels)):
        canvas.paste(image, (left, top + i * cell))
        draw.text((8, top + i * cell + cell // 2 - 8), label, fill="black", font=font)
    return canvas


def example_grids(rows, out_dir):
    """Grids from the first seed of every model. Returns the list of written files."""
    written = []
    rows = [r for r in rows if r["examples"]]
    first_seed = {}
    for r in rows:
        key = (r["dataset"], r["model"])
        first_seed[key] = min(first_seed.get(key, r["seed"]), r["seed"])
    rows = [r for r in rows if r["seed"] == first_seed[(r["dataset"], r["model"])]]
    for dataset, setting in sorted({(r["dataset"], r["setting"]) for r in rows}):
        part = [r for r in rows if r["dataset"] == dataset and r["setting"] == setting]
        folder = Path(out_dir) / dataset / setting
        folder.mkdir(parents=True, exist_ok=True)
        for step in sorted({r["step"] for r in part}):  # all models at one checkpoint
            members = [r for r in part if r["step"] == step]
            path = folder / f"step-{step:08d}.png"
            grid_image([m["examples"] for m in members], [m["model"] for m in members], members[0]["example_classes"],
                       f"{dataset}, {setting}, step {step} (seed {members[0]['seed']})").save(path)
            written.append(path)
        for model in dict.fromkeys(r["model"] for r in part):  # one model over its checkpoints
            members = sorted((r for r in part if r["model"] == model), key=lambda r: r["step"])
            path = folder / (model.replace("/", "-").replace(" ", "_") + ".png")
            grid_image([m["examples"] for m in members], [f"step {m['step']}" for m in members], members[0]["example_classes"],
                       f"{dataset}, {model}, {setting} (seed {members[0]['seed']})").save(path)
            written.append(path)
    return written


def write_report(cfg, results, references):
    """Rebuild everything under <results>/summary. Returns (rows, aggregated rows, list of grid files)."""
    results = Path(results)
    rows = collect(results)
    if not rows:
        return [], [], []
    agg = aggregate(rows)
    summary = results / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    keys = [key for key, _, _ in METRICS]
    shared = ["dataset", "backbone", "method", "variant"]
    tail = ["step", "setting", "cfg_scale", "rep_scale", "weights", "split", "num_samples", "num_reference"]
    write_csv(summary / "metrics.csv", rows, shared + ["seed", "run"] + tail + keys)
    write_csv(summary / "metrics_mean_std.csv", agg, shared + tail + ["num_seeds", "seeds"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")])
    (summary / "tables.md").write_text(markdown(cfg, agg, references))
    try:
        grids = example_grids(rows, summary / "examples")
    except ImportError:
        log("WARNING: pillow is not installed in this environment, the example grids were not built (pip install pillow)")
        grids = []
    return rows, agg, grids


# ---------------------------------------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------------------------------------


def _init(cfg, results, name, job_type, config, tags):
    import wandb

    wc = cfg["wandb"]
    run_id = "ev" + hashlib.sha1(f"{cfg['experiment']}/{cfg['name']}/{job_type}/{name}".encode()).hexdigest()[:12]
    return wandb.init(
        project=wc["project"], entity=wc["entity"], mode=wc["mode"], group=cfg["experiment"], job_type=job_type, name=name,
        id=run_id, resume="allow", dir=str(results), config=config, tags=tags, allow_val_change=True,
        settings=wandb.Settings(init_timeout=180),
    )


def _image(path, caption):
    import wandb

    try:
        return wandb.Image(str(path), caption=caption)
    except Exception as error:  # wandb.Image needs pillow
        log(f"WARNING: could not attach {path} ({type(error).__name__}: {error})")
        return None


def log_run(cfg, results, run_name):
    """
    Log the finished evaluations of one training run that are not in W&B yet: a run of job type eval-<name> with
    the same name as the training run, metrics <setting>/<metric> and images <setting>/examples over the
    x-axis `train_step`. What was logged is remembered in runs/<run>/wandb_logged.json.
    """
    import wandb

    if cfg["wandb"]["mode"] == "disabled":
        return
    folder = Path(results) / "runs" / run_name
    marker = folder / "wandb_logged.json"
    logged = set(json.loads(marker.read_text())) if marker.exists() else set()
    done = [json.loads(p.read_text()) for p in sorted(folder.glob("step-*/*/metrics.json"))]
    new = [m for m in done if f"{m['step']}/{m['setting']['name']}" not in logged]
    if not new:
        return
    train = done[0]["train"]
    schedule = (train.get("lambda_schedule") or {}).get("name")
    tags = [train["dataset"], train["backbone"], train["method"], f"seed-{train['seed']}", f"eval-{cfg['name']}"] + ([f"lambda-{schedule}"] if schedule else [])
    run = _init(cfg, results, run_name, f"eval-{cfg['name']}", dict(eval=cfg, train=train, variant=variant(train)), tags)
    try:
        run.define_metric("train_step")
        run.define_metric("*", step_metric="train_step")
        if cfg["wandb"]["mode"] == "online":
            for ref in {json.dumps(m["checkpoint"], sort_keys=True) for m in new}:
                ref = json.loads(ref)
                if ref["kind"] == "wandb":  # records which model version the numbers belong to (nothing is downloaded)
                    try:
                        run.use_artifact(f"{ref['entity']}/{ref['project']}/{ref['name']}:{ref['version']}", type="model")
                    except Exception as error:
                        log(f"WARNING: could not link the model artifact ({type(error).__name__}: {error})")
        for step in sorted({m["step"] for m in new}):
            payload = {"train_step": step}
            for m in (m for m in new if m["step"] == step):
                name = m["setting"]["name"]
                payload.update({f"{name}/{key}": m[key] for key, _, _ in METRICS})
                if m.get("examples"):
                    image = _image(folder / f"step-{step:08d}" / name / m["examples"]["file"], ", ".join(m["examples"]["classes"]))
                    if image is not None:
                        payload[f"{name}/examples"] = image
            run.log(payload)
        last = max(m["step"] for m in done)  # the run's summary shows its latest checkpoint, whatever was logged last
        for m in (m for m in done if m["step"] == last):
            run.summary.update({f"{m['setting']['name']}/{key}": m[key] for key, _, _ in METRICS})
        run.summary["train_step"] = last
    finally:
        run.finish()
        wandb.teardown()
    marker.write_text(json.dumps(sorted(logged | {f"{m['step']}/{m['setting']['name']}" for m in new})))


def log_summary(cfg, results, rows, agg, grids):
    """One run of job type eval-<name>-summary with the tables, the example grids and the summary files."""
    import wandb

    if cfg["wandb"]["mode"] == "disabled" or not rows:
        return
    results = Path(results)
    run = _init(cfg, results, f"{cfg['name']}-summary", f"eval-{cfg['name']}-summary", dict(eval=cfg), [f"eval-{cfg['name']}"])
    try:
        keys = [key for key, _, _ in METRICS]
        columns = ["dataset", "model", "seed", "run", "step", "setting"] + keys
        payload = {"metrics": wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in rows])}
        columns = ["dataset", "model", "step", "setting", "num_seeds"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")]
        payload["metrics_mean_std"] = wandb.Table(columns=columns, data=[[a[c] for c in columns] for a in agg])
        for path in grids:
            image = _image(path, path.stem)
            if image is not None:
                payload["examples/" + "/".join(path.relative_to(results / "summary" / "examples").with_suffix("").parts)] = image
        run.log(payload)
        artifact = wandb.Artifact(f"{cfg['experiment']}_eval-{cfg['name']}", type="evaluation")
        artifact.add_dir(str(results / "summary"))
        run.log_artifact(artifact)
    finally:
        run.finish()
        wandb.teardown()
