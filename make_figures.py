"""
Figures and tables for the report, made from the results of evaluate.py. Nothing else is read: no W&B, no checkpoints.

    python make_figures.py eval/sit-s-repro/adm              # everything, written to eval/sit-s-repro/adm/figures/
    python make_figures.py eval/food-long/adm --out report/figures --formats pdf
    python make_figures.py eval/sit-s-repro/adm --no-titles --legend inside --yscale linear

Needs matplotlib and pillow (pip install matplotlib pillow); no GPU, runs in seconds, also on a laptop with a copy of
the results folder. It can be run while the evaluation job is still working: it uses what is finished and lists
what it found at the end.

Reads   <results>/runs/<run>/step-<n>/<setting>/metrics.json  and  .../examples/<i>_<class>.png
        <results>/reference/<dataset>_<split>.json            (score of real training images, if it was computed)

Writes, per dataset (and per backbone if there are several):
    fid_curve_<dataset>.pdf / .png          FID against training steps, one line per model, with how many times
                                            fewer steps each model needs to reach the baseline's final FID
    metrics_<dataset>.pdf / .png            the same for all five metrics, as small panels
    table1_<dataset>.md / .tex              FID at every checkpoint (rows: models, columns: training steps)
    table2_<dataset>.md / .tex              all five metrics of the final models, one block per guidance setting
    examples_<dataset>_<setting>.png        final models: rows = models, columns = the example classes
    training_<dataset>_<class>.png          one class over training: rows = models, columns = checkpoints

Conventions
  * The curves and Table 1 use one guidance setting (--setting, default: the one evaluated at the most checkpoints,
    normally `nocfg`). Table 2 and the example grids show every setting that exists at the final checkpoint.
  * "Final" = the latest training step found for the dataset.
  * Several seeds: tables show mean ± standard deviation (sample standard deviation, n - 1), the curves the mean with
    a ± 1 std band; example images come from the first seed. All example images of one class start from the same
    noise, so the models can be compared image by image.
  * "N× faster": training steps of the baseline's final checkpoint divided by the steps at which a model reaches the
    baseline's final value. The crossing is interpolated on a straight line between two checkpoints in log-log
    coordinates, so with few checkpoints it is approximate ("≈"). "≥" means the model is already better at its first
    checkpoint, so only a lower bound is known. No entry: the model never reaches the baseline's final value.
  * Colour = method, marker shape = method, dashed line with hollow markers = a lambda schedule other than `const`.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

METRICS = [  # key, title, decimals, higher is better
    ("fid", "FID", 2, False),
    ("sfid", "sFID", 2, False),
    ("inception_score", "IS", 2, True),
    ("precision", "Precision", 3, True),
    ("recall", "Recall", 3, True),
]
METHODS = {  # method -> (name in labels, colour, marker). Colours: four hues that stay apart for colour-blind readers.
    "sit": (None, "#257de0", "o"),
    "repa": ("REPA", "#f47230", "s"),
    "reg": ("REG", "#00b894", "^"),
    "redi": ("ReDi", "#ec4647", "D"),
}
OTHER = ("#7a7a7a", "v")  # a method this script does not know
DATASETS = {"food101": "Food-101", "imagenette": "Imagenette"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NICE = [0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000]


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


# ---------------------------------------------------------------------------------------------------------
# Reading the results
# ---------------------------------------------------------------------------------------------------------


def short_steps(step):
    """50000 -> '50K', 2400000 -> '2.4M'."""
    for size, unit in ((1_000_000, "M"), (1_000, "K")):
        if step >= size:
            return f"{step / size:.3g}{unit}"
    return str(step)


def mean_std(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return None
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
    return mean, std, len(values)


def model_label(backbone, method, schedule):
    name = METHODS.get(method, (method.upper(),))[0]
    if name is None:
        return backbone
    return f"+ {name}" + (f", {schedule} λ" if schedule and schedule != "const" else "")


def load(results):
    """
    Returns {(dataset, backbone): group}. A group has `models` (ordered: baseline first) and each model has
    data[(setting, step)][metric] = (mean, std, number of seeds) and examples[(setting, step)] = (folder, classes).
    """
    files = sorted(Path(results).glob("runs/*/step-*/*/metrics.json"))
    groups = {}
    for path in files:
        m = json.loads(path.read_text())
        t = m["train"]
        schedule = (t.get("lambda_schedule") or {}).get("name")
        group = groups.setdefault((t["dataset"], t["backbone"]), dict(
            dataset=t["dataset"], backbone=t["backbone"], models={}, split=m["reference"]["split"],
            num_samples=m["num_samples"], num_reference=m["num_reference"], settings={}, baseline=None))
        key = (list(METHODS).index(t["method"]) if t["method"] in METHODS else len(METHODS), t["method"],
               0 if schedule in (None, "const") else 1, schedule or "")
        model = group["models"].setdefault(key, dict(
            method=t["method"], schedule=schedule, label=model_label(t["backbone"], t["method"], schedule), raw={}, examples={}))
        setting = m["setting"]["name"]
        group["settings"][setting] = m["setting"]
        model["raw"].setdefault((setting, m["step"]), {})[t["seed"]] = m
        if m.get("examples"):
            seed, _, _ = model["examples"].get((setting, m["step"]), (math.inf, None, None))
            if t["seed"] < seed:  # example images come from the first seed
                model["examples"][(setting, m["step"])] = (t["seed"], path.parent, m["examples"]["classes"])
    for (dataset, _), group in groups.items():
        group["models"] = [group["models"][key] for key in sorted(group["models"])]
        for model in group["models"]:
            colour, marker = (METHODS[model["method"]][1:] if model["method"] in METHODS else OTHER)
            model.update(colour=colour, marker=marker, dashed=model["schedule"] not in (None, "const"))
            model["data"] = {key: {metric: mean_std([m.get(metric) for m in seeds.values()]) for metric, *_ in METRICS}
                             for key, seeds in model["raw"].items()}
            model["seeds"] = sorted({seed for seeds in model["raw"].values() for seed in seeds})
        group["steps"] = sorted({step for model in group["models"] for _, step in model["data"]})
        group["final"] = group["steps"][-1]
        for path in Path(results).glob(f"reference/{dataset}_*.json"):
            group["baseline"] = json.loads(path.read_text()).get("baseline")
    return groups, len(files)


def value(model, setting, step, metric):
    """(mean, std, n) or None."""
    return model["data"].get((setting, step), {}).get(metric)


def curve(model, setting, metric):
    """[(step, mean, std)] over the checkpoints that have this metric."""
    points = [(step, value(model, s, step, metric)) for s, step in sorted(model["data"]) if s == setting]
    return [(step, v[0], v[1]) for step, v in points if v]


def default_setting(group):
    """The setting evaluated at the most checkpoints; `nocfg` or the unguided one wins a tie."""
    def rank(name):
        count = sum(1 for model in group["models"] for s, _ in model["data"] if s == name)
        s = group["settings"][name]
        unguided = s.get("cfg_scale", 1.0) == 1.0 and not s.get("rep_scale")
        return (count, unguided, name == "nocfg")
    return max(group["settings"], key=rank)


def setting_text(setting):
    parts = []
    if setting.get("cfg_scale", 1.0) != 1.0:
        parts.append(f"CFG {setting['cfg_scale']:g}")
    if setting.get("rep_scale"):
        parts.append(f"RG {setting['rep_scale']:g}")
    return "with " + " and ".join(parts) if parts else "without guidance"


# ---------------------------------------------------------------------------------------------------------
# "N times faster"
# ---------------------------------------------------------------------------------------------------------


def speedups(group, setting, metric, higher_is_better):
    """
    {index of model: (kind, factor, steps at the crossing)} relative to the first model of the group (the baseline),
    kind "approx" or "at_least". Also returns the baseline's (final step, final value), or None without a baseline.
    """
    models = group["models"]
    if not models or models[0]["method"] != "sit":
        return {}, None
    base = curve(models[0], setting, metric)
    if not base:
        return {}, None
    target_step, target, _ = base[-1]
    reached = (lambda v: v >= target) if higher_is_better else (lambda v: v <= target)
    out = {}
    for i, model in enumerate(models[1:], start=1):
        points = curve(model, setting, metric)
        if not points:
            continue
        if reached(points[0][1]):
            if points[0][0] < target_step:
                out[i] = ("at_least", target_step / points[0][0], points[0][0])
            continue
        for (s0, v0, _), (s1, v1, _) in zip(points, points[1:]):
            if reached(v1):
                if min(v0, v1, target) > 0:  # straight line in log-log coordinates
                    f = (math.log(target) - math.log(v0)) / (math.log(v1) - math.log(v0))
                    step = math.exp(math.log(s0) + f * (math.log(s1) - math.log(s0)))
                else:
                    step = s0 + (target - v0) / (v1 - v0) * (s1 - s0)
                out[i] = ("approx", target_step / step, step)
                break
    return out, (target_step, target)


def speedup_text(entry):
    if entry is None:
        return ""
    kind, factor, _ = entry
    digits = f"{factor:.1f}" if factor < 10 else f"{factor:.0f}"
    return ("≥ " if kind == "at_least" else "≈ ") + digits + "×"


# ---------------------------------------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------------------------------------


def pyplot():
    try:
        import matplotlib
    except ImportError:
        sys.exit("matplotlib is not installed in this environment:  pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",  # ships with matplotlib: the same look on every machine
        "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlesize": 10, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return plt


def style_axes(ax, steps, xscale, yscale, low, high):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.xaxis.set_major_locator(FixedLocator(steps))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: short_steps(int(round(x)))))
    if len(steps) > 7:
        ax.tick_params(axis="x", labelrotation=45)
    if xscale == "log":
        ax.set_xlim(steps[0] / (steps[-1] / steps[0]) ** 0.06, steps[-1] * (steps[-1] / steps[0]) ** 0.06)
    if yscale == "log" and low > 0:
        ticks = [t for t in NICE if low / 1.25 <= t <= high * 1.25]
        while len(ticks) > 8:
            ticks = ticks[::2]
        if len(ticks) >= 2:
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.set_ylim(low / 1.18, high * 1.18)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, color=AXIS)


def draw_curves(ax, group, setting, metric, legend_labels=None):
    """One line per model. Returns (handles, labels, lowest value, highest value)."""
    handles, labels, values = [], [], []
    for i, model in enumerate(group["models"]):
        points = curve(model, setting, metric)
        if not points:
            continue
        steps, means, stds = zip(*points)
        if any(s is not None for s in stds):
            lower = [m - (s or 0) for m, s in zip(means, stds)]
            upper = [m + (s or 0) for m, s in zip(means, stds)]
            ax.fill_between(steps, lower, upper, color=model["colour"], alpha=0.18, linewidth=0)
            values += [v for v in lower if v > 0] + upper
        line, = ax.plot(
            steps, means, color=model["colour"], linewidth=2, linestyle=(0, (4, 2)) if model["dashed"] else "-",
            marker=model["marker"], markersize=8.5 if model["marker"] in "^vD" else 7.5, markeredgewidth=1.5, zorder=3,
            markerfacecolor="white" if model["dashed"] else model["colour"],
            markeredgecolor=model["colour"] if model["dashed"] else "white",
            solid_capstyle="round", dash_capstyle="round", clip_on=False)
        values += list(means)
        handles.append(line)
        labels.append((legend_labels or {}).get(i, model["label"]))
    return handles, labels, (min(values) if values else None), (max(values) if values else None)


def save(fig, out, name, formats, dpi):
    paths = []
    for ext in formats:
        path = out / f"{name}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
        paths.append(path)
    return paths


def figure_fid_curve(plt, group, setting, args, out, name):
    """The main figure: FID against training steps, with the baseline's final FID as the reference level."""
    metric, title, decimals, higher = METRICS[0]
    found, target = speedups(group, setting, metric, higher)
    legend_labels = {i: f"{group['models'][i]['label']}   ({speedup_text(entry)} faster)" for i, entry in found.items()}
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    handles, labels, low, high = draw_curves(ax, group, setting, metric, legend_labels)
    if not handles:
        plt.close(fig)
        return []
    steps = sorted({s for model in group["models"] for s, _, _ in curve(model, setting, metric)})
    positive = low is not None and low > 0
    style_axes(ax, steps, args.xscale if len(steps) > 1 else "linear", args.yscale if positive else "linear", low, high)
    if target and len(group["models"]) > 1:
        target_step, target_value = target
        ax.axhline(target_value, color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)), zorder=2)
        for i, (_, _, step) in found.items():  # where each model reaches that level
            ax.plot([step], [target_value], marker="x", markersize=5, markeredgewidth=1.3, color=INK, linestyle="none", zorder=5)
        from matplotlib.lines import Line2D

        handles.append(Line2D([], [], color=MUTED, linewidth=0.9, linestyle=(0, (3, 3)), marker="x" if found else None,
                              markersize=5, markeredgewidth=1.3, markeredgecolor=INK))
        labels.append(f"{title} of {group['backbone']} at {short_steps(target_step)} ({target_value:.{decimals}f})" + ("; × = reached" if found else ""))
    ax.set_xlabel("Training steps")
    ax.set_ylabel(f"{title} ({group['num_samples']:,} samples)")
    if args.legend == "below":
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8, handlelength=3.2,
                  labelcolor=INK, columnspacing=1.6)
    else:
        ax.legend(handles, labels, loc="best", frameon=True, framealpha=0.92, edgecolor=GRID, fontsize=8, handlelength=3.2,
                  labelcolor=INK, borderpad=0.7)
    if not args.no_titles:
        ax.set_title(f"{DATASETS.get(group['dataset'], group['dataset'])}, {group['backbone']}: {title} {setting_text(group['settings'][setting])}",
                     loc="left", pad=10)
    paths = save(fig, out, name, args.formats, args.dpi)
    plt.close(fig)
    return paths


def figure_all_metrics(plt, group, setting, args, out, name):
    """Small panels, one per metric, same lines and scales along x."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    axes = list(axes.flat)
    legend = None
    for ax, (metric, title, _, higher) in zip(axes, METRICS):
        handles, labels, low, high = draw_curves(ax, group, setting, metric)
        if not handles:
            ax.set_visible(False)
            continue
        legend = legend or (handles, labels)
        steps = sorted({s for model in group["models"] for s, _, _ in curve(model, setting, metric)})
        log_y = metric in ("fid", "sfid") and args.yscale == "log" and low > 0
        style_axes(ax, steps, args.xscale if len(steps) > 1 else "linear", "log" if log_y else "linear", low, high)
        ax.set_title(f"{title} ({'higher' if higher else 'lower'} is better)", loc="left", fontsize=9, pad=6)
        ax.set_xlabel("Training steps")
    axes[-1].axis("off")
    if legend is None:
        plt.close(fig)
        return []
    axes[-1].legend(*legend, loc="center left", frameon=False, fontsize=9, handlelength=3.2, labelcolor=INK)
    if not args.no_titles:
        fig.suptitle(f"{DATASETS.get(group['dataset'], group['dataset'])}, {group['backbone']}: metrics {setting_text(group['settings'][setting])}"
                     f" ({group['num_samples']:,} samples)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96 if not args.no_titles else 1), w_pad=2.0, h_pad=2.0)
    paths = save(fig, out, name, args.formats, args.dpi)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------


def cell(entry, decimals):
    if entry is None:
        return "–"
    mean, std, _ = entry
    return f"{mean:.{decimals}f}" + (f" ± {std:.{decimals}f}" if std is not None else "")


def best_rows(entries, higher):
    """Indices of the rows with the best mean (ties included)."""
    means = [e[0] if e else None for e in entries]
    known = [m for m in means if m is not None]
    if len(known) < 2:
        return set()
    best = max(known) if higher else min(known)
    rows = {i for i, m in enumerate(means) if m is not None and math.isclose(m, best, rel_tol=1e-12, abs_tol=1e-12)}
    return rows if len(rows) < len(known) else set()


def to_tex(text):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("±", r"$\pm$"), ("×", r"$\times$"),
                 ("≈", r"$\approx$"), ("≥", r"$\geq$"), ("λ", r"$\lambda$"), ("↓", r"$\downarrow$"), ("↑", r"$\uparrow$"), ("–", "--")):
        text = text.replace(a, b)
    return text


def write_table(out, name, caption, header, blocks, notes):
    """
    blocks: [(block title or None, rows)], a row = (cells, set of bold column indices). Writes <name>.md and <name>.tex.
    The first column is left-aligned, the others right-aligned.
    """
    md = [f"**{caption}**", ""]
    md += ["| " + " | ".join(header) + " |", "|:---|" + "---:|" * (len(header) - 1)]
    tex = [r"% needs \usepackage{booktabs}", r"\begin{table}[t]", r"\centering", r"\caption{" + to_tex(caption) + "}",
           r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}", r"\toprule", " & ".join(to_tex(h) for h in header) + r" \\", r"\midrule"]
    for b, (title, rows) in enumerate(blocks):
        if title:
            md.append("| *" + title + "* |" + " |" * (len(header) - 1))
            tex += ([r"\midrule"] if b else []) + [r"\multicolumn{" + str(len(header)) + r"}{l}{\emph{" + to_tex(title) + r"}} \\"]
        for cells, bold in rows:
            md.append("| " + " | ".join(f"**{c}**" if j in bold else c for j, c in enumerate(cells)) + " |")
            tex.append(" & ".join(r"\textbf{" + to_tex(c) + "}" if j in bold else to_tex(c) for j, c in enumerate(cells)) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    md += [""] + notes
    tex += ["% " + note for note in notes]
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")
    return [out / f"{name}.md", out / f"{name}.tex"]


def seeds_note(group):
    counts = sorted({len(model["seeds"]) for model in group["models"]})
    if counts == [1]:
        return "One seed per model."
    return ("Mean ± standard deviation over the seeds; seeds per model: "
            + ", ".join(f"{model['label']} {len(model['seeds'])}" for model in group["models"]) + ".")


def table_by_step(group, setting, out, name):
    """Table 1: the first metric (FID) at every checkpoint."""
    metric, title, decimals, higher = METRICS[0]
    steps = sorted({s for model in group["models"] for s, _, _ in curve(model, setting, metric)})
    if not steps:
        return []
    found, target = speedups(group, setting, metric, higher)
    columns = [[value(model, setting, step, metric) for model in group["models"]] for step in steps]
    best = [best_rows(column, higher) for column in columns]
    rows = []
    for i, model in enumerate(group["models"]):
        cells = [model["label"]] + [cell(column[i], decimals) for column in columns]
        bold = {j + 1 for j in range(len(steps)) if i in best[j]}
        if target:
            cells.append("1×" if i == 0 else speedup_text(found.get(i)) or "–")
        rows.append((cells, bold))
    header = ["Method"] + [short_steps(s) for s in steps] + (["Speed-up"] if target else [])
    name_ds = DATASETS.get(group["dataset"], group["dataset"])
    caption = (f"{title} ↓ by training step on {name_ds} ({group['backbone']}), {setting_text(group['settings'][setting])}; "
               f"{group['num_samples']:,} samples against the {group['split']} split.")
    notes = [seeds_note(group)]
    if target:
        notes.append(f"Speed-up: {short_steps(target[0])} steps divided by the steps at which the model reaches the {title} of "
                     f"{group['models'][0]['label']} at {short_steps(target[0])} ({target[1]:.{decimals}f}), interpolated between checkpoints.")
    return write_table(out, name, caption, header, [(None, rows)], notes)


def table_final(group, out, name):
    """Table 2: all metrics of the final models, one block per guidance setting."""
    step = group["final"]
    settings = [s for s in group["settings"] if any(value(m, s, step, METRICS[0][0]) for m in group["models"])]
    settings.sort(key=lambda s: (group["settings"][s].get("cfg_scale", 1.0), group["settings"][s].get("rep_scale") or 0, s))
    if not settings:
        return []
    header = ["Method", "Iter."] + [f"{title} {'↑' if higher else '↓'}" for _, title, _, higher in METRICS]
    blocks = []
    base = group["baseline"]
    if base:
        cells = [f"Real images ({base['split']} split)", "–"] + [cell((base[k], None, 1) if base.get(k) is not None else None, d) for k, _, d, _ in METRICS]
        blocks.append((None, [(cells, set())]))
    for setting in settings:
        entries = [[value(model, setting, step, metric) for model in group["models"]] for metric, *_ in METRICS]
        best = [best_rows(column, higher) for column, (_, _, _, higher) in zip(entries, METRICS)]
        rows = []
        for i, model in enumerate(group["models"]):
            if not any(column[i] for column in entries):
                continue
            cells = [model["label"], short_steps(step)] + [cell(column[i], d) for column, (_, _, d, _) in zip(entries, METRICS)]
            rows.append((cells, {j + 2 for j in range(len(METRICS)) if i in best[j]}))
        text = setting_text(group["settings"][setting])
        blocks.append((text[0].upper() + text[1:], rows))
    name_ds = DATASETS.get(group["dataset"], group["dataset"])
    caption = (f"Final models on {name_ds} ({group['backbone']}, {short_steps(step)} training steps); "
               f"{group['num_samples']:,} samples against the {group['split']} split ({group['num_reference']:,} images).")
    notes = [seeds_note(group)]
    if base:
        notes.append(f"First row: {base['num_samples']:,} real images of the {base['split']} split scored against the same reference, "
                     "roughly what a perfect model would get.")
    return write_table(out, name, caption, header, blocks, notes)


# ---------------------------------------------------------------------------------------------------------
# Example images
# ---------------------------------------------------------------------------------------------------------


def example_image(folder, index, classes):
    """The index-th example image of an evaluation: its own file, or cut out of examples.png."""
    from PIL import Image

    path = folder / "examples" / f"{index}_{classes[index]}.png"
    if path.exists():
        return Image.open(path).convert("RGB")
    strip = Image.open(folder / "examples.png").convert("RGB")
    size = strip.height
    return strip.crop((index * size, 0, (index + 1) * size, size))


def image_grid(cells, row_labels, column_labels, title, gap=4):
    """cells[row][column] = PIL image or None. Images are pasted unscaled; labels left and on top."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        try:  # the font that ships with matplotlib: same look as the curves, and it has the Greek letters
            import matplotlib

            return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), size)
        except (ImportError, OSError):
            try:
                return ImageFont.load_default(size=size)
            except TypeError:  # Pillow < 10.1 has only a small fixed font
                return ImageFont.load_default()

    size = next(image.width for row in cells for image in row if image is not None)
    text, small = font(max(14, size // 12)), font(max(12, size // 15))
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    width = lambda label, f: int(probe.textlength(label, font=f))

    def fit(label):  # shorten a column label that is wider than its image
        while len(label) > 4 and width(label, small) > size - 8:
            label = label[:-2].rstrip() + "…"
        return label

    left = max(width(label, text) for label in row_labels) + 24
    line = int(text.size * 1.5) if hasattr(text, "size") else 22
    top = (line + 8 if title else 8) + line
    canvas = Image.new("RGB", (left + len(column_labels) * (size + gap) - gap + 8, top + len(cells) * (size + gap) - gap + 8), "white")
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((8, 8), title, fill=INK, font=text)
    for j, label in enumerate(column_labels):
        label = fit(label)
        draw.text((left + j * (size + gap) + (size - width(label, small)) // 2, top - line), label, fill=MUTED, font=small)
    for i, (row, label) in enumerate(zip(cells, row_labels)):
        y = top + i * (size + gap)
        draw.text((8, y + size // 2 - line // 2), label, fill=INK, font=text)
        for j, image in enumerate(row):
            if image is None:
                draw.rectangle((left + j * (size + gap), y, left + j * (size + gap) + size - 1, y + size - 1), fill="#f4f4f4")
            else:
                canvas.paste(image, (left + j * (size + gap), y))
    return canvas


def example_grids(group, curve_setting, args, out, suffix):
    import importlib.util

    if importlib.util.find_spec("PIL") is None:
        log("pillow is not installed, no example images:  pip install pillow")
        return []
    paths, step = [], group["final"]
    name_ds = DATASETS.get(group["dataset"], group["dataset"])
    pretty = lambda name: name.replace("_", " ")

    # Final models: rows = models, columns = classes; one file per guidance setting.
    for setting in group["settings"]:
        members = [(model, model["examples"].get((setting, step))) for model in group["models"]]
        members = [(model, e) for model, e in members if e]
        if not members:
            continue
        classes = members[0][1][2]
        cells = [[example_image(folder, j, cls) if cls == classes else None for j in range(len(classes))] for _, (_, folder, cls) in members]
        title = None if args.no_titles else f"{name_ds}, {short_steps(step)} steps, {setting_text(group['settings'][setting])}"
        path = out / f"examples_{suffix}_{setting}.png"
        image_grid(cells, [model["label"] for model, _ in members], [pretty(c) for c in classes], title).save(path)
        paths.append(path)

    # One class over training: rows = models, columns = checkpoints; one file per class.
    steps = sorted({s for model in group["models"] for (setting, s) in model["examples"] if setting == curve_setting})
    members = [model for model in group["models"] if any(setting == curve_setting for setting, _ in model["examples"])]
    if len(steps) > 1 and members:
        classes = next(e[2] for model in members for (setting, _), e in model["examples"].items() if setting == curve_setting)
        for j, name in enumerate(classes):
            cells = []
            for model in members:
                row = []
                for s in steps:
                    e = model["examples"].get((curve_setting, s))
                    row.append(example_image(e[1], j, e[2]) if e and e[2] == classes else None)
                cells.append(row)
            title = None if args.no_titles else f"{name_ds}, class \"{pretty(name)}\", {setting_text(group['settings'][curve_setting])}, by training step"
            path = out / f"training_{suffix}_{''.join(c if c.isalnum() or c in '-.' else '_' for c in name)}.png"
            image_grid(cells, [model["label"] for model in members], [short_steps(s) for s in steps], title).save(path)
            paths.append(path)
    return paths


# ---------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------


def overview(group):
    """Which evaluations were found: one line per setting, one mark per model and checkpoint."""
    lines = []
    for setting in group["settings"]:
        lines.append(f"    {setting}: steps " + " ".join(short_steps(s) for s in group["steps"]))
        for model in group["models"]:
            marks = " ".join(("x" if (setting, s) in model["data"] else ".").center(len(short_steps(s))) for s in group["steps"])
            seeds = f"  ({len(model['seeds'])} seeds)" if len(model["seeds"]) > 1 else ""
            lines.append(f"      {model['label']:24s} {marks}{seeds}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", help="result folder of one evaluation: <output_dir>/<experiment>/<name>, e.g. eval/sit-s-repro/adm")
    parser.add_argument("--out", default=None, help="where to write (default: <results>/figures)")
    parser.add_argument("--setting", default=None, help="guidance setting of the curves and Table 1 (default: the one with the most checkpoints)")
    parser.add_argument("--xscale", choices=["log", "linear"], default="log")
    parser.add_argument("--yscale", choices=["log", "linear"], default="log", help="scale of the FID and sFID axes")
    parser.add_argument("--legend", choices=["below", "inside"], default="below",
                        help="legend of the FID curve: below the plot (default) or inside it, in its emptiest corner")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"], help="file types of the curves (default: pdf png)")
    parser.add_argument("--dpi", type=int, default=200, help="resolution of the PNG curves")
    parser.add_argument("--no-titles", action="store_true", help="no titles inside the figures (for figures with a LaTeX caption)")
    parser.add_argument("--no-examples", action="store_true", help="skip the example image grids")
    args = parser.parse_args()

    results = Path(args.results)
    groups, count = load(results)
    if not groups:
        sys.exit(f"no finished evaluation found under {results}/runs (expected runs/<run>/step-<n>/<setting>/metrics.json)")
    out = Path(args.out) if args.out else results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt = pyplot()
    backbones = {}
    for dataset, backbone in groups:
        backbones.setdefault(dataset, []).append(backbone)

    log(f"{count} finished evaluation(s) under {results}")
    written = []
    for (dataset, backbone), group in sorted(groups.items()):
        suffix = dataset if len(backbones[dataset]) == 1 else f"{dataset}_{backbone.replace('/', '-')}"
        setting = args.setting or default_setting(group)
        if setting not in group["settings"]:
            sys.exit(f"--setting {setting}: {dataset} has only {', '.join(group['settings'])}")
        print(f"\n  {DATASETS.get(dataset, dataset)}, {backbone}  (x = found, . = missing; curves and Table 1 use `{setting}`)")
        print(overview(group))
        if group["models"][0]["method"] != "sit":
            print("    no baseline (method sit) among the results: no reference level and no speed-ups")
        else:
            last = [step for step, _, _ in curve(group["models"][0], setting, METRICS[0][0])][-1:]
            if last and last[0] != group["final"]:
                print(f"    NOTE: the baseline is not evaluated at {short_steps(group['final'])} yet; the reference level and the speed-ups "
                      f"use its value at {short_steps(last[0])}")
        written += figure_fid_curve(plt, group, setting, args, out, f"fid_curve_{suffix}")
        written += figure_all_metrics(plt, group, setting, args, out, f"metrics_{suffix}")
        written += table_by_step(group, setting, out, f"table1_{suffix}")
        written += table_final(group, out, f"table2_{suffix}")
        if not args.no_examples:
            written += example_grids(group, setting, args, out, suffix)
    print()
    log(f"{len(written)} file(s) written to {out}")
    for path in written:
        print("   ", path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
