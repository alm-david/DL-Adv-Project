"""Train the whole grid of config.yaml inside one job on one node, one model per GPU.

    python launch.py config.yaml [--set key=value ...] [--only PATTERN ...] [--dry-run]

Every model is a separate `train.py` process that sees only its own GPU(s) (CUDA_VISIBLE_DEVICES). With
hardware.gpus_per_model = auto:

  * as long as there are at least as many waiting runs as GPUs, every run gets one GPU, and a GPU that
    becomes free goes straight to the next waiting run;
  * when fewer runs are waiting than GPUs are free (or about to be), the launcher waits until those GPUs are
    free and splits them evenly, e.g. with 10 GPUs the last 2 runs get 5 GPUs each and a single last run gets
    all 10, so no GPU sits idle while there is work.

Runs that already finished (DONE file) are skipped and interrupted ones continue from their saved state, so
submitting the same job again simply carries on. On SIGTERM / SIGUSR1 (job time limit, scancel) the signal is
passed on to the runs, which save their state and exit.

Exit code: 0 all runs finished, 75 stopped by a signal, 1 at least one run failed.
"""
import argparse
import collections
import fnmatch
import getpass
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import grid

EXIT_INTERRUPTED = 75
HERE = Path(__file__).resolve().parent


def log(*args):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *args, flush=True)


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


def speed(k):
    """Assumed speed of a run on k GPUs relative to one GPU (4% lost per extra GPU: a guess, only used to compare plans)."""
    return k / (1 + 0.04 * (k - 1))


def share(free, waiting, soon, gpus_per_model="auto"):
    """
    How many GPUs each of the next runs gets, as a list; empty = start nothing now.

    free: GPUs free now, waiting: runs not started yet, soon: busy GPUs whose run is about to finish.
    """
    if gpus_per_model != "auto":
        return [int(gpus_per_model)] * min(waiting, free // int(gpus_per_model))
    if not free or not waiting:
        return []
    if waiting >= free + soon:  # enough work for every GPU: one run per GPU
        return [1] * free
    if soon:  # fewer runs than GPUs, and more GPUs are about to become free: wait and share them all
        return []
    # Fewer runs than free GPUs. Either all start now on an even split, or they run in groups that divide the
    # GPUs exactly, one group after the other (e.g. 6 runs on 10 GPUs: 5 runs x 2 GPUs, then 1 run x 10 GPUs).
    # Take the plan that is expected to finish first.
    even = [free // waiting + (i < free % waiting) for i in range(waiting)]
    groups, left = [], waiting
    while left:
        size = max(d for d in range(1, left + 1) if free % d == 0)
        groups.append([free // size] * size)
        left -= size
    return even if 1 / speed(min(even)) <= sum(1 / speed(group[0]) for group in groups) else groups[0]


def plan(n_runs, n_gpus, gpus_per_model):
    """What `share` leads to if all runs take equally long: the GPU counts of each round of starts, in order."""
    rounds = []
    while n_runs:
        counts = share(n_gpus, n_runs, 0, gpus_per_model)
        if not counts:
            raise ValueError(f"hardware.gpus_per_model={gpus_per_model} but the job has {n_gpus} GPU(s)")
        rounds.append(counts)
        n_runs -= len(counts)
    return rounds


def describe(rounds):
    """e.g. '10 run(s) on 1 GPU each, then 2 run(s) on 5 GPUs each'."""
    parts = []
    for counts in rounds:
        kinds = sorted(set(counts), reverse=True)
        parts.append(" + ".join(f"{counts.count(k)} run(s) on {k} GPU{'s' if k > 1 else ''} each" for k in kinds))
    merged = []
    for part in parts:  # consecutive identical rounds, e.g. 20 runs on 10 GPUs, are reported once
        if merged and merged[-1][0] == part:
            merged[-1][1] += 1
        else:
            merged.append([part, 1])
    return ", then ".join(part if n == 1 else f"{n} times ({part})" for part, n in merged)


def data_files(cfg, jobs):
    """Paths, relative to data.dir, of the files the given runs read: the training split only."""
    files = set()
    for job in jobs:
        dataset, kinds = job.spec["dataset"], ["vae", "labels"]
        if job.spec["method"] != "sit":
            kinds.append(cfg["data"]["encoder"])
        split = grid.SPLITS[dataset][0]  # the held-out split is not touched during training
        files.add(f"{dataset}/classes.txt")
        files.update(f"{dataset}/{split}_{kind}.npy" for kind in kinds)
    return sorted(files)


def copy_to_local(cfg, files):
    """
    Copy the data files to data.local_copy (node-local SSD) unless an up-to-date copy is already there.
    Returns the folder to train from: the local copy, or data.dir if copying is off or fails.
    """
    source, target = Path(cfg["data"]["dir"]), cfg["data"]["local_copy"]
    if not target:
        return str(source)
    os.environ.setdefault("USER", getpass.getuser())  # for a `$USER` in the configured path
    target = Path(os.path.expandvars(os.path.expanduser(str(target))))
    try:
        todo = []
        for rel in files:
            src, dst = (source / rel).stat(), target / rel
            if not dst.exists() or dst.stat().st_size != src.st_size or int(dst.stat().st_mtime) != int(src.st_mtime):
                todo.append((rel, src.st_size))
        if todo:
            target.mkdir(parents=True, exist_ok=True)
            need, free = sum(size for _, size in todo), shutil.disk_usage(target).free
            if need > 0.9 * free:
                raise OSError(f"needs {need / 2**30:.1f} GiB, only {free / 2**30:.1f} GiB free")
            log(f"copying {len(todo)} data file(s), {need / 2**30:.1f} GiB, to {target} ...")
            t0 = time.time()
            for rel, _ in todo:
                (target / rel).parent.mkdir(parents=True, exist_ok=True)
                part = target / f"{rel}.part{os.getpid()}"
                shutil.copy2(source / rel, part)  # keeps the modification time, which marks the copy as current
                os.replace(part, target / rel)
            log(f"copied in {(time.time() - t0) / 60:.1f} min")
        else:
            log(f"data: using the up-to-date copy in {target}")
        return str(target)
    except OSError as error:
        log(f"WARNING: no local data copy in {target} ({error}); reading from {source} instead")
        return str(source)


class Job:
    def __init__(self, spec, run_dir):
        self.spec, self.name, self.run_dir = spec, spec["name"], run_dir
        self.restarts, self.proc, self.gpus, self.log_file, self.started = 0, None, None, None, None


def read_progress(job):
    """The progress.json its trainer writes at every log step, or None if this start has not written one yet."""
    try:
        progress = json.loads((job.run_dir / "progress.json").read_text())
        return progress if progress["time"] >= job.started else None
    except (OSError, ValueError, KeyError):
        return None


def progress_line(job):
    p = read_progress(job)
    if p is None:
        return "starting (loading data, compiling)"
    speed = f"  {p['steps_per_sec']:.2f} steps/s  ETA {p['eta_hours']:.1f} h" if p["steps_per_sec"] else ""
    return f"step {p['step']}/{p['num_steps']} ({100 * p['step'] / p['num_steps']:.0f}%)  loss {p['loss']:.4f}{speed}"


def finishes_soon(job, minutes):
    """True if the run's own estimate says it is done within `minutes`."""
    p = read_progress(job)
    if p is None or p["eta_hours"] is None:
        return False
    return p["eta_hours"] * 60 - (time.time() - p["time"]) / 60 <= minutes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, passed on to every run")
    parser.add_argument("--only", nargs="*", default=[], metavar="PATTERN", help="train only runs whose name matches, e.g. 'food101_*' '*_redi_*'")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--status-every", type=float, default=600, help="seconds between progress tables in this log")
    parser.add_argument("--cpu", type=int, default=0, metavar="N", help="testing without GPUs: pretend to have N GPUs, runs use virtual CPU devices")
    args = parser.parse_args()

    cfg = grid.load_config(args.config, args.set)
    exp_dir = Path(cfg["output_dir"]) / cfg["experiment"]
    specs = grid.expand_grid(cfg)
    if args.only:
        specs = [s for s in specs if any(fnmatch.fnmatch(s["name"], pattern) for pattern in args.only)]
    jobs = [Job(spec, exp_dir / spec["name"]) for spec in specs]
    finished = [job for job in jobs if (job.run_dir / "DONE").exists()]
    pending = [job for job in jobs if job not in finished]

    gpus = [f"cpu{i}" for i in range(args.cpu)] if args.cpu else visible_gpus()
    if args.dry_run and not gpus:
        gpus = ["?"] * 10
        log("no GPU visible here (login node?): planning for a node with 10 GPUs")
    log(f"experiment '{cfg['experiment']}': {len(jobs)} run(s), {len(finished)} already finished, {len(pending)} to train; "
        f"{len(gpus)} GPU(s): {','.join(gpus) or 'none'}")
    for job in finished:
        log(f"  done     {job.name}")
    if not gpus:
        log("ERROR: no GPU visible (CUDA_VISIBLE_DEVICES is empty and nvidia-smi found none)")
        return 1

    # Fail now rather than in every run if a data file is missing.
    files = data_files(cfg, pending)
    missing = [str(Path(cfg["data"]["dir"]) / rel) for rel in files if not (Path(cfg["data"]["dir"]) / rel).exists()]
    if missing:
        log("ERROR: missing data files:\n  " + "\n  ".join(missing))
        return 1

    if pending and cfg["wandb"]["mode"] == "online":
        import wandb

        if not wandb.login(prompt=False, verify=False):  # looks for WANDB_API_KEY / ~/.netrc, does not contact the server
            log("ERROR: no W&B login found. Run `wandb login` once on the login node (the key is stored in your home directory, "
                "which the compute nodes share) or set WANDB_API_KEY; or use --set wandb.mode=offline.")
            if not args.dry_run:
                return 1
            
        wandb.teardown()

    hw = cfg["hardware"]
    if pending:
        try:
            log("plan, if all runs take equally long: " + describe(plan(len(pending), len(gpus), hw["gpus_per_model"])))
        except ValueError as error:
            log(f"ERROR: {error}")
            return 1
    for job in pending:
        log(f"  pending  {job.name}")
    if args.dry_run or not pending:
        return 0
    overrides = args.set + [f"data.dir={copy_to_local(cfg, files)}"]  # every run reads from the same place

    stop = {"signal": None}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, lambda signum, frame: stop.update(signal=signum))

    def start(job, slot):
        job.run_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(HERE / "train.py"), str(Path(args.config).resolve()), "--run", job.name]
        command += ["--set", *overrides]
        env = dict(os.environ)
        env.pop("WANDB_SERVICE", None)
        if args.cpu:
            command += ["--cpu-devices", str(len(slot))]
        else:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(slot)
        env.setdefault("OMP_NUM_THREADS", "4")  # many processes share the node's cores
        env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", str(cfg["hardware"]["mem_fraction"]))
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
        job.log_file = open(job.run_dir / "log.txt", "a")
        job.log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} started by launch.py on GPU(s) {','.join(slot)} =====\n")
        job.log_file.flush()
        job.proc = subprocess.Popen(command, stdout=job.log_file, stderr=subprocess.STDOUT, env=env, cwd=str(HERE))
        job.gpus, job.started = slot, time.time()
        log(f"started  {job.name} on GPU(s) {','.join(slot)}" + (f" (restart {job.restarts})" if job.restarts else "")
            + f"; log: {job.run_dir / 'log.txt'}")

    results = {"finished": [job.name for job in finished], "interrupted": [], "failed": []}
    free, waiting, active = list(gpus), collections.deque(pending), []
    signalled, last_status = False, time.time()
    while waiting or active:
        if stop["signal"]:
            if not signalled:
                log(f"received signal {stop['signal']}: asking {len(active)} running run(s) to save and stop")
                for job in active:
                    job.proc.send_signal(signal.SIGTERM)
                signalled = True
            results["interrupted"] += [job.name for job in waiting]
            waiting.clear()
        else:
            soon = sum(len(job.gpus) for job in active if finishes_soon(job, hw["share_wait_minutes"]))
            for count in share(len(free), len(waiting), soon, hw["gpus_per_model"]):
                job = waiting.popleft()
                start(job, [free.pop(0) for _ in range(count)])
                active.append(job)
            if waiting and not active:
                log(f"ERROR: cannot place the remaining runs on {len(free)} GPU(s) with hardware.gpus_per_model={hw['gpus_per_model']}")
                results["failed"] += [job.name for job in waiting]
                break
        time.sleep(1.0 if args.cpu else 5.0)
        for job in list(active):
            code = job.proc.poll()
            if code is None:
                continue
            active.remove(job)
            job.log_file.close()
            free += job.gpus
            hours = (time.time() - job.started) / 3600
            if code == 0:
                results["finished"].append(job.name)
                log(f"finished {job.name} after {hours:.2f} h")
            elif code == EXIT_INTERRUPTED or stop["signal"]:
                results["interrupted"].append(job.name)
                log(f"stopped  {job.name} (exit code {code}); it continues from its saved state next time")
            elif job.restarts < int(hw["max_restarts"]):
                job.restarts += 1
                waiting.appendleft(job)
                log(f"CRASHED  {job.name} (exit code {code}) after {hours:.2f} h, restarting it; see {job.run_dir / 'log.txt'}")
            else:
                results["failed"].append(job.name)
                log(f"FAILED   {job.name} (exit code {code}) after {job.restarts} restart(s); see {job.run_dir / 'log.txt'}")
        if active and time.time() - last_status >= args.status_every:
            last_status = time.time()
            log("progress:\n" + "\n".join(f"    {job.name:45s} {progress_line(job)}" for job in active))

    log(f"summary: {len(results['finished'])} finished, {len(results['interrupted'])} to be continued, {len(results['failed'])} failed")
    for name in results["failed"]:
        log(f"  failed: {name}")
    if results["failed"]:
        return 1
    return EXIT_INTERRUPTED if results["interrupted"] else 0


if __name__ == "__main__":
    sys.exit(main())
