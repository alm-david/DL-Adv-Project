#!/usr/bin/env bash
#SBATCH --job-name=dla-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:10
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --constraint="eowyn|arwen|galadriel|belegost|balrog|khazadum"
#SBATCH --output=logs/%J.out
#SBATCH --error=logs/%J.out
#SBATCH --signal=B:USR1@300
#
# One job on one node with all 10 GPUs of that node: launch.py trains the whole grid of config.yaml there,
# one model per GPU. The constraint lists the six nodes that have 10 GPUs (3080: eowyn, arwen, galadriel;
# 2080 Ti: belegost, balrog, khazadum).
#
#   mkdir -p logs                      # once: SLURM does not create the folder of --output
#   sbatch train.sbatch                # whichever of the six nodes is free first
#   bash submit.sh                     # the same, but picks a free 3080 node before a free 2080 Ti node
#   sbatch train.sbatch --only 'imagenette_*' --set train.num_steps=20000      # arguments go to launch.py
#
# Submit from the folder with the code. Submitting again continues the runs that are not finished.
# 300 s before the time limit (and on scancel) the runs save their state and stop.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# ---- EDIT: the Python of the environment with requirements.txt installed ------------------------------------
PYTHON=${PYTHON:-$HOME/miniforge3/envs/dla-jax/bin/python}
# --------------------------------------------------------------------------------------------------------------
CONFIG=${CONFIG:-config.yaml}

echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
if ! "$PYTHON" -c "import jax, flax, optax, wandb, yaml" 2>/dev/null; then
    echo "ERROR: '$PYTHON' cannot import jax / flax / optax / wandb / yaml. Edit PYTHON in train.sbatch."
    exit 1
fi

# W&B keeps copies of uploaded files in its cache and staging folders; put them on the node's SSD so they do
# not count against the 100 GB quota of the home directory. (Run logs stay in <output_dir>/<experiment>/wandb.)
SCRATCH=/local_storage/users/${USER:-$(id -un)}
if mkdir -p "$SCRATCH/wandb" 2>/dev/null; then
    export WANDB_CACHE_DIR=$SCRATCH/wandb/cache WANDB_DATA_DIR=$SCRATCH/wandb/data
fi

# Run in the background and wait: bash only handles the time-limit signal (USR1) while it is waiting.
"$PYTHON" -u launch.py "$CONFIG" "$@" &
PID=$!
trap 'echo "[train.sbatch] signal received, asking the runs to save and stop"; kill -TERM "$PID" 2>/dev/null' USR1 TERM INT
wait "$PID"
CODE=$?
while kill -0 "$PID" 2>/dev/null; do  # `wait` returns early when a trapped signal arrives
    wait "$PID"
    CODE=$?
done
echo "launch.py exited with code $CODE on $(date)   (0: all runs finished, 75: submit again to continue, 1: a run failed)"
exit "$CODE"
