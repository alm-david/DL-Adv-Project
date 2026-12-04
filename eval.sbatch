#!/usr/bin/env bash
#SBATCH --job-name=dla-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:10
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --constraint="eowyn|arwen|galadriel|belegost|balrog|khazadum"
#SBATCH --output=logs/%J.out
#SBATCH --error=logs/%J.out
#SBATCH --signal=B:USR1@120
#
# One job on one node: evaluate.py evaluates every checkpoint of eval.yaml, one checkpoint per GPU.
#
#   mkdir -p logs                                  # once
#   sbatch eval.sbatch                             # everything that is not evaluated yet
#   sbatch eval.sbatch --only 'imagenette_*'       # arguments go to evaluate.py
#   sbatch --gres=gpu:2 eval.sbatch --set name=smoke sampling.num_samples=500 select.checkpoints=[10000] --only 'imagenette_*_sit_*' 'imagenette_*_redi_*'
#
# Submit from the folder with the code. Submitting again continues: finished evaluations are skipped.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# ---- EDIT: the two Python environments -----------------------------------------------------------------------
# Sampling runs in the JAX environment of training (it also needs pillow: pip install pillow).
PYTHON=${PYTHON:-$HOME/miniforge3/envs/dla-jax/bin/python}
# Decoding and metrics run in a PyTorch environment: torch with CUDA, diffusers (the one of encode_data.py), plus
#   pip install --no-deps torch-fidelity; pip install scipy pillow     (torchvision is not needed)
export PYTHON_TORCH=${PYTHON_TORCH:-$HOME/miniforge3/envs/dla-torch/bin/python}
# --------------------------------------------------------------------------------------------------------------
CONFIG=${CONFIG:-eval.yaml}

echo "job ${SLURM_JOB_ID:-none} on $(hostname), $(date)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
# The import errors of these checks are shown (not hidden), so the log says what exactly is wrong.
if ! "$PYTHON" -c "import jax, flax, wandb, yaml, numpy"; then
    echo "ERROR: '$PYTHON' cannot import jax / flax / wandb / yaml / numpy (see the message above). Edit PYTHON in eval.sbatch."
    exit 1
fi
"$PYTHON" -c "import PIL" 2>/dev/null || echo "WARNING: no pillow in '$PYTHON': image grids and W&B images will be skipped (pip install pillow)"
if ! "$PYTHON_TORCH" -c "
import torch, scipy, PIL, numpy
from diffusers.models import AutoencoderKL
from evaluation.inception import _inception_class
_inception_class()
"; then
    echo "ERROR: '$PYTHON_TORCH' cannot import what decoding and scoring need (see the message above):"
    echo "       torch, diffusers, torch-fidelity, scipy, pillow, numpy. torchvision is not needed."
    echo "       Edit PYTHON_TORCH in eval.sbatch, or install what is missing, e.g. pip install --no-deps torch-fidelity"
    exit 1
fi

# W&B keeps a copy of every downloaded checkpoint in its cache (0.26 GB each). Give this job its own cache on the
# node's SSD, not in the home directory, and delete it at the end.
SCRATCH=/local_storage/users/${USER:-$(id -un)}
CACHE=
if mkdir -p "$SCRATCH/wandb" 2>/dev/null; then
    CACHE=$SCRATCH/wandb/cache-eval-${SLURM_JOB_ID:-$$}
    export WANDB_CACHE_DIR=$CACHE WANDB_DATA_DIR=$SCRATCH/wandb/data
fi

# Run in the background and wait: bash only handles the time-limit signal (USR1) while it is waiting.
"$PYTHON" -u evaluate.py "$CONFIG" "$@" &
PID=$!
trap 'echo "[eval.sbatch] signal received, stopping"; kill -TERM "$PID" 2>/dev/null' USR1 TERM INT
wait "$PID"
CODE=$?
while kill -0 "$PID" 2>/dev/null; do  # `wait` returns early when a trapped signal arrives
    wait "$PID"
    CODE=$?
done
[[ -n $CACHE ]] && rm -rf "$CACHE"
echo "evaluate.py exited with code $CODE on $(date)   (0: all evaluated, 75: submit again to continue, 1: something failed)"
exit "$CODE"
