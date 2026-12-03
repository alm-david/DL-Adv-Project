#!/usr/bin/env bash
# Submit to the 3080 nodes; if the job has not started after WAIT_MIN minutes, also allow the 2080 Ti nodes.
# Usage: WAIT_MIN=60 nohup bash submit_wait.sh [launch.py arguments] > logs/submit_wait.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
FAST="eowyn|arwen|galadriel"
ALL="$FAST|belegost|balrog|khazadum"
mkdir -p logs
job=$(sbatch --parsable --constraint="$FAST" train.sbatch "$@")
echo "$(date): submitted job $job to $FAST, waiting up to ${WAIT_MIN:=60} min for it to start"
for ((i = 0; i < WAIT_MIN; i++)); do
    sleep 60
    state=$(squeue -h -j "$job" -o %T 2>/dev/null || true)
    if [[ $state != PENDING ]]; then echo "$(date): job $job is ${state:-no longer queued}"; exit 0; fi
done
scontrol update JobId="$job" Features="$ALL"
echo "$(date): still pending, job $job may now also run on the 2080 Ti nodes"