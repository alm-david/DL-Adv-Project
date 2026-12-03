#!/usr/bin/env bash
# Submit train.sbatch, preferring RTX 3080 nodes:
#   1. if a 3080 node has all 10 GPUs free now  -> restrict the job to those nodes,
#   2. else if a 2080 Ti node has all 10 free   -> restrict the job to those nodes,
#   3. else                                     -> queue for whichever of the six nodes frees up first.
# Arguments are passed on to launch.py:   bash submit.sh --only 'food101_*'
# To wait for a 3080 node no matter what: sbatch --constraint="eowyn|arwen|galadriel" train.sbatch
set -euo pipefail
cd "$(dirname "$0")"

FAST=(eowyn arwen galadriel)       # 10 x RTX 3080
SLOW=(belegost balrog khazadum)    # 10 x RTX 2080 Ti
NEED=10

free_gpus() {  # number of unallocated GPUs on node $1; 0 if the node is down, drained or reserved
    local info state total used
    info=$(scontrol -o show node "$1" 2>/dev/null) || { echo 0; return; }
    state=$(sed -n 's/.* State=\([^ ]*\).*/\1/p' <<<"$info")
    case "$state" in
        *DOWN* | *DRAIN* | *FAIL* | *MAINT* | *RESERVED* | *NOT_RESPONDING* | *INVAL* | "") echo 0; return ;;
    esac
    total=$(grep -o 'CfgTRES=[^ ]*' <<<"$info" | grep -o 'gres/gpu=[0-9]*' | head -1 | cut -d= -f2 || true)
    used=$(grep -o 'AllocTRES=[^ ]*' <<<"$info" | grep -o 'gres/gpu=[0-9]*' | head -1 | cut -d= -f2 || true)
    echo $((${total:-0} - ${used:-0}))
}

free_nodes() {  # the nodes among "$@" with at least NEED free GPUs, joined by "|"
    local node out=()
    for node in "$@"; do
        local n
        n=$(free_gpus "$node")
        echo "  $node: $n GPU(s) free" >&2
        if ((n >= NEED)); then out+=("$node"); fi
    done
    (IFS='|'; echo "${out[*]:-}")
}

echo "free GPUs on the 10-GPU nodes:" >&2
fast=$(free_nodes "${FAST[@]}")
slow=$(free_nodes "${SLOW[@]}")
if [[ -n $fast ]]; then
    nodes=$fast; why="a 3080 node is free"
elif [[ -n $slow ]]; then
    nodes=$slow; why="no 3080 node is free, a 2080 Ti node is"
else
    nodes=$(IFS='|'; echo "${FAST[*]}|${SLOW[*]}"); why="none is free now, the job queues for the first that is"
fi
mkdir -p logs
echo "submitting to: $nodes ($why)"
sbatch --constraint="$nodes" train.sbatch "$@"
