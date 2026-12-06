#!/usr/bin/env bash
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

BASE="experiments/evolution_B_50gen/models/best_validation.npy"

test -f "$BASE"

STAMP=$(date +%Y%m%d_%H%M%S)
PIDS=()

run() {
    local variant=$1
    local probability=$2
    local sigma=$3

    python -u -m training_evolution.train \
        --variant "$variant" \
        --population 100 \
        --elite 10 \
        --generations 200 \
        --games 20 \
        --workers 2 \
        --seed 43 \
        --mutation-prob "$probability" \
        --sigma "$sigma" \
        --validation-freq 5 \
        --validation-games 100 \
        --validation-seed 110000 \
        --base-model "$BASE" \
        > "logs/evolution/${variant}_${STAMP}.log" 2>&1 &

    PIDS+=("$!")
    echo "STARTED: $variant PID=$!"
}

trap 'kill "${PIDS[@]}" 2>/dev/null || true; exit 130' INT TERM

run B1 0.05 0.005
run B2 0.10 0.005
run B3 0.05 0.010
run B4 0.20 0.005

FAILED=0

for PID in "${PIDS[@]}"; do
    if wait "$PID"; then
        echo "FINISHED: $PID"
    else
        echo "FAILED: $PID"
        FAILED=1
    fi
done

exit "$FAILED"
