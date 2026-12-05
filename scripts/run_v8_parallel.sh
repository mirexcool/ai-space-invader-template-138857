#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs/v8

CHECKPOINT="models/multiseed/seed42_init45_20261203_202141/best_success_rate_14.zip"

PIDS=()

run() {
    local variant=$1
    local dodge_probability=$2

    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    python -u -m training_v8.train_finetune \
        --variant "$variant" \
        --checkpoint "$CHECKPOINT" \
        --dodge-probability "$dodge_probability" \
        --steps 3000000 \
        --seed 42 \
        --threads 1 \
        --learning-rate 0.00001 \
        --buffer-size 500000 \
        --eval-freq 25000 \
        --eval-episodes 100 \
        --eval-seed 100000 \
        > "logs/v8/${variant}.log" 2>&1 &

    PIDS+=("$!")
    echo "STARTED: $variant PID=$!"
}

trap 'kill "${PIDS[@]}" 2>/dev/null || true; exit 130' INT TERM

run A 1.0
run B 0.5
run C 0.1
run D 0.0

FAILED=0

for PID in "${PIDS[@]}"; do
    if wait "$PID"; then
        echo "FINISHED: $PID"
    else
        echo "FAILED: $PID"
        FAILED=1
    fi
done

python -m training_v8.plot_multiseed

exit "$FAILED"
