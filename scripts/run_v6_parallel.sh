#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs/v6
PIDS=()

run() {
    local variant=$1
    local seed=$2
    local kill_reward=$3
    local miss_penalty=$4
    local dodge_alpha=$5
    local dodge_cap=$6

    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    python -u -m training_v6.train_multiseed \
        --variant "$variant" \
        --steps 10000000 \
        --seed 42 \
        --init-seed "$seed" \
        --device cpu \
        --difficulty progressive \
        --frames 8 \
        --stride 5 \
        --dodge \
        --threads 1 \
        --shot-penalty 0.05 \
        --ignore-score-rollback \
        --gamma 0.999 \
        --learning-rate 0.00005 \
        --eval-freq 25000 \
        --eval-episodes 100 \
        --eval-seed 100000 \
        --buffer-size 250000 \
        --kill-reward "$kill_reward" \
        --miss-penalty "$miss_penalty" \
        --dodge-alpha "$dodge_alpha" \
        --dodge-cap "$dodge_cap" \
        > "logs/v6/${variant}.log" 2>&1 &

    PIDS+=("$!")
    echo "STARTED: $variant PID=$!"
}

trap 'kill "${PIDS[@]}" 2>/dev/null || true; exit 130' INT TERM

run A 45 3.0 0.1 0.01 1.0
run B 47 4.0 0.2 0.025 2.0
run C 48 4.0 0.3 0.05 2.0
run D 49 6.0 0.5 0.1 3.0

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
