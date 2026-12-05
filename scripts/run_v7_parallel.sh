#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs/v7

PIDS=()

run() {
    local variant=$1
    local kill_reward=$2
    local miss_penalty=$3
    shift 3

    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    python -u -m training_v7.train_multiseed \
        --variant "$variant" \
        --steps 10000000 \
        --seed 42 \
        --init-seed 45 \
        --device cpu \
        --difficulty progressive \
        --frames 8 \
        --stride 5 \
        --dodge \
        --threads 1 \
        --shot-penalty 0.05 \
        --kill-reward "$kill_reward" \
        --miss-penalty "$miss_penalty" \
        --ignore-score-rollback \
        --gamma 0.999 \
        --learning-rate 0.00005 \
        --buffer-size 500000 \
        --eval-freq 25000 \
        --eval-episodes 100 \
        --eval-seed 100000 \
        "$@" \
        > "logs/v7/${variant}.log" 2>&1 &

    PIDS+=("$!")
    echo "STARTED: $variant PID=$!"
}

trap 'kill "${PIDS[@]}" 2>/dev/null || true; exit 130' INT TERM

wait_batch() {
    local failed=0
    for PID in "${PIDS[@]}"; do
        if wait "$PID"; then
            echo "FINISHED: $PID"
        else
            echo "FAILED: $PID"
            failed=1
        fi
    done
    PIDS=()
    return "$failed"
}

run A 2.0 0.0
run B 2.5 0.1
run C 3.0 0.3 --stepped-wave-reward
run D 4.0 0.5 --stepped-wave-reward

wait_batch

python -m training_v7.plot_multiseed
