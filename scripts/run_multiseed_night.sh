#!/usr/bin/env bash

set -euo pipefail

mkdir -p logs/multiseed

PIDS=()

for INIT in 10000 10001 10002 10003 10004 10005; do

    EXTRA_ARGS=()

    if [[ "$INIT" != "original" ]]; then
        EXTRA_ARGS=(--init-seed "$INIT")
    fi

    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    python -u -m training_v1.train_multiseed \
        --steps 10000000 \
        --seed 42 \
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
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        > "logs/multiseed/init_${INIT}.log" 2>&1 &

    PID=$!
    PIDS+=("$PID")

    echo "STARTED: init=$INIT PID=$PID"

done

FAILED=0

for PID in "${PIDS[@]}"; do
    if wait "$PID"; then
        echo "FINISHED: PID=$PID"
    else
        echo "FAILED: PID=$PID"
        FAILED=1
    fi
done

python -m training_v1.plot_multiseed

exit "$FAILED"
