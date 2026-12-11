#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python=/home/shangguanrz/nihaochen/envs/qwen21/bin/python

expected=180
while true; do
    completed=0
    if [[ -d output ]]; then
        completed=$(find output -name request.json -type f | wc -l)
    fi
    if [[ "$completed" -eq "$expected" ]]; then
        break
    fi
    for pid in "$@"; do
        if ! kill -0 "$pid" 2>/dev/null || [[ "$(ps -o stat= -p "$pid")" == Z* ]]; then
            printf 'Worker %s exited before completion (%s/%s)\n' "$pid" "$completed" "$expected" >&2
            exit 1
        fi
    done
    sleep 15
done

# Wait for residual validation and the GPU allocation to be released.
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null && [[ "$(ps -o stat= -p "$pid")" != Z* ]]; do
        sleep 2
    done
done
export CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec "$python" -u scripts/review_branch_ablation.py
