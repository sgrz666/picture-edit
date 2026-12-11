#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python=/home/shangguanrz/nihaochen/envs/qwen21/bin/python

# Shards can finish at different times. Audit coverage after both have exited.
for pid in "$@"; do
    while state=$(ps -o stat= -p "$pid") && [[ -n "$state" && "$state" != Z* ]]; do
        sleep 5
    done
done
expected=180
completed=0
if [[ -d output ]]; then
    completed=$(find output -name request.json -type f | wc -l)
fi
if [[ "$completed" -ne "$expected" ]]; then
    printf 'Incomplete inference after workers exited (%s/%s)\n' "$completed" "$expected" >&2
    exit 1
fi
export CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
exec "$python" -u scripts/review_branch_ablation.py
