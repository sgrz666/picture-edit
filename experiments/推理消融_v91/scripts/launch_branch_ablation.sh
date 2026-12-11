#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python=/home/shangguanrz/nihaochen/envs/qwen21/bin/python

# Parallel workers each run all arms on their own sample shard.
if [[ "${1:-}" == worker ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$2"
    exec "$python" -u scripts/run_branch_ablation.py --shard "$(($2 - 1))"
fi

tag=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p logs
set -C
for gpu in 1 2; do
    logfile="logs/gpu${gpu}-${tag}.log"
    nohup bash scripts/launch_branch_ablation.sh worker "$gpu" </dev/null >"$logfile" 2>&1 &
    printf 'GPU %s PID %s %s\n' "$gpu" "$!" "$logfile"
done
