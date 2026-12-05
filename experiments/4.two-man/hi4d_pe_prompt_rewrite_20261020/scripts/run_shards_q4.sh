#!/bin/bash
# Launch K concurrent Q4_K_M workers on Hi4D (default K=5)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

SPLIT=${1:-test}
K=${2:-5}
PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
BASE_PORT=18791

mkdir -p logs

echo "Launching $K concurrent Q4 workers for split=$SPLIT..."
for (( i=0; i<K; i++ )); do
    PORT=$((BASE_PORT + i))
    LOG="logs/${SPLIT}_shard${i}_q4.log"
    echo "  [Worker $i/$K] Port $PORT -> $LOG"
    nohup $PY -u -B scripts/pe_rewrite_hi4d_q4.py run \
        --split "$SPLIT" \
        --shard-index "$i" \
        --shard-count "$K" \
        --port "$PORT" \
        > "$LOG" 2>&1 &
done

echo "All $K workers spawned!"
