#!/bin/bash
# ==============================================================================
# Full-Dataset TikTok Q4 Prompt Rewrite with 8 Concurrent Workers (Plan A)
# Sequence: test (1,156) -> val (1,120) -> train (8,574)
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$EXP_DIR" || exit 1

PY="/home/shangguanrz/miniconda3/envs/deepgen/bin/python"
BASE_PORT=18791
K=8

mkdir -p logs

# Step 1: Safe Backup of Old Prompts and Records (if not already backed up)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
if [ -d "prompts" ] && [ ! -d "prompts_backup_old_20261024" ]; then
    echo "Backing up old prompts to prompts_backup_old_20261024..."
    cp -r prompts prompts_backup_old_20261024
fi

if [ -d "records" ] && [ ! -d "records_backup_old_20261024" ]; then
    echo "Backing up old records to records_backup_old_20261024..."
    mv records records_backup_old_20261024
fi

mkdir -p records/test records/val records/train

echo "================================================================================"
echo "STARTING 8-WORKER Q4 FULL REWRITE ON TIKTOK AT $(date)"
echo "Target: 10,850 pairs across test (1,156), val (1,120), train (8,574)"
echo "================================================================================"

SPLITS=("test" "val" "train")

for SPLIT in "${SPLITS[@]}"; do
    echo ""
    echo "--------------------------------------------------------------------------------"
    echo "STARTING SPLIT: $SPLIT ($K parallel workers on ports $BASE_PORT..$((BASE_PORT + K - 1)))"
    echo "Time: $(date)"
    echo "--------------------------------------------------------------------------------"

    # Spawn 8 workers
    PIDS=()
    for (( i=0; i<K; i++ )); do
        PORT=$((BASE_PORT + i))
        LOG_FILE="logs/${SPLIT}_shard${i}_q4.log"
        echo "  [Worker $i/$K] Port $PORT -> $LOG_FILE"
        $PY -u scripts/pe_rewrite_tiktok_q4.py run \
            --split "$SPLIT" \
            --shard-index "$i" \
            --shard-count "$K" \
            --port "$PORT" \
            > "$LOG_FILE" 2>&1 &
        PIDS+=($!)
    done

    # Wait for all 8 workers in this split to complete
    echo "Waiting for all $K workers for split $SPLIT..."
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done

    echo "All $K workers for split $SPLIT have finished!"

    # Assemble prompts for this split
    echo "Assembling prompt bank for split $SPLIT..."
    $PY scripts/pe_rewrite_tiktok_q4.py assemble --split "$SPLIT"
    echo "Split $SPLIT assemble complete!"
done

echo ""
echo "================================================================================"
echo "ALL SPLITS COMPLETED AT $(date)"
echo "Generating final global assemble summary..."
$PY scripts/pe_rewrite_tiktok_q4.py assemble

echo ""
echo "Running Quality Check on 5 random test samples:"
$PY scripts/pe_rewrite_tiktok_q4.py qc --split test --count 5

# Kill llama-server background instances
echo ""
echo "Cleaning up llama-server instances..."
pkill -9 llama-server || true

echo "================================================================================"
echo "ALL DONE SUCCESSFULLY! Prompts are ready in $EXP_DIR/prompts/"
echo "================================================================================"
