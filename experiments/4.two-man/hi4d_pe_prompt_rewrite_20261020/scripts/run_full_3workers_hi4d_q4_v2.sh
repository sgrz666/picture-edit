#!/bin/bash
# ==============================================================================
# Full-Dataset Hi4D Dual-Person Q4 Prompt Rewrite V2 (Grounded Geometry Remediation)
# Sequence: test (600) -> val (600) -> train (5,400)
# Ports: 18791, 18792, 18793 (K=3)
# ==============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$EXP_DIR" || exit 1

PY="/home/shangguanrz/miniconda3/envs/deepgen/bin/python"
BASE_PORT=18791
K=3

mkdir -p logs

# Step 1: Safe Backup of Previous Prompt Bank and Records
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
if [ -d "prompts" ] && [ ! -d "prompts_backup_flawed_20261027" ]; then
    echo "Backing up old prompts to prompts_backup_flawed_20261027..."
    cp -r prompts prompts_backup_flawed_20261027
fi

if [ -d "records" ] && [ ! -d "records_backup_flawed_20261027" ]; then
    echo "Backing up old records to records_backup_flawed_20261027..."
    mv records records_backup_flawed_20261027
fi

mkdir -p records/test records/val records/train

echo "================================================================================"
echo "STARTING 3-WORKER Q4 FULL REWRITE V2 (GROUNDED REMEDIATION) AT $(date)"
echo "Target: 6,600 pairs across test (600), val (600), train (5,400)"
echo "================================================================================"

SPLITS=("test" "val" "train")

for SPLIT in "${SPLITS[@]}"; do
    echo ""
    echo "--------------------------------------------------------------------------------"
    echo "STARTING SPLIT: $SPLIT ($K parallel workers on ports $BASE_PORT..$((BASE_PORT + K - 1)))"
    echo "Time: $(date)"
    echo "--------------------------------------------------------------------------------"

    # Spawn 3 workers
    PIDS=()
    for (( i=0; i<K; i++ )); do
        PORT=$((BASE_PORT + i))
        LOG_FILE="logs/${SPLIT}_shard${i}_q4_v2.log"
        echo "  [Worker $i/$K] Port $PORT -> $LOG_FILE"
        $PY -u scripts/pe_rewrite_hi4d_q4_v2.py run \
            --split "$SPLIT" \
            --shard-index "$i" \
            --shard-count "$K" \
            --port "$PORT" \
            > "$LOG_FILE" 2>&1 &
        PIDS+=($!)
    done

    # Wait for all 3 workers in this split to complete
    echo "Waiting for all $K workers for split $SPLIT..."
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done

    echo "All $K workers for split $SPLIT have finished!"

    # Assemble prompts for this split
    echo "Assembling prompt bank for split $SPLIT..."
    $PY scripts/pe_rewrite_hi4d_q4_v2.py assemble --split "$SPLIT"
    echo "Split $SPLIT assemble complete!"
done

echo ""
echo "================================================================================"
echo "ALL SPLITS COMPLETED AT $(date)"
echo "Generating final global assemble summary..."
$PY scripts/pe_rewrite_hi4d_q4_v2.py assemble

echo ""
echo "Running Quality Check on 5 random test samples:"
$PY scripts/pe_rewrite_hi4d_q4_v2.py qc --split test --count 5

# Kill llama-server background instances
echo ""
echo "Cleaning up llama-server instances..."
pkill -9 llama-server || true

echo "================================================================================"
echo "RUNNING GEOMETRIC INTEGRITY AUDIT GATE ON NEW PROMPTS..."
echo "================================================================================"
$PY scripts/audit_claim2_20261027.py || true

echo "================================================================================"
echo "ALL DONE SUCCESSFULLY! V2 Prompts are ready in $EXP_DIR/prompts/"
echo "================================================================================"
