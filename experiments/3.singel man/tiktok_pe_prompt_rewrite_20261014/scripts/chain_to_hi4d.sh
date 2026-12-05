#!/bin/bash
# Auto-chain watcher: Monitors TikTok full_run.log for FULL_DONE,
# then immediately runs the exclusive compute benchmark (BF16 vs Q4_K_M) on Hi4D.
set -uo pipefail
TIKTOK_LOG="/home/shangguanrz/project/pic-edit/experiments/3.singel man/tiktok_pe_prompt_rewrite_20261014/logs/full_run.log"
HI4D_DIR="/home/shangguanrz/project/pic-edit/experiments/4.two man /hi4d_pe_prompt_rewrite_20261020"
PY="/home/shangguanrz/nihaochen/envs/qwen21/bin/python"

echo "[$(date -Is)] Chain watcher started. Watching $TIKTOK_LOG for FULL_DONE..."
while :; do
    if grep -q "FULL_DONE" "$TIKTOK_LOG" 2>/dev/null; then
        echo "[$(date -Is)] FULL_DONE detected in TikTok log! Waiting 15s for full GPU idle..."
        sleep 15

        cd "$HI4D_DIR" || exit 1
        mkdir -p logs output/exclusive_benchmark

        echo "[$(date -Is)] Launching exclusive compute benchmark (BF16 vs Q4_K_M)..."
        $PY -u -B scripts/benchmark_exclusive_bf16_vs_q4.py > logs/exclusive_benchmark.log 2>&1

        echo "[$(date -Is)] EXCLUSIVE_BENCHMARK_COMPLETE! Report generated at output/exclusive_benchmark/exclusive_benchmark_report.md"
        echo "[$(date -Is)] All background compute complete. Waiting for user review before running full Hi4D dataset."
        exit 0
    fi
    sleep 30
done
