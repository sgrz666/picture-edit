#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/shangguanrz/小红书新下载批次全流程处理_20261231"
PY="/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"
export CUDA_HOME="/home/shangguanrz/nihaochen/envs/qwen21"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export PIC_EDIT_REPO="/home/shangguanrz/project/pic-edit"

MANIFEST="$ROOT/data/manifest_full.json"
OUT_FEAT="$ROOT/output/features_full_w6"
OUT_MINE="$ROOT/output/mined_full"
OUT_R1="$ROOT/output/review_full/r1"
CACHE="$ROOT/data/cache"
LOGDIR="$ROOT/logs"
mkdir -p "$OUT_FEAT" "$CACHE" "$LOGDIR"

if [ ! -f "$MANIFEST" ]; then
  echo "[$(date '+%F %T')] Building full frozen manifest (100% complete 20261229)..."
  "$PY" -u "$ROOT/scripts/build_inventory.py" --workers 16 --out "$MANIFEST" 2>&1 | tee "$LOGDIR/build_inventory_full.log"
fi

WORLD=6
echo "[$(date '+%F %T')] Launching $WORLD shards across GPUs 0, 1, 2 (8800 cache hits + ~723 new)..."
PIDS=()
for RANK in 0 1 2 3 4 5; do
  GPU=$((RANK % 3))
  LOGF="$LOGDIR/extract_full_rank${RANK}_gpu${GPU}.log"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u "$ROOT/scripts/extract_features.py" \
    --manifest "$MANIFEST" \
    --out-dir "$OUT_FEAT" \
    --cache-dir "$CACHE" \
    --rank "$RANK" \
    --world "$WORLD" \
    --device cuda:0 \
    --min-free-gib 10.0 > "$LOGF" 2>&1 &
  PIDS+=($!)
  sleep 3
done

FAIL=0
for i in "${!PIDS[@]}"; do
  PID="${PIDS[$i]}"
  if wait "$PID"; then
    echo "[$(date '+%F %T')] Rank $i (pid $PID) exited 0"
  else
    RC=$?
    echo "[$(date '+%F %T')] ERROR: Rank $i exited $RC"
    tail -n 30 "$LOGDIR/extract_full_rank${i}_gpu$((i % 3)).log" || true
    FAIL=1
  fi
done
[ "$FAIL" -eq 0 ] || exit 1

echo "[$(date '+%F %T')] Running mine_pairs.py -> $OUT_MINE"
"$PY" -u "$ROOT/scripts/mine_pairs.py" \
  --manifest "$MANIFEST" \
  --features-dir "$OUT_FEAT" \
  --cache-dir "$CACHE" \
  --out-dir "$OUT_MINE" \
  --formal-datasets-dir "/data/shangguanrz/datasets" 2>&1 | tee "$LOGDIR/mine_pairs_full.log"

echo "[$(date '+%F %T')] Building Round 1 review sheets -> $OUT_R1"
"$PY" -u "$ROOT/scripts/build_review_sheets.py" round1 \
  --queue "$OUT_MINE/review_queue.json" \
  --out-dir "$OUT_R1" 2>&1 | tee "$LOGDIR/build_r1_full.log"

echo "[$(date '+%F %T')] FULL EXTRACT + MINE + R1 SHEETS COMPLETE!"
