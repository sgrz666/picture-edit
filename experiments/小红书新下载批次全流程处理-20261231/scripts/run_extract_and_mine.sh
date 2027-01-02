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

WORLD=6
OUT_FEAT="$ROOT/output/features_w6"
OUT_MINE="$ROOT/output/mined_v1"
CACHE="$ROOT/data/cache"
MANIFEST="$ROOT/data/manifest.json"
LOGDIR="$ROOT/logs"
mkdir -p "$OUT_FEAT" "$CACHE" "$LOGDIR"

echo "[$(date '+%F %T')] Starting $WORLD-shard SDPose feature extraction (GPU 0: ranks 0,2,4; GPU 2: ranks 1,3,5)"
echo "[$(date '+%F %T')] CPU cores: $(nproc)"

PIDS=()
for RANK in 0 1 2 3 4 5; do
  if [ $((RANK % 2)) -eq 0 ]; then
    GPU=0
  else
    GPU=2
  fi
  LOGF="$LOGDIR/extract_rank${RANK}_gpu${GPU}.log"
  echo "[$(date '+%F %T')] Launching rank $RANK/$WORLD on GPU $GPU -> $LOGF"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u "$ROOT/scripts/extract_features.py" \
    --manifest "$MANIFEST" \
    --out-dir "$OUT_FEAT" \
    --cache-dir "$CACHE" \
    --rank "$RANK" \
    --world "$WORLD" \
    --device cuda:0 \
    --min-free-gib 10.0 > "$LOGF" 2>&1 &
  PIDS+=($!)
  sleep 8
done

FAIL=0
for i in "${!PIDS[@]}"; do
  PID="${PIDS[$i]}"
  if wait "$PID"; then
    echo "[$(date '+%F %T')] Rank $i (pid $PID) exited 0"
  else
    RC=$?
    echo "[$(date '+%F %T')] ERROR: Rank $i (pid $PID) exited $RC"
    tail -n 30 "$LOGDIR/extract_rank${i}_gpu$(( (i % 2) == 0 ? 0 : 2 )).log" || true
    FAIL=1
  fi
done

if [ "$FAIL" -ne 0 ]; then
  echo "[$(date '+%F %T')] Feature extraction failed on one or more shards!"
  exit 1
fi

echo "[$(date '+%F %T')] All $WORLD shards complete! Running mine_pairs.py..."
"$PY" -u "$ROOT/scripts/mine_pairs.py" \
  --manifest "$MANIFEST" \
  --features-dir "$OUT_FEAT" \
  --cache-dir "$CACHE" \
  --out-dir "$OUT_MINE" \
  --formal-datasets-dir "/data/shangguanrz/datasets" 2>&1 | tee "$LOGDIR/mine_pairs.log"

echo "[$(date '+%F %T')] Mining complete! Building Round 1 review sheets..."
"$PY" -u "$ROOT/scripts/build_review_sheets.py" round1 \
  --queue "$OUT_MINE/review_queue.json" \
  --out-dir "$ROOT/output/review/r1" 2>&1 | tee "$LOGDIR/build_r1_sheets.log"

echo "[$(date '+%F %T')] ALL DONE (extract + mine + r1 sheets)"
