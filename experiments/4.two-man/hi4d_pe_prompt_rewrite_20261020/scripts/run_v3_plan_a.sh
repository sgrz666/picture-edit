#!/usr/bin/env bash
# Hi4D dual prompt rewrite, generation v3.
#
# Writes into $EXP_DIR/v3_plan_a so the existing v2 bank and records are never touched:
# `assemble` overwrites prompts/ in place, and the resume check skips any record whose schema
# already matches, which would make a same-directory re-run a silent no-op.
#
# Each worker starts its own llama-server and shuts it down by PID on exit; nothing here
# kills llama-server processes that belong to other jobs on this shared GPU host.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_ROOT="$EXP_DIR/v3_plan_a"
PY=/home/shangguanrz/miniconda3/envs/deepgen/bin/python
QWEN_PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
BASE_PORT=18791
K=3
MIN_FREE_GIB=30
MAX_WAIT_MIN=90

mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/records/test" "$OUT_ROOT/records/val" "$OUT_ROOT/records/train"
RUN_LOG="$EXP_DIR/logs/run_v3_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$RUN_LOG") 2>&1

free_gib () {
  "$QWEN_PY" -c 'import torch;print(round(torch.cuda.mem_get_info()[0]/1024**3,1))' 2>/dev/null | tail -1
}

echo "=== Hi4D v3 rewrite started $(date) ==="
echo "out root: $OUT_ROOT"

WAITED=0
while :; do
  FREE=$(free_gib)
  FREE=${FREE:-0}
  echo "GPU free: ${FREE} GiB (need ${MIN_FREE_GIB})"
  if awk "BEGIN{exit !($FREE >= $MIN_FREE_GIB)}"; then break; fi
  if [ "$WAITED" -ge "$((MAX_WAIT_MIN*60))" ]; then
    echo "ABORT: GPU still only ${FREE} GiB free after ${MAX_WAIT_MIN} min"; exit 3
  fi
  echo "waiting 120s for VRAM..."; sleep 120; WAITED=$((WAITED+120))
done

for PASS in 1 2 3; do
  if [ "$PASS" -gt 1 ]; then
    HAVE=$(find "$OUT_ROOT/records" -name '*.json' | wc -l)
    if [ "$HAVE" -ge 6600 ]; then break; fi
    echo ""
    echo "-------- gap-fill pass $PASS: $HAVE/6600 records present, re-running pending : $(date) --------"
  fi
  for SPLIT in test val train; do
    echo ""
    echo "-------- SPLIT $SPLIT : $K workers on ports $BASE_PORT..$((BASE_PORT+K-1)) : $(date) --------"
    PIDS=()
    for (( i=0; i<K; i++ )); do
      PORT=$((BASE_PORT+i))
      "$PY" -u "$SCRIPT_DIR/pe_rewrite_hi4d_q4_v2.py" run \
        --split "$SPLIT" --shard-index "$i" --shard-count "$K" --port "$PORT" \
        --exp-dir "$OUT_ROOT" > "$OUT_ROOT/logs/${SPLIT}_shard${i}_pass${PASS}.log" 2>&1 &
      PIDS+=($!)
      echo "  worker $i pid ${PIDS[-1]} port $PORT log $OUT_ROOT/logs/${SPLIT}_shard${i}_pass${PASS}.log"
    done
    for pid in "${PIDS[@]}"; do wait "$pid"; done
    echo "  all workers for $SPLIT finished $(date)"
    "$PY" "$SCRIPT_DIR/pe_rewrite_hi4d_q4_v2.py" assemble --split "$SPLIT" --exp-dir "$OUT_ROOT"
    echo "  records so far: $(find "$OUT_ROOT/records" -name '*.json' | wc -l)"
  done
done

echo ""
echo "-------- final global assemble --------"
"$PY" "$SCRIPT_DIR/pe_rewrite_hi4d_q4_v2.py" assemble --exp-dir "$OUT_ROOT"

echo ""
echo "-------- gate: text vs fed skeleton identity (must be 0 hard failures) --------"
"$PY" "$SCRIPT_DIR/audit_person_order_gate.py" --exp-dir "$OUT_ROOT" \
  --out gate_v3; GATE=$?
echo "GATE_EXIT=$GATE"

echo ""
echo "-------- contamination scan on the v3 bank --------"
"$PY" "$SCRIPT_DIR/audit_contamination_20261028.py" --exp-dir "$OUT_ROOT" \
  --out contamination_v3 | tail -30

echo ""
echo "=== v3 run finished $(date) ; gate exit $GATE ==="
