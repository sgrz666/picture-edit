#!/bin/bash
# Second-stage watchdog: waits for finish_v3.sh (purge + gate) to exit, then collects the remaining
# evidence into one machine-readable verdict, so the next session does not have to re-derive it.
#
# Deliberately launched as a NEW process instead of editing finish_v3.sh in place: bash reads a
# script lazily, so rewriting the file a running interpreter still holds open can corrupt it.
set -u
ROOT=/home/shangguanrz/project/pic-edit
D="$ROOT/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020"
V3="$D/v3_plan_a"
LOG="$V3/logs/finisher.log"
PY="$HOME/nihaochen/envs/qwen21/bin/python"
[ -x "$PY" ] || PY=python3

echo "=== stage2 start $(date -u +%FT%TZ)" >> "$LOG"
while ps -eo cmd | grep -q '[f]v.sh'; do
  sleep 120
done
# give the first stage a moment to flush its final lines
sleep 5
echo "=== stage2: finisher exited $(date -u +%FT%TZ)" >> "$LOG"

cd "$ROOT" || exit 1

"$PY" "$D/scripts/audit_contamination_20261028.py" --exp-dir "$V3" \
  --out contamination_v3_purged >> "$LOG" 2>&1
CONTAM_EXIT=$?
echo "CONTAM_EXIT=$CONTAM_EXIT" >> "$LOG"

"$PY" "$D/scripts/build_v3_pilot.py" >> "$LOG" 2>&1
PILOT_READY_EXIT=$?
echo "PILOT_READY_EXIT=$PILOT_READY_EXIT" >> "$LOG"

"$PY" "$D/scripts/write_final_verdict.py" "$V3" >> "$LOG" 2>&1
echo "=== stage2 done $(date -u +%FT%TZ)" >> "$LOG"
