#!/bin/bash
# Waits for the v3 rewrite run to exit, then purges the text defects and re-runs both gates.
# Detached with setsid so an ssh drop cannot kill it. Everything is appended to finisher.log.
set -u
ROOT=/home/shangguanrz/project/pic-edit
D="$ROOT/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020"
V3="$D/v3_plan_a"
LOG="$V3/logs/finisher.log"
PY="$HOME/nihaochen/envs/qwen21/bin/python"
[ -x "$PY" ] || PY=python3

echo "=== finisher start $(date -u +%FT%TZ) ===" >> "$LOG"
while ps -eo cmd | grep -q '[p]e_rewrite_hi4d' || ps -eo cmd | grep -q '[r]un_v3_plan_a'; do
  sleep 120
done
N=$(ls "$V3"/records/*/*.json 2>/dev/null | wc -l)
echo "runner gone $(date -u +%FT%TZ), records on disk: $N" >> "$LOG"

cd "$ROOT" || exit 1
"$PY" "$D/scripts/purge_v3_text_defects.py" --exp-dir "$V3" --apply >> "$LOG" 2>&1
PURGE_EXIT=$?
echo "PURGE_EXIT=$PURGE_EXIT" >> "$LOG"
if [ "$PURGE_EXIT" -ne 0 ]; then
  echo "stopping: purge refused" >> "$LOG"
  exit "$PURGE_EXIT"
fi

"$PY" "$D/scripts/audit_person_order_gate.py" --exp-dir "$V3" \
  --out report/gate_v3_purged >> "$LOG" 2>&1
echo "GATE_EXIT=$?" >> "$LOG"
echo "=== finisher done $(date -u +%FT%TZ) ===" >> "$LOG"
