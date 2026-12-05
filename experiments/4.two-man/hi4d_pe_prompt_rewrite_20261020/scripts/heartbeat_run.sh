#!/bin/bash
# Stall detector for the v3 rewrite run. The audit trail claims this exists, so it must exist.
#
# Every 5 minutes while rewrite workers are alive, look at the newest train record: if nothing has
# been written for 15 minutes, log STALL_SUSPECT with the worker count so a hung run leaves evidence
# instead of silence. Exits (and logs) once the workers are gone, i.e. when stage1 takes over.
set -u
V3='/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020/v3_plan_a'
LOG="$V3/logs/finisher.log"
STALE_SECS=900
warned=0

echo "=== heartbeat start $(date -u +%FT%TZ)" >> "$LOG"
while ps -eo args | grep -q '[p]e_rewrite_hi4d'; do
  newest=$(find "$V3/records/train" -name '*.json' -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  now=$(date +%s)
  if [ -n "$newest" ]; then
    age=$(( now - newest ))
    if [ "$age" -gt "$STALE_SECS" ]; then
      if [ "$warned" -eq 0 ]; then
        echo "STALL_SUSPECT $(date -u +%FT%TZ) last_train_record_age=${age}s workers=$(ps -eo args | grep -c '[p]e_rewrite_hi4d') train=$(ls "$V3/records/train" | wc -l)" >> "$LOG"
        warned=1
      fi
    else
      warned=0
    fi
  fi
  sleep 300
done
echo "=== heartbeat end (workers gone) $(date -u +%FT%TZ) train=$(ls "$V3/records/train" | wc -l)" >> "$LOG"
