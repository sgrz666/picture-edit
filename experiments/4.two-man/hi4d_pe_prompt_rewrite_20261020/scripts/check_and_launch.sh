#!/bin/bash
set -u
ROOT=/home/shangguanrz/project/pic-edit
D="$ROOT/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020"
PY="$HOME/nihaochen/envs/qwen21/bin/python"
[ -x "$PY" ] || PY=python3

tr -d '\r' < /tmp/vpc.py > /tmp/vpc_u.py
echo "--- verification of the purged COPY (nothing here touches the real bank)"
"$PY" /tmp/vpc_u.py /tmp/v3_purge_test "$D"

if ps -eo cmd | grep -q '[f]v.sh'; then
  echo "finisher already running"
else
  tr -d '\r' < /tmp/finish_v3.sh > /tmp/fv.sh
  setsid nohup bash /tmp/fv.sh >/dev/null 2>&1 < /dev/null &
  sleep 3
  echo "finisher launched:"
  ps -eo pid,cmd | grep '[f]v.sh' | head -2
fi
echo "--- live run state"
echo "records: $(ls "$D"/v3_plan_a/records/*/*.json 2>/dev/null | wc -l)"
for s in test val train; do echo "  $s: $(ls "$D"/v3_plan_a/records/$s 2>/dev/null | wc -l)"; done
ps -eo cmd | grep -c '[p]e_rewrite_hi4d'
