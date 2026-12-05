#!/bin/bash
set -u
echo '=== processes'
ps -eo pid,ppid,etime,args | grep -E '[r]un_v3|[p]e_rewrite_hi4d' | cut -c1-120
echo '=== the runner script on disk'
for cand in /tmp/run_v3_plan_a.sh /tmp/run_v3.sh \
            /home/shangguanrz/project/pic-edit/scripts/run_v3_plan_a.sh; do
  if [ -f "$cand" ]; then
    echo "FOUND $cand  sha1=$(sha1sum "$cand" | cut -c1-12)  lines=$(wc -l < "$cand")"
  else
    echo "absent $cand"
  fi
done
echo '=== which file does the running bash actually have open'
for pid in $(ps -eo pid,args | awk '/[r]un_v3_plan_a.sh/{print $1}'); do
  echo "pid=$pid cwd=$(readlink /proc/$pid/cwd 2>/dev/null) cmd=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)"
  ls -l /proc/$pid/fd 2>/dev/null | grep -v 'socket\|pipe\|/dev/' | head -6
done
echo '=== tail of the live copy (if in /tmp)'
[ -f /tmp/run_v3_plan_a.sh ] && tail -16 /tmp/run_v3_plan_a.sh
