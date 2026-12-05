#!/usr/bin/env bash
# Launch the re-audit chain detached, with absolute paths (no inline quoting games).
set -uo pipefail
E="/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020"
cd "$E" || exit 1
mkdir -p logs
setsid nohup "$E/scripts/run_reaudit_v2.sh" >> "$E/logs/reaudit_v2.log" 2>&1 < /dev/null &
sleep 6
echo "launched; pgrep=$(pgrep -cf audit_prompt_geometry.py)"
tail -3 "$E/logs/reaudit_v2.log" 2>&1 || true
