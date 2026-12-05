#!/usr/bin/env bash
set -euo pipefail
HIA_REPO=/home/shangguanrz/project/pic-edit
HIA_PY="$HIA_REPO/add/envs/smplestx_bw/bin/python"
HIA_SCRIPTS="$HIA_REPO/experiments/6.qwen-controlnet union/hia_geometry_training_20261029/scripts"
HIA_ROOT=/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029
cd "$HIA_REPO"
git log -1 --oneline
"$HIA_PY" -m py_compile "$HIA_SCRIPTS/hia_geometry.py" "$HIA_SCRIPTS/hia_status.py" "$HIA_SCRIPTS/run_hia_pipeline.py"
mkdir -p "$HIA_ROOT/logs"
HIA_LOG=$(mktemp "$HIA_ROOT/logs/launch_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")
nohup "$HIA_PY" -u "$HIA_SCRIPTS/run_hia_pipeline.py" --data-preflight >"$HIA_LOG" 2>&1 </dev/null &
HIA_PID=$!
printf 'pipeline_pid=%s\nlaunch_log=%s\n' "$HIA_PID" "$HIA_LOG"
