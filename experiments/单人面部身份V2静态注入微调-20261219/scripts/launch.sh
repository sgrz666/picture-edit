#!/usr/bin/env bash
# Run a verified source snapshot. All logs, checkpoints and images are new.
set -euo pipefail
set -C
ROOT=$(realpath "$1")
GPU=${2:?provide an available GPU number}
TAG=${3:?provide a unique run name}
case "$TAG" in *[!a-zA-Z0-9_-]*|'') echo "Invalid run tag" >&2; exit 2;; esac
P="$HOME/nihaochen/envs/qwen21/bin/python"
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES="$GPU"
export MKL_NUM_THREADS=3 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
test -s "$ROOT/gate.json"
test -s "$ROOT/audit.json"
test ! -e "$ROOT/$TAG"
opts=()
if [[ -n "${4:-}" ]]; then
    opts+=(--resume "$(realpath "$4")")
fi
mkdir -p "$ROOT/logs"
"$P" -m py_compile assets.py engine.py evaluate.py gate.py pose.py review.py train.py
exec 9>"$ROOT/logs/$TAG.lock"
flock -n 9
nohup setsid "$P" -u train.py "$ROOT" "$ROOT/$TAG" "${opts[@]}" \
    </dev/null >"$ROOT/logs/$TAG.log" 2>&1 &
pid=$!
echo "$pid" >"$ROOT/logs/$TAG.pid"
echo "PID=$pid  log=$ROOT/logs/$TAG.log"
