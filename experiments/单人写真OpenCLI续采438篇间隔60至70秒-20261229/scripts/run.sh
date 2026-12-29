#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ "$1" == run || "$1" == continue-87 ]]; then
    set -a
    source /data/shangguanrz/xiaohongshu/runtime.env
    set +a
    export PATH="$(dirname "$XHS_NODE"):$PATH"
fi
exec python3 -Bu scripts/resume.py "$@"
