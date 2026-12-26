#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
set -a
source /data/shangguanrz/xiaohongshu/runtime.env
set +a
export PATH="$(dirname "$XHS_NODE"):$PATH"
exec python3 -Bu scripts/slow.py "$@"
