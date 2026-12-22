#!/usr/bin/env bash
# 终止本次审计遗留的 find 进程（仅匹配本脚本使用的 -printf 形式），避免持续占用共享盘
set -uo pipefail
pkill -f "find /data/shangguanrz -xdev -type f -printf" 2>/dev/null && echo "killed global-index find"
pkill -f "find /data/shangguanrz/models /data/shangguanrz/nihaochen" 2>/dev/null && echo "killed mirror-index find"
sleep 1
echo "剩余相关进程:"
pgrep -af "find /data/shangguanrz" | head -5 || echo "(无)"
