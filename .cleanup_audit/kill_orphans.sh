#!/usr/bin/env bash
# 清理 xiaohongshu 爬虫孤儿 worker(复核身份后 kill)
set -uo pipefail
PIDS="1952108 1952111 1952112 1952113 1952114 1952115 1952116 1952117"
echo '=== 复核身份 ==='
for p in $PIDS; do
  if [ -d /proc/$p ]; then
    printf '%s: %s\n' "$p" "$(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-90)"
  else
    echo "$p: already gone"
  fi
done
echo '=== kill ==='
for p in $PIDS; do [ -d /proc/$p ] && kill $p 2>/dev/null; done
sleep 3
LEFT=0
for p in $PIDS; do
  if [ -d /proc/$p ]; then
    kill -9 $p 2>/dev/null
    LEFT=$((LEFT+1))
  fi
done
sleep 2
echo "=== 终态 ==="
ALIVE=0
for p in $PIDS; do [ -d /proc/$p ] && { ALIVE=$((ALIVE+1)); echo "still alive: $p"; }; done
echo "survivors: $ALIVE (killed9: $LEFT)"
echo '=== 内存释放 ==='
free -g | head -2
echo '=== 驱动情况(只读) ==='
cat /proc/driver/nvidia/version 2>/dev/null | head -2
dpkg -l 2>/dev/null | grep -E 'nvidia-driver|nvidia-dkms' | head -4
uptime
