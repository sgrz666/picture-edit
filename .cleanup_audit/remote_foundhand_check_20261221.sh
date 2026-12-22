#!/usr/bin/env bash
# 只读：确认 FoundHand-10M extracted 与压缩包的关系
set -uo pipefail
B=/data/shangguanrz/datasets/hand/FoundHand-10M
echo "=== extracted 顶层 ==="
ls -la "$B/extracted/" 2>/dev/null | head -30
echo
echo "=== extracted 二级（逐项 du） ==="
du -sm "$B/extracted"/* 2>/dev/null | sort -rn | head -25
echo
echo "=== 压缩包内容前 5 项（抽样 arctic） ==="
tar -tzf "$B/arctic.tar.gz" 2>/dev/null | head -5
echo
echo "=== FoundHand10M.tar.gz 内容前 5 项 ==="
tar -tzf "$B/FoundHand10M.tar.gz" 2>/dev/null | head -5
