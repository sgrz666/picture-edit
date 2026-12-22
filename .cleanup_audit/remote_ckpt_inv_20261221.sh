#!/usr/bin/env bash
# 只读：统计指定目录下 checkpoint 目录的数量与体积
set -uo pipefail
for d in "$@"; do
  echo "########## $d"
  for sub in "$d"/*/; do
    [ -d "$sub" ] || continue
    n=$(find "$sub" -maxdepth 3 \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' \) 2>/dev/null | wc -l)
    sz=$(du -sm "$sub" 2>/dev/null | cut -f1)
    printf '%8s MB  files=%-6s %s\n' "$sz" "$n" "$sub"
  done
  echo
done
