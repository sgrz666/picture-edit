#!/usr/bin/env bash
# 只读：抽样验证 tar.gz 内的每个条目是否都已在 extracted/ 中存在
set -uo pipefail
B=/data/shangguanrz/datasets/hand/FoundHand-10M
E="$B/extracted"
for t in signlanguage EpicKitchenVisor AssemblyHands; do
  f="$B/$t.tar.gz"
  [ -f "$f" ] || { echo "$t: NO TAR"; continue; }
  total=0; miss=0
  while IFS= read -r entry; do
    [ -z "$entry" ] && continue
    case "$entry" in */) continue;; esac
    total=$((total+1))
    if [ ! -e "$E/$entry" ]; then
      miss=$((miss+1))
      if [ $miss -le 3 ]; then echo "  MISSING: $E/$entry"; fi
    fi
    [ $total -ge 4000 ] && break
  done < <(tar -tzf "$f" 2>/dev/null)
  echo "$t: 检查 ${total} 个条目, 缺失 $miss"
  echo
done
