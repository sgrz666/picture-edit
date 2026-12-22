#!/usr/bin/env bash
# 只读：细分指定目录的二级占用
set -uo pipefail
OUT=/tmp/disk_audit_20261221
mkdir -p "$OUT"
for p in "$@"; do
  echo "### $p"
  du -sm "$p"/* "$p"/.[!.]* 2>/dev/null | sort -rn | head -30
  echo
done
