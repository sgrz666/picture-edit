#!/usr/bin/env bash
# 远端 data 盘清理执行器（批次 A + 批次 B）
# 独立于 ssh 连接运行（nohup），结果写入 /tmp/cleanup_result_20261221.txt
set -uo pipefail
SCRIPT=/tmp/remote_cleanup_20261221.sh
OUT=/tmp/cleanup_result_20261221.txt
: > "$OUT"

{
echo "=== 清理执行开始 $(date -Is) ==="
echo "批次 A: 45 项早期/冗余产物 (595,000 MB)"
echo "批次 B: HIA 四个旧版本 + GigaHands 原始归档 (1,226,795 MB)"
echo "用户 2026-12-21 明确授权；批次 B 内含图片/视频负载，用户已知情选定"
echo
} >> "$OUT"

for m in /tmp/manifest_batchA_20261221.tsv /tmp/manifest_batchB_20261221.tsv; do
  [ -f "$m" ] || { echo "MISSING MANIFEST $m" >> "$OUT"; continue; }
  echo "########## $m" >> "$OUT"
  bash "$SCRIPT" --manifest "$m" --execute >> "$OUT" 2>&1
  echo "########## $m 退出码 $?" >> "$OUT"
done

echo
echo "=== 清理执行结束 $(date -Is) ===" >> "$OUT"
df -h /data >> "$OUT" 2>&1
echo "ALL_DONE" >> "$OUT"
