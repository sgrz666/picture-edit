#!/usr/bin/env bash
# 远端 data 盘清理执行脚本（唯一性检查改为有界镜像扫描）
#   用法: bash cleanup.sh --manifest <file>            # DRY RUN（默认）
#         bash cleanup.sh --manifest <file> --execute  # 真删
# 安全约束:
#   - 默认 dry-run，不做任何删除
#   - 扩展名黑名单（图片/视频）一律跳过并报告，遵守"图片/视频永不删移"
#   - 每个文件目标做「文件名+尺寸」唯一性检查：
#       * 同目录内是否有同尺寸同名兄弟
#       * 镜像根目录（权重常驻地）内是否有同尺寸同名副本
#     两者都没有 → 标记 UNIQUE 并在 --execute 时跳过
#   - 清单写入 /data/shangguanrz/.cleanup_log_<时间戳>.txt
set -uo pipefail

EXEC=0
MANIFEST=""
while [ $# -gt 0 ]; do
  case "$1" in
    --manifest) MANIFEST="$2"; shift 2;;
    --execute)  EXEC=1; shift;;
    *) echo "unknown arg: $1"; exit 2;;
  esac
done
[ -n "$MANIFEST" ] || { echo "need --manifest"; exit 2; }
[ -f "$MANIFEST" ] || { echo "manifest not found: $MANIFEST"; exit 2; }

# 镜像根：权重副本常驻地（刻意不含 datasets/hand —— 该树有数百万已解包图片，扫它会打满共享盘）
MIRRORS="/data/shangguanrz/models /data/shangguanrz/nihaochen /home/shangguanrz/models /data/shangguanrz/pic-edit-models"
IDX=/tmp/mirror_name_size.txt
if [ ! -s "$IDX" ]; then
  echo "扫描镜像根目录（一次）..."
  find $MIRRORS -xdev -type f -printf '%f|%s\n' 2>/dev/null > "$IDX"
  echo "镜像索引行数: $(wc -l < "$IDX")"
fi

TS=$(date +%Y%m%d_%H%M%S)
LOG=/data/shangguanrz/.cleanup_log_${TS}.txt
BLOCKED_RE='\.(jpg|jpeg|png|gif|bmp|webp|tif|tiff|mp4|avi|mov|mkv|webm|flv|wmv|m4v)$'
TOTAL_MB=0; BLOCKED=0; SKIPPED=0; UNIQUE=0; DONE_N=0; FAILN=0

{
echo "=== data 盘清理 $( [ "$EXEC" -eq 1 ] && echo '[EXECUTE]' || echo '[DRY-RUN]' )  $(date -Is) ==="
echo "manifest: $MANIFEST"
echo
} >> "$LOG"

echo "日志: $LOG"
printf '%-9s %-16s %s\n' SIZE_MB STATUS PATH
echo "-------------------------------------------------------------------------"

while IFS= read -r raw; do
  case "$raw" in ''|'#'*) continue;; esac
  path="${raw%%$'\t'*}"
  note="${raw#*$'\t'}"; [ "$note" = "$raw" ] && note=""
  path="$(printf '%s' "$path" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's#/*$##')"

  if [ ! -e "$path" ]; then
    printf '%-9s %-16s %s\n' "-" "MISSING" "$path"; echo "MISSING  $path" >> "$LOG"; SKIPPED=$((SKIPPED+1)); continue
  fi
  if printf '%s' "$path" | grep -qiE "$BLOCKED_RE"; then
    printf '%-9s %-16s %s\n' "-" "BLOCKED" "$path"; echo "BLOCKED(图片/视频红线)  $path" >> "$LOG"; BLOCKED=$((BLOCKED+1)); continue
  fi

  if [ -f "$path" ]; then
    sz=$(( $(stat -c %s "$path") / 1048576 ))
    bn=$(basename "$path"); bs=$(stat -c %s "$path")
    pdir=$(dirname "$path")
    n=$(grep -c -F -x "${bn}|${bs}" "$IDX" 2>/dev/null; true)
    n=${n:-0}
    sib=$(find "$pdir" -maxdepth 1 -type f -name "$bn" -size "${bs}c" ! -path "$path" 2>/dev/null | head -1)
    if [ -n "$sib" ]; then n=$((n+1)); fi
  else
    sz=$(du -sm "$path" 2>/dev/null | cut -f1); n=0
  fi

  status="DRYRUN"
  if [ "$EXEC" -eq 1 ]; then
    if [ -f "$path" ] && [ "$n" -eq 0 ]; then
      status="UNIQUE(skipped)"; UNIQUE=$((UNIQUE+1))
    else
      if rm -rf -- "$path" 2>/dev/null; then status="DELETED"; DONE_N=$((DONE_N+1)); else status="FAIL"; FAILN=$((FAILN+1)); fi
    fi
  fi

  printf '%-9s %-16s %s\n' "$sz" "$status" "$path"
  echo "$status  ${sz}MB  $path  ${note:+[$note]}" >> "$LOG"
  TOTAL_MB=$((TOTAL_MB + sz))
done < "$MANIFEST"

echo "-------------------------------------------------------------------------"
echo "合计 ${TOTAL_MB} MB (=$((TOTAL_MB/1024)) GB)   DELETED=${DONE_N}  UNIQUE跳过=${UNIQUE}  BLOCKED=${BLOCKED}  MISSING=${SKIPPED}  FAIL=${FAILN}"
{ echo; echo "TOTAL_MB=$TOTAL_MB DELETED=$DONE_N UNIQUE=$UNIQUE BLOCKED=$BLOCKED MISSING=$SKIPPED FAIL=$FAILN"; } >> "$LOG"
echo "日志: $LOG"
