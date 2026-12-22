#!/usr/bin/env bash
# 只读磁盘审计：统计 /data/shangguanrz 一级目录占用 + 大文件清单
# 不做任何删除/移动。所有输出写入 /tmp/disk_audit_20261221/
set -uo pipefail

ROOT=/data/shangguanrz
OUT=/tmp/disk_audit_20261221
mkdir -p "$OUT"

# 1) 一级目录占用（并行，逐个目录即时落盘，便于中途查看）
echo "START du_top $(date +%T)" > "$OUT/progress.log"
cd "$ROOT" || exit 1
ls -1A | xargs -P 12 -I{} sh -c 'du -sm "{}" 2>/dev/null | cut -f1 | tr -d "\n"; echo " {}"' >> "$OUT/du_top.txt"
echo "DONE du_top $(date +%T)" >> "$OUT/progress.log"

# 2) 大权重文件（>300MB）
echo "START big_weights $(date +%T)" >> "$OUT/progress.log"
find "$ROOT" -maxdepth 6 -type f \
  \( -name '*.pt' -o -name '*.safetensors' -o -name '*.ckpt' -o -name '*.bin' -o -name '*.pth' \) \
  -size +300M -printf '%s\t%TY-%Tm-%Td\t%p\n' 2>/dev/null | sort -rn > "$OUT/big_weights.txt"
echo "DONE big_weights $(date +%T)" >> "$OUT/progress.log"

# 3) 其他大文件（>1GB，非权重类型：tar/zip/npy/视频等）
echo "START big_other $(date +%T)" >> "$OUT/progress.log"
find "$ROOT" -maxdepth 6 -type f \
  \( -name '*.tar' -o -name '*.tar.gz' -o -name '*.zip' -o -name '*.npy' -o -name '*.npz' \
     -o -name '*.mp4' -o -name '*.avi' -o -name '*.mov' -o -name '*.mkv' -o -name '*.webm' \
     -o -name '*.pth' -o -name '*.gguf' -o -name '*.parquet' -o -name '*.arrow' \) \
  -size +1G -printf '%s\t%TY-%Tm-%Td\t%p\n' 2>/dev/null | sort -rn > "$OUT/big_other.txt"
echo "DONE big_other $(date +%T)" >> "$OUT/progress.log"

echo "ALL DONE $(date +%T)" >> "$OUT/progress.log"
