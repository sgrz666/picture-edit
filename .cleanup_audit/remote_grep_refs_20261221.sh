#!/usr/bin/env bash
# 只读：检查候选路径是否仍被代码/文档引用
set -uo pipefail
CODE=/home/shangguanrz/project/pic-edit
PATTERNS=(
  'Qwen-Image-Edit-20B'
  'SDPose-Body'
  'dinov2-giant'
  'sapiens2'
  'iper1024'
  'Qwen-Image-2.1-PE-I2I'
  'home-models/bfs'
  'Kandinsky-ImageSR'
  'FoundHand'
)
for p in "${PATTERNS[@]}"; do
  echo "===== PATTERN: $p"
  grep -rIl --exclude-dir=.git --exclude-dir=__pycache__ \
    --exclude='*.pt' --exclude='*.safetensors' --exclude='*.png' --exclude='*.jpg' \
    "$p" "$CODE" 2>/dev/null | head -12
  echo
done
