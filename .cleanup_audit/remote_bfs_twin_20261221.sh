#!/usr/bin/env bash
# 紧急核实：根盘 /home/shangguanrz/models/bfs 是否持有 data 盘 home-models/bfs 待删文件的同名同尺寸副本
set -uo pipefail
D=/data/shangguanrz/models/home-models/bfs
H=/home/shangguanrz/models/bfs
FILES=(
bfs_head_v1.1_optional_flux-klein_4b
bfs_head_swap_v1_ltx2_ic_lora_5000
bfs_head_swap_v1_ltx2_ic_lora_6000
bfs_head_swap_v1_ltx2_ic_lora_12000_train_3
bfs_head_swap_v1.1_krea2
bfs_body_swap_v1_krea2
bfs_head_v1_flux-klein_4b
bfs_head_v1_flux-klein_9b_step3500_rank128
bfs_head_v1_flux-klein_9b_step3750_rank64
)
for f in "${FILES[@]}"; do
  a=$(stat -c %s "$D/$f.safetensors" 2>/dev/null || echo "GONE")
  b=$(stat -c %s "$H/$f.safetensors" 2>/dev/null || echo "MISSING")
  if [ "$a" = "GONE" ]; then st="DATA_GONE"
  elif [ "$b" = "MISSING" ]; then st="!!NO_HOME_COPY!!"
  elif [ "$a" = "$b" ]; then st="TWIN_OK"
  else st="!!SIZE_DIFF!!"; fi
  printf '%-22s data=%-12s home=%-12s %s\n' "$f" "$a" "$b" "$st"
done
echo
echo "=== 根盘 bfs 目录实际内容 ==="
ls -la "$H" 2>/dev/null | head -30
