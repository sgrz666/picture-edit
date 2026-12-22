#!/usr/bin/env bash
# 只读：精确测量候选删除对象体积/文件数/时间范围
set -uo pipefail
CAND=(
"/data/shangguanrz/models/Qwen-Image-Edit-20B"
"/data/shangguanrz/models/dinov2-giant/pytorch_model.bin"
"/data/shangguanrz/models/SDpose/SDPose-Body"
"/data/shangguanrz/models/home-models/bfs/bfs_head_v1.1_optional_flux-klein_4b.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_swap_v1_ltx2_ic_lora_6000.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_swap_v1_ltx2_ic_lora_5000.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_swap_v1_ltx2_ic_lora_12000_train_3.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_swap_v1.1_krea2.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_body_swap_v1_krea2.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_v1_flux-klein_9b_step3500_rank128.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_v1_flux-klein_4b.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_v1_flux-klein_9b_step3750_rank64.safetensors"
"/data/shangguanrz/models/home-models/bfs/bfs_head_v5_2511_merged_version_rank_32_fp32.safetensors"
"/data/shangguanrz/Internet_Data/picture_edit_webdata_20261106_191503.tar"
"/data/shangguanrz/LoRA/pip-cache"
"/data/shangguanrz/.cache"
"/data/shangguanrz/pic-edit-experiments/one/bilibili-single-spatial-train-20261107-v1/frozen_qwen"
"/data/shangguanrz/pic-edit-experiments/one/bilibili-single-spatial-train-20261107-v1/native/pairs"
"/data/shangguanrz/LoRA/experiments/bilibili-dwpose-edit-lora/cache"
"/data/shangguanrz/LoRA/experiments/hand-prior-lora-foundhand10M/output/foundhand-expanded-20261205T171857Z"
"/data/shangguanrz/LoRA/experiments/hand-prior-lora-foundhand10M/output/foundhand-l1-all-20261205T124826Z"
"/data/shangguanrz/nihaochen/iper1024"
"/data/shangguanrz/pic-edit-experiments/contact-hand-adapter-v3-interhand-20261128T075900Z/output"
"/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-90min/checkpoints"
"/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-v1/initialization"
"/data/shangguanrz/code-snapshots/native-full-v7-20261117T112800Z"
"/data/shangguanrz/code-snapshots/native-full-v7-final-20261117T113622Z"
"/data/shangguanrz/tmp"
)
printf '%-10s %-8s %-12s %s\n' SIZE_MB FILES NEWEST PATH
TOTAL=0
for p in "${CAND[@]}"; do
  if [ ! -e "$p" ]; then printf '%-10s %-8s %-12s %s\n' "-" "-" "-" "$p [MISSING]"; continue; fi
  if [ -f "$p" ]; then
    sz=$(( $(stat -c %s "$p") / 1048576 )); n=1
  else
    sz=$(du -sm "$p" 2>/dev/null | cut -f1); n=$(find "$p" -type f 2>/dev/null | wc -l)
  fi
  newest=$(find "$p" -type f -printf '%TY-%Tm-%Td\n' 2>/dev/null | sort -r | head -1)
  printf '%-10s %-8s %-12s %s\n' "$sz" "$n" "$newest" "$p"
  TOTAL=$((TOTAL + sz))
done
echo "---- TOTAL_MB=$TOTAL  (=$((TOTAL/1024)) GB)"
