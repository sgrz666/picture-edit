#!/usr/bin/env bash
# 清理后验收：确认锁定产物仍在、已删对象确实消失
set -uo pipefail
echo "===== 1. 必须保留的产物（应全部 PRESENT） ====="
KEEP=(
"/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v7-singlepair-overfit-20261117-v1/initialization/bilibili20k-v7-dual192new.pt"
"/data/shangguanrz/pic-edit-experiments/one/bilibili-single-spatial-train-20261108-ungated-v1/stages/S3/checkpoints/update_00020000_f51df6cd2ace4a97b06ab037bd03b939.pt"
"/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v7-source-preservation-20261121-v1/output/training/checkpoints/update_00000192_19203500495047c59007c90e347049af.pt"
"/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-v1/initialization/v7.pt"
"/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-90min/checkpoints/final.pt"
"/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-4ep-20261206/output/native-v8-foundhand-hand.pt"
"/data/shangguanrz/pic-edit-models/Qwen-Image-2.1"
"/data/shangguanrz/models/SDpose/SDPose-Wholebody"
"/data/shangguanrz/models/SDpose/SDPose-OOD"
"/data/shangguanrz/models/rl/SpatialReward-8B"
"/data/shangguanrz/models/rl/RationalRewards-8B-Edit"
"/data/shangguanrz/models/Kandinsky-ImageSR-2.0"
"/data/shangguanrz/models/FoundHand"
"/data/shangguanrz/models/meta/sapiens2-pose-5b"
"/data/shangguanrz/models/dinov2-giant/model.safetensors"
"/data/shangguanrz/datasets/hand/FoundHand-10M/extracted"
"/data/shangguanrz/pic-edit-datasets-test/Hi4D-origin"
"/data/shangguanrz/datasets/HBW"
"/data/shangguanrz/projectsss/speakgenerate"
"/data/shangguanrz/xiaohongshu"
"/data/shangguanrz/bili_vertical_dance_20261103"
)
for p in "${KEEP[@]}"; do
  if [ -e "$p" ]; then printf 'PRESENT  %s\n' "$p"; else printf '!! MISSING !!  %s\n' "$p"; fi
done

echo
echo "===== 2. 确认已删对象消失（应全部 ABSENT） ====="
GONE=(
"/data/shangguanrz/models/Qwen-Image-Edit-20B"
"/data/shangguanrz/models/dinov2-giant/pytorch_model.bin"
"/data/shangguanrz/Internet_Data/picture_edit_webdata_20261106_191503.tar"
"/data/shangguanrz/datasets/hand/FoundHand-10M/FoundHand10M.tar.gz"
"/data/shangguanrz/datasets/hand/FoundHand-10M/arctic.tar.gz"
"/data/shangguanrz/.cache"
"/data/shangguanrz/LoRA/pip-cache"
"/data/shangguanrz/pic-edit-experiments/one/bilibili-single-spatial-train-20261107-v1/frozen_qwen"
"/data/shangguanrz/pic-edit-experiments/one/bilibili-single-spatial-train-20211107-v1/native/pairs"
"/data/shangguanrz/LoRA/experiments/bilibili-dwpose-edit-lora/cache"
"/data/shangguanrz/LoRA/experiments/hand-prior-lora-foundhand10M/output/foundhand-expanded-20261205T171857Z"
"/data/shangguanrz/nihaochen/iper1024"
"/data/shangguanrz/pic-edit-experiments/contact-hand-adapter-v3-interhand-20261128T075900Z/output/s0-enhanced-step100.pt"
"/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-90min/checkpoints/step_0020.pt"
"/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-v1/initialization/v6.pt"
"/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v7-source-preservation-20261121-v1/output/training/checkpoints/update_00000192_c7faeba176864c92b87f25c492a61275.pt"
"/data/shangguanrz/models/home-models/bfs/bfs_head_swap_v1_ltx2_ic_lora_5000.safetensors"
"/data/shangguanrz/code-snapshots/native-full-v7-20261117T112800Z"
"/data/shangguanrz/pic-edit-datasets-test/HIA_native_v5_20261029"
"/data/shangguanrz/pic-edit-datasets-test/HIA_geometry_v1_20261029"
"/data/shangguanrz/pic-edit-datasets-test/HIA_geometry_sapiens2_refined_v1"
"/data/shangguanrz/pic-edit-datasets-test/HIA-RAW"
"/data/shangguanrz/datasets/hand/GigaHands/multiview_rgb_vids"
)
for p in "${GONE[@]}"; do
  if [ -e "$p" ]; then printf '!! STILL THERE !!  %s\n' "$p"; else printf 'ABSENT   %s\n' "$p"; fi
done

echo
echo "===== 3. 磁盘 ====="
df -h /data
