#!/usr/bin/env bash
# Run one isolated shard of the single-person SDPose-guided SMPL-X geometry pipeline.
# Usage: run_geo_shard.sh <shard_index> <cuda_device>
set -euo pipefail

SHARD="$1"
GPU="$2"
W="/data/shangguanrz/小红书新下载批次全流程处理_20261231/output/staged_single"
S="${W}/geo_work/s${SHARD}"
PY_D="/home/shangguanrz/miniconda3/envs/deepgen/bin/python"
PY_S="/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"
REPO="/home/shangguanrz/project/pic-edit"

export CUDA_HOME="/home/shangguanrz/nihaochen/envs/qwen21"
export PATH="${CUDA_HOME}/bin:${PATH}"
export PYTHONPATH="/data/shangguanrz/models/SDpose/SDPose-OOD:${REPO}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONDONTWRITEBYTECODE=1

LOG="${S}/run.log"
exec >> "${LOG}" 2>&1
echo "[$(date '+%F %T')] === shard ${SHARD} gpu ${GPU} START ==="

echo "[$(date '+%F %T')] Stage 1: SMPLest-X-H"
"${PY_D}" -u "${S}/scripts/01_smplestx.py" \
  --manifest "${S}/manifest.json" \
  --out "${S}/outputs/smplestx"

echo "[$(date '+%F %T')] Stage 2: SDPose 133"
"${PY_S}" -u "${S}/scripts/02_sdpose.py" \
  --manifest "${S}/manifest.json" \
  --smplest "${S}/outputs/smplestx" \
  --out "${S}/outputs/sdpose"

echo "[$(date '+%F %T')] Stage 3: SDPose-guided SMPL-X refine"
"${PY_D}" -u "${S}/scripts/03_refine.py" \
  --manifest "${S}/manifest.json"

echo "[$(date '+%F %T')] Stage 4: render geometry"
"${PY_D}" -u "${REPO}/scripts/data/render_xiaohongshu_sdpose_geometry.py" \
  --manifest "${S}/manifest.json" \
  --refined-dir "${S}/outputs/refined" \
  --out-geometry "${W}/geometry" \
  --method sdpose_opt \
  --overlay-stride 100 \
  --device cuda:0

echo "[$(date '+%F %T')] === shard ${SHARD} DONE ==="
