#!/usr/bin/env bash
# pic-v6 dual-person geometry extraction pipeline (v2, with npz integrity repair loop).
# Reads 1557 dedup frames from two-rl dataset (source_tag=picv6), runs 6-stage
# pose estimation + SDPose optimization, renders geometry into two-rl geometry root.
# Bound to GPU 0 via CUDA_VISIBLE_DEVICES to avoid the running RL job on GPU 1/2.
set -euo pipefail

EXP="/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123"
IDX="${EXP}/image_index_pic_v6.json"
PY_SDPOSE="/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"
PY_MULTIHMR="/home/shangguanrz/project/pic-edit/add/envs/multihmr/bin/python"
PY_PROMPTHMR="/data/shangguanrz/pic-edit-runtime/prompthmr-hi4d-20261106/env/bin/python"
VERIFY="/usr/bin/python3"
REPAIR="/home/shangguanrz/project/pic-edit/scripts/data/verify_and_repair_npz.py"
TWO_GEO="/data/shangguanrz/datasets/xiaohongshu(two)/frames/geometry"
OUT="${EXP}/pic_v6_geo"
mkdir -p "${OUT}" "${OUT}/logs"

export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME="/home/shangguanrz/nihaochen/envs/qwen21"
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_HOME="/data/shangguanrz/nihaochen/pose_1120/pose_estimation_explore/torch_home"
export PYTHONPATH="/data/shangguanrz/models/SDpose/SDPose-OOD:/home/shangguanrz/project/pic-edit:${PYTHONPATH:-}"

log() { echo "[$(date '+%F %T')] $*"; }

# Repair loop: verify npz integrity, delete corrupt, resume a stage, repeat until clean.
# $1 = stage label, $2 = dir to verify, $3 = keys, $4 = resume command (string, eval'd)
repair_stage() {
  local label="$1" dir="$2" keys="$3" cmd="$4"
  local round bad
  # Always run the stage first (resume mode: skips already-valid files).
  log "$label running (resume)"
  eval "${cmd}"
  for round in 1 2 3 4 5; do
    log "$label integrity check round ${round}"
    bad=$("${VERIFY}" "${REPAIR}" "${dir}" --keys ${keys} --delete | tail -1)
    log "$label ${bad}"
    if echo "${bad}" | grep -q "deleted: 0"; then
      return 0
    fi
    log "$label re-running (resume) after deleting corrupt files"
    eval "${cmd}"
  done
  log "ERROR: $label still has corrupt files after 5 rounds"
  return 1
}

log "=== PIC-V6 GEOMETRY PIPELINE START (GPU 0, v2) ==="

log "[Stage 1/6] Multi-HMR 672 fp32 ..."
STAGE1_CMD="${PY_MULTIHMR} -u ${EXP}/scripts/01_batch_step1_multihmr.py --index ${IDX} --out-dir ${OUT}/step1_multihmr"
repair_stage "Stage1" "${OUT}/step1_multihmr" "boxes_xyxy" "${STAGE1_CMD}"

log "[Stage 2/6] PromptHMR + SAM2-tiny ..."
STAGE2_CMD="${PY_PROMPTHMR} -u ${EXP}/scripts/02_batch_step2_prompthmr.py --index ${IDX} --step1-dir ${OUT}/step1_multihmr --out-dir ${OUT}/step2_prompthmr"
repair_stage "Stage2" "${OUT}/step2_prompthmr" "boxes rotmat betas transl" "${STAGE2_CMD}"

log "[Stage 3/6] Merge PromptHMR body + Multi-HMR hands ..."
STAGE3_CMD="${PY_SDPOSE} -u ${EXP}/scripts/03_batch_step3_4_ours.py --index ${IDX} --step1-dir ${OUT}/step1_multihmr --step2-dir ${OUT}/step2_prompthmr --out-dir ${OUT}/step4_ours"
repair_stage "Stage3" "${OUT}/step4_ours" "" "${STAGE3_CMD}"

log "[Stage 4/6] SDPose-Wholebody + YOLO11x 134-slot ..."
STAGE4_CMD="${PY_SDPOSE} -u ${EXP}/scripts/04_batch_sdpose.py --index ${IDX} --out-dir ${OUT}/sdpose"
repair_stage "Stage4" "${OUT}/sdpose" "" "${STAGE4_CMD}"

log "[Stage 5/6] SDPose-guided pen optimization (3 shards) ..."
pids=()
for i in 0 1 2; do
  "${PY_SDPOSE}" -u "${EXP}/scripts/05_batch_sdpose_opt.py" \
    --index "${IDX}" --start-dir "${OUT}/step4_ours" --sdpose-dir "${OUT}/sdpose" \
    --out-pen "${OUT}/sdpose_opt_pen" --modes pen --shard "${i}/3" \
    > "${OUT}/logs/opt_pen_shard_${i}.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "${pid}"; done

log "[Stage 6/6] Sync to geometry root & render ..."
cp -f "${IDX}" "${TWO_GEO}/image_index.json"
mkdir -p "${TWO_GEO}/sdpose" "${TWO_GEO}/sdpose_opt_pen" "${TWO_GEO}/step4_ours"
cp -au "${OUT}/sdpose/." "${TWO_GEO}/sdpose/"
cp -au "${OUT}/sdpose_opt_pen/." "${TWO_GEO}/sdpose_opt_pen/"
cp -au "${OUT}/step4_ours/." "${TWO_GEO}/step4_ours/"

"${PY_SDPOSE}" -u "${EXP}/scripts/07_render_dual_adapter_geometry.py" \
  --geo-root "${TWO_GEO}" --method sdpose_opt_pen --overlay-stride 50

log "=== PIC-V6 GEOMETRY PIPELINE DONE ==="
