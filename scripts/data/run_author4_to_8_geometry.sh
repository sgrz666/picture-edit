#!/usr/bin/env bash
# Dual-person geometry extraction pipeline (Stages 1..5) for author4..8 merged into two-rl.
# Bound to GPU 2 via CUDA_VISIBLE_DEVICES to avoid GPU 0 (pic-v6) and GPU 1.
set -euo pipefail

EXP="/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123"
IDX="${EXP}/image_index_author4_to_8.json"
PY_SDPOSE="/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python"
PY_MULTIHMR="/home/shangguanrz/project/pic-edit/add/envs/multihmr/bin/python"
PY_PROMPTHMR="/data/shangguanrz/pic-edit-runtime/prompthmr-hi4d-20261106/env/bin/python"
VERIFY="/usr/bin/python3"
REPAIR="/home/shangguanrz/project/pic-edit/scripts/data/verify_and_repair_npz.py"
OUT="${EXP}/author4_to_8_geo"
mkdir -p "${OUT}" "${OUT}/logs"

export CUDA_VISIBLE_DEVICES=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME="/home/shangguanrz/nihaochen/envs/qwen21"
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_HOME="/data/shangguanrz/nihaochen/pose_1120/pose_estimation_explore/torch_home"
export PYTHONPATH="/data/shangguanrz/models/SDpose/SDPose-OOD:/home/shangguanrz/project/pic-edit:${PYTHONPATH:-}"

log() { echo "[$(date '+%F %T')] $*"; }

repair_stage() {
  local label="$1" dir="$2" keys="$3" cmd="$4"
  local round bad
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

log "=== AUTHOR 4-8 GEOMETRY PIPELINE START (GPU 2) ==="

log "[Stage 1/5] Multi-HMR 672 fp32 ..."
STAGE1_CMD="${PY_MULTIHMR} -u ${EXP}/scripts/01_batch_step1_multihmr.py --index ${IDX} --out-dir ${OUT}/step1_multihmr"
repair_stage "Stage1" "${OUT}/step1_multihmr" "boxes_xyxy" "${STAGE1_CMD}"

log "[Stage 2/5] PromptHMR + SAM2-tiny ..."
STAGE2_CMD="${PY_PROMPTHMR} -u ${EXP}/scripts/02_batch_step2_prompthmr.py --index ${IDX} --step1-dir ${OUT}/step1_multihmr --out-dir ${OUT}/step2_prompthmr"
repair_stage "Stage2" "${OUT}/step2_prompthmr" "boxes rotmat betas transl" "${STAGE2_CMD}"

log "[Stage 3/5] Merge PromptHMR body + Multi-HMR hands ..."
STAGE3_CMD="${PY_SDPOSE} -u ${EXP}/scripts/03_batch_step3_4_ours.py --index ${IDX} --step1-dir ${OUT}/step1_multihmr --step2-dir ${OUT}/step2_prompthmr --out-dir ${OUT}/step4_ours"
repair_stage "Stage3" "${OUT}/step4_ours" "" "${STAGE3_CMD}"

log "[Stage 4/5] SDPose-Wholebody + YOLO11x 134-slot ..."
STAGE4_CMD="${PY_SDPOSE} -u ${EXP}/scripts/04_batch_sdpose.py --index ${IDX} --out-dir ${OUT}/sdpose"
repair_stage "Stage4" "${OUT}/sdpose" "" "${STAGE4_CMD}"

log "[Stage 5/5] SDPose-guided pen optimization (3 shards) ..."
for round in 1 2 3; do
  pids=()
  for i in 0 1 2; do
    "${PY_SDPOSE}" -u "${EXP}/scripts/05_batch_sdpose_opt.py" \
      --index "${IDX}" --start-dir "${OUT}/step4_ours" --sdpose-dir "${OUT}/sdpose" \
      --out-pen "${OUT}/sdpose_opt_pen" --modes pen --shard "${i}/3" \
      > "${OUT}/logs/opt_pen_shard_${i}.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done
  bad=$("${VERIFY}" "${REPAIR}" "${OUT}/sdpose_opt_pen" --keys betas root_orient pose_body pose_lhand pose_rhand trans vertices_ref faces K --delete | tail -1)
  log "Stage5 integrity check round ${round}: ${bad}"
  if echo "${bad}" | grep -q "deleted: 0"; then
    break
  fi
done

log "=== AUTHOR 4-8 GEOMETRY PIPELINE (STAGES 1..5) DONE ==="
