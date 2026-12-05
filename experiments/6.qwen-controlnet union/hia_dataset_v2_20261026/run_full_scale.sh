#!/usr/bin/env bash
# ==============================================================================
# HIA 25,000 视频全自动规模化筛选与配对启动脚本
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_ENV="/data/shangguanrz/pic-edit-runtime/hia_v2_20261026/env/bin/python"
OUT_DIR="${1:-/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027}"
LOG_FILE="${OUT_DIR}/pipeline_run.log"

mkdir -p "${OUT_DIR}"

echo "======================================================================"
echo "HIA 规模化全自动处理启动"
echo "工作目录: ${SCRIPT_DIR}"
echo "输出目录: ${OUT_DIR}"
echo "运行环境: ${PYTHON_ENV}"
echo "运行日志: ${LOG_FILE}"
echo "======================================================================"

# 验证 Python 环境存在
if [ ! -x "${PYTHON_ENV}" ]; then
    echo "错误: 未找到目标 Python 环境: ${PYTHON_ENV}"
    exit 1
fi

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${SCRIPT_DIR}/scripts:${SCRIPT_DIR}/source:${PYTHONPATH:-}"

echo "[1/2] 先行执行 Dry-run 检查..."
"${PYTHON_ENV}" "${SCRIPT_DIR}/scripts/v2_auto_scale.py" \
    --out-dir "${OUT_DIR}" \
    --shards all \
    --per-shard 1000 \
    --dry-run

echo; echo "----------------------------------------------------------------------"
echo "[2/2] 开始正式执行全量流水线 (全量 25,000 视频)..."
echo "提示: 如需挂后台运行，可执行: nohup bash $0 > ${LOG_FILE} 2>&1 &"
echo "----------------------------------------------------------------------"

"${PYTHON_ENV}" -u "${SCRIPT_DIR}/scripts/v2_auto_scale.py" \
    --out-dir "${OUT_DIR}" \
    --shards all \
    --per-shard 1000 \
    --workers 4 \
    --queue-size 16 \
    --check-hashes 2>&1 | tee -a "${LOG_FILE}"

echo "======================================================================"
echo "流水线全流程处理完成!"
echo "产物目录: ${OUT_DIR}/release"
echo "======================================================================"
