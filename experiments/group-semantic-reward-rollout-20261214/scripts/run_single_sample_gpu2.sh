#!/usr/bin/env bash
# Single-sample full closed-loop rollout on GPU 2 using:
#   - Q4_K_M v2.1 rewritten prompt (author3_video_rl_vpair_1351_692ecf82)
#   - Workspace-based Group Semantic Reward Agent (gemini-4-hydrogen-xhigh, effort=xhigh)
#   - Expected Reward Compiler + SpatialFlow-GRPO + Global GDPO + CUDA SDE Replay + LoRA Update
set -euo pipefail

ROOT="/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl"
SNAP="$ROOT/code-snapshot-20261214"
PY="/home/shangguanrz/nihaochen/envs/qwen21/bin/python"
SDPOSE_PY="/data/shangguanrz/pic-edit-experiments/four-skeleton-compair/.venv/bin/python"
PROMPT_FILE="/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/results/author3_video_rl_vpair_1351_692ecf82/prompt/generation_prompt.txt"
PROMPT_META="/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/results/author3_video_rl_vpair_1351_692ecf82/prompt/prompt_meta.json"

INIT_LORA="/data/shangguanrz/pic-edit-experiments/RL/semantic-feedback-flow-rl/runs/stage5-joint-20261211T135911Z/checkpoint-000003/pytorch_lora_weights.safetensors"
INIT_SHA="fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0"

STAMP="${1:-20261214T133600}"
EXP_DIR="$ROOT/exp-$STAMP"
mkdir -p "$EXP_DIR/input" "$EXP_DIR/logs"

export CUDA_VISIBLE_DEVICES=2
export PATH="/home/shangguanrz/.local/bin:$PATH"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HTTP_PROXY="http://127.0.0.1:7890"
export HTTPS_PROXY="http://127.0.0.1:7890"
export http_proxy="http://127.0.0.1:7890"
export https_proxy="http://127.0.0.1:7890"
export NO_PROXY="localhost,127.0.0.1,::1"
export no_proxy="$NO_PROXY"

cd "$SNAP"

echo "[1/4] Verifying agy login & model availability..."
agy login --status
agy models | grep -q "gemini-4-hydrogen-xhigh"

echo "[2/4] Building selection JSON with brand-new Q4_K_M rewritten prompt..."
"$PY" - "$PROMPT_FILE" "$PROMPT_META" "$EXP_DIR/input/selection_q4km.json" <<'PY'
import json, sys
from pathlib import Path

prompt_text = Path(sys.argv[1]).read_text(encoding="utf-8").strip()
prompt_meta = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
selection = {
    "sample_id": "xhs_two_rl_vpair_1351_692ecf82_q4km",
    "prompt": prompt_text,
    "upload_class": "xiaohongshu_real_person_rgb",
    "source": {
        "path": "/data/shangguanrz/datasets/xiaohognshu(two-rl)/frames/images/692ecf82000000001f008321/692ecf82000000001f008321_f00221.jpg",
        "sha256": "2f3d2c9256ac95a89a92939f18610a61812d78c6c4c25287897b8e856fa3ee48",
        "frame_id": "692ecf82000000001f008321_f00221",
    },
    "target": {
        "path": "/data/shangguanrz/datasets/xiaohognshu(two-rl)/frames/images/692ecf82000000001f008321/692ecf82000000001f008321_f00342.jpg",
        "sha256": "0c75802727aa9b8931bfa67e9e6a983e3fe9272c16a4215f55c7187b11bb9d1f",
        "frame_id": "692ecf82000000001f008321_f00342",
    },
    "provenance": {
        "pair_id": "author3_video_rl_vpair_1351_692ecf82",
        "prompt_source": "q4km_prompts_v2",
        "prompt_meta": prompt_meta,
    },
}
Path(sys.argv[3]).write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("Wrote selection with prompt_sha256:", prompt_meta.get("prompt_sha256"), "words:", prompt_meta.get("prompt_words"))
PY

CATALOG_DIR="$EXP_DIR/catalog/xhs_two_rl_vpair_1351_692ecf82_q4km"
echo "[3/4] Building real native-resolution catalog on GPU 2 (SDPose + YOLO11x-seg)..."
"$PY" scripts/train/train_semantic_feedback_rl.py \
  --config configs/semantic_feedback_rl_group_reward.yaml \
  build-real-catalog \
  --selection "$EXP_DIR/input/selection_q4km.json" \
  --output "$CATALOG_DIR" \
  --device cuda:0 \
  --sdpose-python "$SDPOSE_PY"

RUN_DIR="$EXP_DIR/runs/spatial-rl-u1"
echo "[4/4] Running full closed-loop spatial-rl on GPU 2..."
"$PY" scripts/train/train_semantic_feedback_rl.py \
  --config configs/semantic_feedback_rl_group_reward.yaml \
  spatial-rl \
  --manifest "$CATALOG_DIR/manifest.json" \
  --group-id xhs_two_rl_vpair_1351_692ecf82_q4km \
  --output "$RUN_DIR" \
  --device cuda:0 \
  --sdpose-python "$SDPOSE_PY" \
  --updates 1 \
  --init-lora "$INIT_LORA" \
  --init-sha "$INIT_SHA"

CKPT_LORA="$RUN_DIR/checkpoint-000001/pytorch_lora_weights.safetensors"
CKPT_SHA="$(sha256sum "$CKPT_LORA" | cut -d' ' -f1)"
echo "[EVAL] Running fixed-seed (20261214) before/after ODE eval on GPU 2..."
"$PY" scripts/train/train_semantic_feedback_rl.py \
  --config configs/semantic_feedback_rl_group_reward.yaml \
  eval \
  --manifest "$CATALOG_DIR/manifest.json" \
  --group-id xhs_two_rl_vpair_1351_692ecf82_q4km \
  --output "$EXP_DIR/runs/eval-before-after" \
  --device cuda:0 \
  --sdpose-python "$SDPOSE_PY" \
  --seed 20261214 \
  --steps 20 \
  --init-lora "$CKPT_LORA" \
  --init-sha "$CKPT_SHA" \
  --baseline-lora "$INIT_LORA" \
  --baseline-sha "$INIT_SHA"

echo "ALL_DONE EXP_DIR=$EXP_DIR"
