#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: bash run_pilot.sh NEW_RUN_DIR" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
run=$(realpath -m -- "$1")
repo=/home/shangguanrz/project/pic-edit
old_experiment=/data/shangguanrz/LoRA/experiments/qwen21-hand-prior-lora
previous="$old_experiment/output/hand-prior-sft-20261205T085412Z"
manifest=/data/shangguanrz/datasets/hand/pairs/pairs_sdpose.jsonl
manifest_sha=3ef4884314f69347391e3c327f041355d828f231639fa3f7e5466867dab7a670
base_sha=12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139
cache_gpu=${CACHE_GPU:-2}
train_gpus=${TRAIN_GPUS:-0,2}
train_limit=${TRAIN_LIMIT:-1000}

export QWEN_MODEL=/data/shangguanrz/pic-edit-models/Qwen-Image-2.1
export QWEN_LORA_PYTHON=/data/shangguanrz/LoRA/envs/flow-factory-v050/bin/python
export QWEN_LORA_TRAINER=/data/shangguanrz/LoRA/source/diffusers/train_dreambooth_lora_qwenimage21_img2img.py
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export CONDITION_CACHE="$run/condition-cache"
export MAX_STEPS=${MAX_STEPS:-500} CHECKPOINT_STEPS=${CHECKPOINT_STEPS:-100} GRAD_ACCUM=4
export MASTER_PORT=${MASTER_PORT:-29572}
unset INIT_LORA INIT_LORA_SHA256 RESUME_CHECKPOINT DETERMINISTIC
py=$QWEN_LORA_PYTHON

mkdir -- "$run"
exec > "$run/launch.log" 2>&1
stage=preflight
trap 'status=$?; printf "%s %s %s\n" "$(date -u +%FT%TZ)" "$stage" "$status" > "$run/exit-status.txt"' EXIT

record_stage() {
    stage=$1
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$stage" | tee "$run/stage.txt"
}

record_stage preflight
mkdir "$run/source" "$run/source/l1" "$run/logs"
cp "$here/prepare_foundhand.py" "$0" "$run/source/"
cp "$old_experiment/scripts/"{train.sh,prepare_cache.py,dataset_contract.py,qwen21_multiimg.py,qwen21_multiimg.patch,verify_smoke.py,evaluate_hands.py} "$run/source/l1/"
cp "$repo/experiments/qwen21-hand-prior-lora/scripts/hand_pose.py" "$run/source/l1/"
cp "$previous/train-ddp/base.sha256" "$run/base.sha256"
cp "$manifest" "$run/source/pairs_sdpose.jsonl"
printf '%s  %s\n' "$manifest_sha" "$run/source/pairs_sdpose.jsonl" | sha256sum --strict --check -
printf '%s  %s\n' "$base_sha" "$run/base.sha256" | sha256sum --strict --check -
sha256sum "$run"/source/*.{py,sh} "$run"/source/l1/* > "$run/source.sha256"
{
    printf 'base=%s\nbase_manifest_sha256=%s\n' "$QWEN_MODEL" "$base_sha"
    printf 'init_lora=zero_B_fresh_LoRA\nmanifest_source=%s\nmanifest_sha256=%s\n' "$manifest" "$manifest_sha"
    printf 'train_limit=%s\nsteps=%s\ncheckpoint_steps=%s\n' "$train_limit" "$MAX_STEPS" "$CHECKPOINT_STEPS"
    printf 'cache_gpu=%s\ntrain_gpus=%s\n' "$cache_gpu" "$train_gpus"
    sha256sum /data/shangguanrz/datasets/hand/pairs/fit_sdpose_pairs.py
} > "$run/inputs.txt"

if ! nvidia-smi --query-gpu=index --format=csv,noheader > "$run/logs/system-nvml.log" 2>&1; then
    compat="$previous/nvml-580.178.04"
    grep -q '580\.178\.04' /proc/driver/nvidia/version
    (cd "$compat" && sha256sum --strict --check nvml.sha256) >> "$run/inputs.txt"
    export LD_LIBRARY_PATH="$compat/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv > "$run/logs/gpu.log"
export PYTHONPATH="$run/source/l1:$repo"
"$py" -m py_compile "$run/source/prepare_foundhand.py"

record_stage export
CUDA_VISIBLE_DEVICES= "$py" "$run/source/prepare_foundhand.py" --manifest "$run/source/pairs_sdpose.jsonl" \
    --manifest-sha256 "$manifest_sha" --out "$run/data" --train-limit "$train_limit" | tee "$run/logs/export.log"

record_stage cache
CUDA_VISIBLE_DEVICES="$cache_gpu" "$py" "$run/source/l1/prepare_cache.py" --dataset "$run/data/train" \
    --base "$QWEN_MODEL" --base-sha256 "$run/base.sha256" --out "$CONDITION_CACHE" \
    --hf-cache "$run/hf-cache" 2>&1 | tee "$run/logs/cache.log"

record_stage train
CUDA_VISIBLE_DEVICES="$train_gpus" bash "$run/source/l1/train.sh" "$run/data/train" "$run/base.sha256" "$run/train" \
    2>&1 | tee "$run/logs/train-launch.log"

record_stage verify
checkpoint="$run/train/weights/checkpoint-$MAX_STEPS"
test -s "$checkpoint/resume.json"
test -s "$checkpoint/random_states_0.pkl"
test -s "$checkpoint/random_states_1.pkl"
CUDA_VISIBLE_DEVICES= "$py" - "$checkpoint/pytorch_lora_weights.safetensors" "$MAX_STEPS" <<'PY' \
    | tee "$run/training-complete.json"
import json
import sys
import torch
from verify_smoke import audit_weights

torch.set_num_threads(1)
path, steps = sys.argv[1:]
audit = audit_weights(path)
print(json.dumps({"checkpoint": path, "optimizer_updates": int(steps), **audit}))
PY
record_stage complete
