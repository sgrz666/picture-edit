#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: bash run_training.sh STAGED_RUN_DIR" >&2
    exit 2
fi

run=$(realpath -e -- "$1")
repo=/home/shangguanrz/project/pic-edit
py=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
data_py=/data/shangguanrz/LoRA/envs/flow-factory-v050/bin/python
hub=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-s0-0FNKtMPu/deps-hub-1.33.0
nvml=/data/shangguanrz/LoRA/experiments/qwen21-hand-prior-lora/output/hand-prior-sft-20261205T085412Z/nvml-580.178.04
model=/data/shangguanrz/pic-edit-models/Qwen-Image-2.1
base_sha=ee1727122c0e8f0533199fc284224de93dda7db5362c4485c4ff9be6e2adfaa5
parent=/data/shangguanrz/pic-edit-experiments/contact-hand-adapter-v3-interhand-20261128T075900Z/output/s0-enhanced-fixed-step100.pt
parent_sha=09412998c70ba2673d6ab7985271ce6ca9d871f5b89818b54e42170530e955cb

export OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$hub:$run/source/repo:$run/source:$repo"
export CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21

test ! -e "$run/launch.log"
exec > "$run/launch.log" 2>&1
stage=preflight
trap 'code=$?; printf "%s %s %s\n" "$(date -u +%FT%TZ)" "$stage" "$code" > "$run/exit-status.txt"' EXIT

record_stage() {
    stage=$1
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$stage" | tee "$run/stage.txt"
}

record_stage preflight
sha256sum "$run"/source/*.py "$run/source/pins.json" "$0" \
    "$run/source/repo/src/pose_control/contact_hand_adapter/training.py" > "$run/code.sha256"
if ! nvidia-smi --query-gpu=index --format=csv,noheader > "$run/logs/system-nvml.log" 2>&1; then
    grep -q '580\.178\.04' /proc/driver/nvidia/version
    (cd "$nvml" && sha256sum --strict --check nvml.sha256)
    export LD_LIBRARY_PATH="$nvml/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv | tee "$run/logs/gpu-preflight.log"

record_stage data-and-parent-audit
if [[ -s "$run/parents-verified.json" && -s "$run/data/summary.json" ]]; then
    python3 - "$run" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
run = Path(sys.argv[1])
pins = json.loads((run / "source/pins.json").read_text())
receipt = json.loads((run / "parents-verified.json").read_text())
assert receipt["strict_readback"] and all(receipt[key] == value for key, value in pins.items())
data = json.loads((run / "data/summary.json").read_text())
assert data["source_selection_sha256"] == pins["foundhand"]["selection_sha256"]
assert hashlib.sha256((run / "data/manifest.jsonl").read_bytes()).hexdigest() == data["manifest_sha256"]
print("Reusing the verified data manifest and strict Native V8 parent audit.")
PY
else
    CUDA_VISIBLE_DEVICES= PYTHONPATH="$run/source/repo:$run/source:$repo" "$data_py" \
        "$run/source/foundhand_v8.py" data "$run" > "$run/logs/data.log" 2>&1 &
    data_job=$!
    CUDA_VISIBLE_DEVICES= "$py" "$run/source/foundhand_v8.py" audit "$run" > "$run/logs/parents.log" 2>&1 &
    audit_job=$!
    wait "$data_job" || { cat "$run/logs/data.log"; exit 1; }
    wait "$audit_job" || { cat "$run/logs/parents.log"; exit 1; }
    tail -n 6 "$run/logs/data.log"
    cat "$run/logs/parents.log"
fi

count=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["rows"]["train"])' "$run/data/summary.json")
accumulate=4
updates=$(((count + accumulate - 1) / accumulate))
printf 'train_pairs=%s\nupdates=%s\naccumulate=%s\nsampling=epoch\nphysical_gpu=0\n' \
    "$count" "$updates" "$accumulate" > "$run/train-config.txt"
cat "$run/train-config.txt"

record_stage train
CUDA_VISIBLE_DEVICES=0 "$py" "$run/source/train_contact_hand_adapter.py" \
    --manifest "$run/data/manifest.jsonl" --model "$model" --base-sha "$base_sha" \
    --init-adapter "$parent" --out "$run/output/contact-hand-foundhand.pt" --device cuda:0 \
    --updates "$updates" --accumulate "$accumulate" --save-every 100 --sample-order epoch --raster-device cuda:0 \
    --lr 1e-4 --person-swap-probability 0 --no-appearance-dino --support-mode sqrt \
    --injection-mask-mode independent --contact-receiver-embedding --gate-type-bypass \
    --region-weight contact=4 --region-weight hand=3 --region-weight wrist=1.5 --region-weight other=.5 \
    2>&1 | tee "$run/logs/train.log"

record_stage repack-v8
CUDA_VISIBLE_DEVICES= "$py" "$run/source/foundhand_v8.py" package "$run" 2>&1 | tee "$run/logs/repack.log"

record_stage comparison
mkdir "$run/evaluation"
trained_sha=$(sha256sum "$run/output/contact-hand-foundhand.pt" | cut -d ' ' -f 1)
CUDA_VISIBLE_DEVICES=0 "$py" "$repo/scripts/eval/evaluate_contact_hand_adapter.py" \
    --manifest "$run/data/comparison.jsonl" --model "$model" --base-sha "$base_sha" --adapter "$parent" \
    --adapter-sha "$parent_sha" --adapter-strength .25 --mode global --steps 16 --seeds 42 \
    --device cuda:0 --out "$run/evaluation/previous" 2>&1 | tee "$run/logs/compare-previous.log"
CUDA_VISIBLE_DEVICES=0 "$py" "$repo/scripts/eval/evaluate_contact_hand_adapter.py" \
    --manifest "$run/data/comparison.jsonl" --model "$model" --base-sha "$base_sha" \
    --adapter "$run/output/contact-hand-foundhand.pt" --adapter-sha "$trained_sha" \
    --adapter-strength .25 --mode global --steps 16 --seeds 42 \
    --device cuda:0 --out "$run/evaluation/trained" 2>&1 | tee "$run/logs/compare-trained.log"
record_stage complete
