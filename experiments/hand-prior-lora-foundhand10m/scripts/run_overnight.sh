#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: bash run_overnight.sh STAGED_RUN_DIR" >&2
    exit 2
fi

run=$(realpath -e -- "$1")
repo=/home/shangguanrz/project/pic-edit
py=/data/shangguanrz/LoRA/envs/flow-factory-v050/bin/python
sdpose_py=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
hub=/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v8-contact-hand-s0-0FNKtMPu/deps-hub-1.33.0
nvml=/data/shangguanrz/LoRA/experiments/qwen21-hand-prior-lora/output/hand-prior-sft-20261205T085412Z/nvml-580.178.04
generator="$repo/scripts/data/generate_sdpose_skeletons.py"
pair_sha=ef5c6f8295077f3c0c9d28df90d1f902bb6d132687daf16fdc8f7b917490c91e
parent_selection_sha=e1d1c387f5db64be462d1b715825cfed8f484b6c6633a43b2bb59a30d2189bc8
base_sha=12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139
export INIT_LORA="$run/source/parent.safetensors"
export INIT_LORA_SHA256=65dd3222cbc1ed10270fd4cdcbcba510d33a9832a0a736d41ff33d55cb98eef3
export QWEN_MODEL=/data/shangguanrz/pic-edit-models/Qwen-Image-2.1
export QWEN_LORA_PYTHON=$py
export QWEN_LORA_TRAINER=/data/shangguanrz/LoRA/source/diffusers/train_dreambooth_lora_qwenimage21_img2img.py
export CONDITION_CACHE="$run/condition-cache"
export CHECKPOINT_STEPS=100 GRAD_ACCUM=4 MASTER_PORT=29604
export PYTHONPATH="$run/source:$run/source/l1:$repo"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
unset RESUME_CHECKPOINT DETERMINISTIC

test ! -e "$run/overnight.log"
exec > "$run/overnight.log" 2>&1
stage=preflight
trap 'code=$?; printf "%s %s %s\n" "$(date -u +%FT%TZ)" "$stage" "$code" > "$run/exit-status.txt"' EXIT

record_stage() {
    stage=$1
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$stage" | tee "$run/stage.txt"
}

sdpose() {
    CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$hub:$PYTHONPATH" CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 \
        "$sdpose_py" "$@"
}

record_stage preflight
printf '%s  %s\n' "$pair_sha" "$run/source/pairs_sdpose.jsonl" \
    "$parent_selection_sha" "$run/source/parent-selected-pairs.jsonl" \
    "$INIT_LORA_SHA256" "$INIT_LORA" "$base_sha" "$run/base.sha256" | sha256sum --strict --check -
"$py" -m py_compile "$run/source/prepare_expanded.py" "$run/source/evaluate_expanded.py" "$run/source/l1/hand_pose.py"
sha256sum "$run"/source/*.py "$run"/source/l1/*.{py,sh,patch} "$0" "$generator" \
    /data/shangguanrz/datasets/hand/pairs/fit_sdpose_pairs.py > "$run/code.sha256"
if ! nvidia-smi --query-gpu=index --format=csv,noheader > "$run/logs/system-nvml.log" 2>&1; then
    grep -q '580\.178\.04' /proc/driver/nvidia/version
    (cd "$nvml" && sha256sum --strict --check nvml.sha256)
    export LD_LIBRARY_PATH="$nvml/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv > "$run/logs/gpu-preflight.log"

record_stage pose-plan
if [[ -f "$run/plan.sh" ]]; then
    while [[ ! -s "$run/pose-plan-exit.txt" ]]; do
        tmux has-session -t "$(basename -- "$run")-data" 2>/dev/null || test -s "$run/pose-plan-exit.txt"
        sleep 5
    done
    read -r _ status < "$run/pose-plan-exit.txt"
    test "$status" = 0
else
    CUDA_VISIBLE_DEVICES= "$py" "$run/source/prepare_expanded.py" plan "$run" --manifest-sha256 "$pair_sha" \
        | tee "$run/logs/pose-plan.log"
fi
sdpose "$run/source/evaluate_expanded.py" freeze-evaluator "$run" 2>&1 | tee "$run/logs/evaluator.log"
if [[ -d "$run/recovery-inputs/b" ]]; then
    record_stage recover-target-poses
    sdpose -c 'import runpy, sys, torch; torch.manual_seed(42); script = sys.argv.pop(1); runpy.run_path(script, run_name="__main__")' \
        "$generator" --images-root "$run/recovery-inputs" --out-root "$run/recovered-pose" --bvid b --device cuda:0 \
        > "$run/logs/recover.log" 2>&1 || {
        status=$?
        if [[ $status != 2 ]] || ! grep -Fq '[sdpose] DONE' "$run/logs/recover.log"; then
            tail -40 "$run/logs/recover.log"
            exit "$status"
        fi
    }
    tail -10 "$run/logs/recover.log"
fi

record_stage export
CUDA_VISIBLE_DEVICES= "$py" "$run/source/prepare_expanded.py" export "$run" --manifest-sha256 "$pair_sha" \
    2>&1 | tee "$run/logs/export.log"
MAX_STEPS=$("$py" - "$run" "$base_sha" <<'PY'
from pathlib import Path
import json
import os
import sys

run = Path(sys.argv[1])
count = json.loads((run / "data/train.json").read_text())["pairs"]
steps = (count * 4 + 7) // 8
with (run / "run-config.json").open("x") as handle:
    json.dump({"train_pairs": count, "effective_batch": 8, "new_optimizer_updates": steps,
               "sample_presentations": 8 * steps, "training_gpus": [1, 2], "base_manifest_sha256": sys.argv[2],
               "parent_lora_sha256": os.environ["INIT_LORA_SHA256"], "parent_checkpoint_step": 1000}, handle, indent=2)
    handle.write("\n")
print(steps)
PY
)
export MAX_STEPS
cat "$run/run-config.json"

record_stage cache
CUDA_VISIBLE_DEVICES=2 "$py" "$run/source/l1/prepare_cache.py" --dataset "$run/data/train" \
    --base "$QWEN_MODEL" --base-sha256 "$run/base.sha256" --out "$CONDITION_CACHE" \
    --hf-cache "$run/hf-cache" 2>&1 | tee "$run/logs/cache.log"

record_stage train
CUDA_VISIBLE_DEVICES=1,2 bash "$run/source/l1/train.sh" "$run/data/train" "$run/base.sha256" "$run/train" \
    2>&1 | tee "$run/logs/train-launch.log"

record_stage verify
checkpoint="$run/train/weights/checkpoint-$MAX_STEPS"
for artifact in resume.json optimizer.bin scheduler.bin random_states_0.pkl random_states_1.pkl; do
    test -s "$checkpoint/$artifact"
done
CUDA_VISIBLE_DEVICES= "$py" - "$checkpoint/pytorch_lora_weights.safetensors" "$MAX_STEPS" <<'PY' \
    | tee "$run/training-complete.json"
import json
import os
from pathlib import Path
import sys
import torch
from verify_smoke import audit_weights

torch.set_num_threads(1)
path, steps = sys.argv[1:]
record = audit_weights(path)
export_root = Path(path).parent.parent
final = audit_weights(export_root / Path(path).name)
assert record["nonzero_lora_b"] == record["modules"]
print(json.dumps({"checkpoint": path, "optimizer_updates": int(steps), **record,
                  "parent_lora_sha256": os.environ["INIT_LORA_SHA256"], "final_export_sha256": final["sha256"]}))
PY

record_stage generation
CUDA_VISIBLE_DEVICES=2 "$py" "$run/source/evaluate_expanded.py" generate "$run" \
    2>&1 | tee "$run/logs/generation.log"
record_stage scoring
sdpose "$run/source/evaluate_expanded.py" score "$run" 2>&1 | tee "$run/logs/scoring.log"
record_stage complete
