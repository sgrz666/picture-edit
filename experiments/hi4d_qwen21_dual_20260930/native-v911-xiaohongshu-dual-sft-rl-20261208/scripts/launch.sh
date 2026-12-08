#!/usr/bin/env bash
set -euo pipefail

run_root=${1:?Specify the experiment root}
code_root="${NATIVE_DUAL_CODE_ROOT:-$run_root/source-v2}"
python=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
models=/home/shangguanrz/project/pic-edit/models
policy_gpu=1
reward_gpu=2
config="$code_root/configs/native_v911_dual_rl.json"
approved="$run_root/sft/approved.json"
trainer=scripts/train/train_qwen21_native_full_v911_dual_faceid.py

export PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
cd "$code_root"
exec 9>"$run_root/launch.lock"
flock -n 9

if [[ ! -s "$approved" ]]; then
    CUDA_VISIBLE_DEVICES="$policy_gpu,$reward_gpu" "$python" -u "$trainer" train \
        --init "$run_root/initialization/native-v911-dual-faceid-warm.json" \
        --config "$config" --out "$run_root/sft" --models "$models" \
        --prefetch-script "$code_root/preflight_io.py" \
        --updates 1600 --accumulation 4 --lr 2e-5
fi

mapfile -t parent < <("$python" -c '
import json, sys
from pathlib import Path

r = json.loads(Path(sys.argv[1]).read_text())
if r.get("scene_kind") != "dual" or r.get("strict_readback") is not True or r.get("completed_updates", 0) <= 0:
    raise SystemExit("RL requires an approved, strictly loaded dual FaceID SFT checkpoint")
print(r["path"])
print(r["sha256"])
' "$approved")
test "${#parent[@]}" -eq 2

exec "$python" -u scripts/train/run_native_dual_rl_pipeline.py run \
    --exp-root "$run_root/rl" --code-root "$code_root" --models "$models" \
    --sft-config "$config" --sft-checkpoint "${parent[0]}" --sft-sha256 "${parent[1]}" \
    --policy-gpu "$policy_gpu" --reward-gpu "$reward_gpu" --min-policy-gib 28 --min-reward-gib 30 \
    --faceid-cache-dir "$run_root/faceid-cache" --policy-profile joint-heads \
    --reward-profile v911_dual --spatial-mode face-hand --spatial-weight .25 \
    --count-cost-weight .10 --swap-cost-weight .15 --max-cost-advantage-abs 3 \
    --updates 600 --groups-per-update 2 --group-size 8 --replay-epochs 1 \
    --steps 10 --eval-steps 20 --sde-preset distributed --clip .001 \
    --val-limit-data 25 --val-limit 25 --validate-every 25 --save-every 5 --patience 2 \
    --sampling-mode stratified --eval-test-limit 25
