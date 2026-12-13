#!/bin/bash
set -euo pipefail
cd /home/shangguanrz/project/pic-edit

# Modified V9.1.1 dual-RL code files
git add -- \
  src/pose_control/native_faceid/integration.py \
  src/pose_control/qwen21_full/native_rl/README.md \
  src/pose_control/qwen21_full/native_rl/cli.py \
  src/pose_control/qwen21_full/native_rl/rewards.py \
  src/pose_control/qwen21_full/native_rl/runner.py \
  src/pose_control/qwen21_full/native_rl/spatial_reward.py \
  src/pose_control/qwen21_full/native_rl/spatial_worker.py \
  src/pose_control/qwen21_full/native_rl/validation.py \
  src/pose_control/qwen21_full/native_v5/conditioning.py \
  src/pose_control/qwen21_full/native_v6/conditioning.py \
  src/pose_control/qwen21_full/native_v6/pose_layout.py \
  src/pose_control/qwen21_full/native_v62/integration.py \
  src/pose_control/qwen21_full/native_v91/integration.py

# New V9.1.1 dual-RL config / docs / data / eval / run / train scripts
git add -- \
  configs/native_v911_dual_rl.json \
  docs/NATIVE_V911_DUAL_RL_DELIVERABLES_20261207.md \
  scripts/data/build_pic_v6_geo_index.py \
  scripts/data/merge_pic_v6_into_two_rl.py \
  scripts/data/prepare_v911_single_xhs_10k.py \
  scripts/data/prepare_v911_single_xhs_faceid.py \
  scripts/data/run_pic_v6_geometry.sh \
  scripts/data/run_pic_v6_geometry_v2.sh \
  scripts/data/verify_and_repair_npz.py \
  scripts/eval/eval_v911_single_faceid_metrics.py \
  scripts/run/eval_v911_single_faceid_test.py \
  scripts/train/run_native_dual_rl_pipeline.py \
  scripts/train/train_qwen21_native_full_v911_faceid.py \
  scripts/train/train_qwen21_native_full_v911_faceid_10k.py \
  scripts/train/train_qwen21_native_rl.py

# New V9.1.1 RL source modules, training package, and tests
git add -- \
  src/pose_control/native_faceid/layer_gate.py \
  src/pose_control/qwen21_full/native_rl/backend_protocol.py \
  src/pose_control/qwen21_full/native_rl/policy_profiles.py \
  src/pose_control/qwen21_full/native_v91/training \
  tests/test_ablation_layer_gate.py \
  tests/test_native_v91_rl_backend.py \
  tests/test_native_v91_rl_checkpoint.py \
  tests/test_native_v91_rl_conditioning.py \
  tests/test_native_v91_rl_gradients.py \
  tests/test_native_v91_rl_pipeline.py \
  tests/test_native_v91_rl_reference.py \
  tests/test_native_v91_rl_replay.py \
  tests/test_native_v91_rl_resume.py \
  tests/test_native_v91_rl_rewards.py

echo "=== STAGED SUMMARY ==="
git diff --cached --stat | tail -5
echo "=== STAGED FILE COUNT ==="
git diff --cached --name-only | wc -l
echo "=== UNSTAGED DELETIONS REMAINING (should be 160) ==="
git status --porcelain=v1 | grep -c '^ D'
echo "=== STILL-UNTRACKED EXCLUSIONS ==="
git status --porcelain=v1 | grep '^??' | sed 's/^?? //'
