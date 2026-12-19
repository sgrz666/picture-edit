set -eu
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=${GPU:-1} PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 TORCH_HOME=/data/shangguanrz/nihaochen/pose_1120/pose_estimation_explore/torch_home
export PYTHONPATH=/data/shangguanrz/models/SDpose/SDPose-OOD:/home/shangguanrz/project/pic-edit
py=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
s=/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123/scripts
mkdir -p logs
"$py" -m py_compile scripts/pose.py scripts/prepare.py scripts/extra.py
if [ ! -f index.json ]; then "$py" scripts/prepare.py; fi
if [ "$1" = pose ]; then "$py" -u scripts/pose.py; "$py" -u scripts/extra.py; exit; fi
/home/shangguanrz/project/pic-edit/add/envs/multihmr/bin/python -u "$s"/01_batch_step1_multihmr.py --index "$PWD/index.json" --out-dir "$PWD/step1"
/data/shangguanrz/pic-edit-runtime/prompthmr-hi4d-20261106/env/bin/python -u "$s"/02_batch_step2_prompthmr.py --index "$PWD/index.json" --step1-dir "$PWD/step1" --out-dir "$PWD/step2"
"$py" -u "$s"/03_batch_step3_4_ours.py --index "$PWD/index.json" --step1-dir "$PWD/step1" --step2-dir "$PWD/step2" --out-dir "$PWD/start"
