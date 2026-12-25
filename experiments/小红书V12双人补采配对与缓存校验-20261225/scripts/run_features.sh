#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
umask 077
export CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python
run=${1:?run name}
[[ $run =~ ^[a-z0-9_-]+$ ]]
shift
(( $# > 0 ))
mkdir "output/$run" "logs/$run"
rank=0
pids=()
for gpu in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu "$py" -u scripts/features.py "$run" "$rank" "$#" > "logs/$run/$rank.log" 2>&1 &
    pids+=($!)
    rank=$((rank+1))
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
