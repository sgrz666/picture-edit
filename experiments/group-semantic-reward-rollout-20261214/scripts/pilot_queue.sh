#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH="$HOME/.local/bin:$HOME/nihaochen/envs/qwen21/bin:$PATH"
exec 9>pilot.lock
flock -n 9 || exit 1
test ! -e plan.json
echo "Waiting for trust and catalog checks $(date -u)"
for job in trust pool2; do
    result=trust.json
    if [[ "$job" == pool2 ]]; then result=pool.json; fi
    while [[ ! -s "$result" ]]; do
        if ! kill -0 "$(cat "$job.pid")" 2>/dev/null; then
            echo "STOPPED see $job.log"
            exit 1
        fi
        sleep 5
    done
done
test -s regression_full.json
agy models | grep -F 'gemini-4-hydrogen-high'
exec python -u pilot_50.py
