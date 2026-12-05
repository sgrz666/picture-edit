#!/bin/bash
# Full pass over all 6,600 pairs with K workers (default K=2).
# Splits: test (600), val (600), train (5,400). Resumable.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-/home/shangguanrz/nihaochen/envs/qwen21/bin/python}
PAIRS_ROOT=${PAIRS_ROOT:-/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/final_manifests}
K=${K:-2}
ARGS=${ARGS:---no-thinking}
MAX_PASSES=${MAX_PASSES:-40}

count_complete() {
    grep -l 'status.*complete' "records/$1"/*.json 2>/dev/null | wc -l
}

for split in ${SPLITS:-test val train}; do
    want=$(wc -l < "$PAIRS_ROOT/pairs_1500_${split}.jsonl")
    pass=0
    while :; do
        pass=$((pass + 1))
        have=$(count_complete "$split")
        echo "=== SPLIT $split pass=$pass complete=$have/$want K=$K $(date -Is) ==="
        if [ "$have" -ge "$want" ]; then
            echo "SPLIT_COMPLETE $split $have/$want"
            break
        fi
        if [ "$pass" -gt "$MAX_PASSES" ]; then
            echo "SPLIT_INCOMPLETE $split stuck at $have/$want after $pass passes -- see logs"
            break
        fi
        ARGS="$ARGS" bash scripts/run_shards.sh "$split" "$K" || { echo "LAUNCH_FAILED $split"; sleep 60; continue; }
        while :; do
            sleep 60
            ALIVE=$(pgrep -cf "[p]e_rewrite_hi4d.py run --split $split" || true)
            echo "$(date +%H:%M) split=$split alive=$ALIVE complete=$(count_complete "$split")/$want"
            [ "${ALIVE:-0}" -eq 0 ] && break
        done
        sleep 5
    done
done

$PY -B scripts/pe_rewrite_hi4d.py assemble
$PY -B scripts/pe_rewrite_hi4d.py qc --count 24
echo "=== FULL_DONE $(date -Is) ==="
