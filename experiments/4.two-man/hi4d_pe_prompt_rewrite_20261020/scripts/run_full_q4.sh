#!/bin/bash
# Full multi-split pass across Hi4D (test 600 -> val 600 -> train 5400) with K=5 concurrent workers.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

PY=${PY:-/home/shangguanrz/nihaochen/envs/qwen21/bin/python}
PAIRS_ROOT="/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/final_manifests"
K=${K:-5}
SPLITS=${SPLITS:-test val train}

count_complete() {
    grep -l 'status.*complete' "records/$1"/*.json 2>/dev/null | wc -l
}

echo "=== START HI4D FULL Q4 REWRITE RUN (K=$K workers) $(date -Is) ==="

for split in $SPLITS; do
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
        
        bash scripts/run_shards_q4.sh "$split" "$K" || { echo "LAUNCH_FAILED $split"; sleep 30; continue; }
        
        while :; do
            sleep 30
            ALIVE=$(pgrep -cf "[p]e_rewrite_hi4d_q4.py run --split $split" || true)
            echo "$(date +%H:%M) split=$split alive=$ALIVE complete=$(count_complete "$split")/$want"
            [ "${ALIVE:-0}" -eq 0 ] && break
        done
        sleep 5
    done
done

echo "=== ALL SPLITS COMPLETE! ASSEMBLING AND GENERATING QC REPORT... ==="
$PY -B scripts/pe_rewrite_hi4d_q4.py assemble
$PY -B scripts/pe_rewrite_hi4d_q4.py qc --count 24
echo "=== FULL_DONE $(date -Is) ==="
