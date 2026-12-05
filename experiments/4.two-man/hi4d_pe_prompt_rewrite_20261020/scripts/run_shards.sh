#!/bin/bash
# Launch K co-resident PE workers over one split of Hi4D.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PY=/home/shangguanrz/nihaochen/envs/qwen21/bin/python
SPLIT=${1:?usage: run_shards.sh <split> <count>}
COUNT=${2:?usage: run_shards.sh <split> <count>}
ARGS=${ARGS:---no-thinking}
mkdir -p logs
if pgrep -f "[p]e_rewrite_hi4d.py run" > /dev/null; then
    echo "REFUSING: PE workers for Hi4D are already running:"
    pgrep -af "[p]e_rewrite_hi4d.py run"
    exit 1
fi
for index in $(seq 0 $((COUNT - 1))); do
    LOG=logs/${SPLIT}_shard${index}_$(date +%Y%m%d_%H%M%S).log
    echo "start shard $index/$COUNT -> $LOG"
    setsid nohup $PY -B scripts/pe_rewrite_hi4d.py run --split "$SPLIT" \
        --shard-index "$index" --shard-count "$COUNT" $ARGS > "$LOG" 2>&1 < /dev/null &
done
echo "LAUNCHED $COUNT workers for split=$SPLIT; watch logs/${SPLIT}_shard*.log"
