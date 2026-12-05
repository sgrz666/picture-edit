#!/usr/bin/env bash
# sg 常规同步脚本(受控):mixed reset 不物化幻影产物;投递新文件;差异文件备份后覆盖。
set -euo pipefail
cd /home/shangguanrz/project/pic-edit
BK=/data/shangguanrz/pic-edit-cleanup-20261120
LOG=$BK/sync_20261122.log

PRE=$(git rev-parse HEAD)
{ echo "=== $(date -Is) sync start, pre=$PRE ==="; } >> "$LOG"

git fetch origin 2>&1 | tail -1
TARGET=$(git rev-parse origin/main)
echo "target=$TARGET" >> "$LOG"
git branch -f backup/sg-pre-sync-20261122 "$PRE"

git reset -q "$TARGET"

git ls-files --deleted | sort > /tmp/deliver.txt
echo "deliver=$(wc -l < /tmp/deliver.txt)" >> "$LOG"
if [ -s /tmp/deliver.txt ]; then
  xargs -a /tmp/deliver.txt -d '\n' -r git checkout -q -- || true
fi

: > /tmp/over.txt
git status --porcelain | awk '$1=="M"{print $2}' | sort > /tmp/mfiles.txt
while IFS= read -r f; do
  [ -z "$f" ] && continue
  [ -f "$f" ] || continue
  if ! git cat-file blob "origin/main:$f" 2>/dev/null | cmp -s - "$f"; then
    echo "$f" >> /tmp/over.txt
    mkdir -p "$BK/pre_sync_backup_20261122/$(dirname "$f")"
    cp "$f" "$BK/pre_sync_backup_20261122/$f"
  fi
done < /tmp/mfiles.txt
echo "overwrite=$(wc -l < /tmp/over.txt)" >> "$LOG"
if [ -s /tmp/over.txt ]; then
  xargs -a /tmp/over.txt -d '\n' -r git checkout -q -- || true
fi

git status --porcelain | awk '$1=="M"{print $2}' > /tmp/mleft.txt
while IFS= read -r line; do
  f="$line"
  [ -f "$f" ] || continue
  if git cat-file blob "origin/main:$f" 2>/dev/null | cmp -s - "$f"; then
    chmod 644 "$f"
  fi
done < /tmp/mleft.txt

{
  echo "=== $(date -Is) done ==="
  git log --oneline -1
  git rev-parse origin/main
  git status --short | cut -c1-2 | sort | uniq -c
  git status --short | head -8
} >> "$LOG" 2> /dev/null || true
tail -15 "$LOG"
