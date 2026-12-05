#!/usr/bin/env bash
# 离线同步(网络断时):装增量包 → 本地更新 origin/main 引用 → 受控同步到该引用。
set -euo pipefail
cd /home/shangguanrz/project/pic-edit
BK=/data/shangguanrz/pic-edit-cleanup-20261120
LOG=$BK/sync_20261122.log
TARGET=8e278ba6

PRE=$(git rev-parse HEAD)
{ echo "=== $(date -Is) offline sync start, pre=$PRE ==="; } >> "$LOG"

git index-pack /tmp/delta_8e278ba6.pack
mv -f /tmp/delta_8e278ba6.pack /tmp/delta_8e278ba6.idx .git/objects/pack/
git update-ref refs/remotes/origin/main "$TARGET"
echo "origin/main -> $(git rev-parse origin/main)" >> "$LOG"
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
  echo "=== $(date -Is) offline sync done ==="
  git log --oneline -1
  git rev-parse origin/main
  git status --short | cut -c1-2 | sort | uniq -c
  git status --short | head -8
} >> "$LOG" 2>/dev/null || true
tail -15 "$LOG"
