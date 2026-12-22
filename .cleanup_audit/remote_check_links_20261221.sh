#!/usr/bin/env bash
# 只读：检查仓库 data/ 下是否存在悬空软链（目标已被改名或删除）
set -uo pipefail
echo "=== /data/shangguanrz 下的链接目标检查 ==="
for p in /data/shangguanrz/pic-edit-datasets /data/shangguanrz/pic-edit-caches \
         /data/shangguanrz/route_c_prompt_planner /data/shangguanrz/HIA \
         /data/shangguanrz/dataset_samples /data/shangguanrz/tools; do
  if [ -e "$p" ]; then echo "OK       $p"; else echo "DANGLING $p"; fi
done
echo
echo "=== 仓库 data/ 目录悬空软链 ==="
for l in /home/shangguanrz/project/pic-edit/data/*; do
  if [ -L "$l" ]; then
    if [ -e "$l" ]; then
      echo "OK       $l -> $(readlink "$l")"
    else
      echo "DANGLING $l -> $(readlink "$l")"
    fi
  fi
done
echo
echo "=== 仓库 datasets/ 目录悬空软链 ==="
for l in /home/shangguanrz/project/pic-edit/datasets/*; do
  if [ -L "$l" ]; then
    if [ -e "$l" ]; then
      echo "OK       $l -> $(readlink "$l")"
    else
      echo "DANGLING $l -> $(readlink "$l")"
    fi
  fi
done
