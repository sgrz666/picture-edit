#!/usr/bin/env bash
# 清理本次审计在远端 /tmp 留下的扫描索引与临时脚本（保留 .cleanup_log_* 审计日志）
set -uo pipefail
for f in /tmp/name_size_index.txt /tmp/mirror_name_size.txt \
         /tmp/remote_disk_audit_20261221.sh /tmp/remote_du_sub_20261221.sh \
         /tmp/remote_ckpt_inv_20261221.sh /tmp/remote_grep_refs_20261221.sh \
         /tmp/remote_measure_cand_20261221.sh /tmp/remote_verify_tar_20261221.sh \
         /tmp/remote_foundhand_check_20261221.sh /tmp/remote_bfs_twin_20261221.sh \
         /tmp/remote_check_links_20261221.sh /tmp/remote_kill_stale_find_20261221.sh \
         /tmp/remote_run_cleanup_20261221.sh /tmp/remote_verify_after_20261221.sh; do
  [ -e "$f" ] && rm -f -- "$f" && echo "removed $f"
done
echo
echo "=== 保留的审计日志 ==="
ls -la /data/shangguanrz/.cleanup_log_*.txt 2>/dev/null
echo
echo "=== 最终磁盘 ==="
df -h /data
echo
echo "=== 本人目录当前一级占用（前 12） ==="
cd /data/shangguanrz && ls -1A | xargs -P 12 -I{} du -sm '{}' 2>/dev/null | sort -rn | head -12
