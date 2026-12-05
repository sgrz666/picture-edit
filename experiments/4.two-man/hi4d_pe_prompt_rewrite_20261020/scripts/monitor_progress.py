#!/usr/bin/env python3
"""Quick progress report for Hi4D 3-worker Q4 Prompt Rewrite V2."""

import json
from pathlib import Path
import time
import subprocess

EXP_DIR = Path(__file__).resolve().parents[1]
PAIRS_ROOT = Path('/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/final_manifests')
RECORDS_ROOT = EXP_DIR / 'records'

TARGETS = {
    'test': 600,
    'val': 600,
    'train': 5400,
}

SCHEMA = 'hi4d_pei2i_q4_plan_a_v2'

def main():
    print("=" * 70)
    print("HI4D 3-WORKER PROMPT REWRITE V2 (REMEDIATION) PROGRESS")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    total_done = 0
    total_target = sum(TARGETS.values())

    recent_latencies = []

    for split, target in TARGETS.items():
        sp_dir = RECORDS_ROOT / split
        if not sp_dir.is_dir():
            print(f"[{split:5s}] 0 / {target:4d} (0.0%) - not started")
            continue
        
        recs = list(sp_dir.glob('*.json'))
        complete_recs = []
        for r in recs:
            try:
                d = json.loads(r.read_text(encoding='utf-8'))
                if d.get('status') == 'complete' and d.get('schema') == SCHEMA:
                    complete_recs.append(d)
                    if 'seconds' in d:
                        recent_latencies.append(d['seconds'])
            except Exception:
                pass
        
        cnt = len(complete_recs)
        pct = (cnt / target * 100) if target else 0
        total_done += cnt
        bar_len = 25
        filled = int(bar_len * cnt / target) if target else 0
        bar = '#' * filled + '-' * (bar_len - filled)
        print(f"[{split:5s}] [{bar}] {cnt:4d} / {target:4d} ({pct:5.1f}%)")

    total_pct = total_done / total_target * 100
    print("-" * 70)
    print(f"TOTAL V2 PROGRESS: {total_done} / {total_target} ({total_pct:.1f}%)")

    if recent_latencies:
        avg_sec = sum(recent_latencies[-50:]) / len(recent_latencies[-50:])
        throughput = 3.0 / avg_sec if avg_sec > 0 else 0
        remain = total_target - total_done
        eta_sec = remain / throughput if throughput > 0 else 0
        eta_min = eta_sec / 60
        print(f"Recent Avg Latency / Worker: {avg_sec:.2f}s | Cluster Throughput: {throughput:.2f} pairs/sec")
        print(f"Estimated Time Remaining: {eta_min:.1f} minutes ({eta_sec/3600:.2f} hours)")
    
    print("-" * 70)
    # Check active workers
    try:
        out = subprocess.check_output(['pgrep', '-a', '-f', 'pe_rewrite_hi4d_q4_v2.py run']).decode()
        workers = [line for line in out.splitlines() if line.strip()]
        print(f"Active Worker Processes: {len(workers)}")
        for w in workers:
            print(f"  {w}")
    except subprocess.CalledProcessError:
        print("Active Worker Processes: 0 (No active workers)")
    print("=" * 70)

if __name__ == '__main__':
    main()
