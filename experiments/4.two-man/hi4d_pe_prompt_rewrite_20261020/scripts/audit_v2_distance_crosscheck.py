#!/usr/bin/env python3
"""Cross-check the distance the remediation injected against the distance the data shows.

`pe_rewrite_hi4d_q4_v2.py` builds a `contact_fact` sentence containing
"{min_dist:.1f} pixels" and feeds it to the rewrite model, so any disagreement between that
number and the true minimum keypoint distance is baked straight into 6,600 prompts.
Compares the bank's own `min_keypoint_distance` with an independent recomputation from
`target_pose_{A,B}_npy`, using both the 18 body points and all points.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'


def pts(path, body_only):
    a = np.load(path)
    if a.ndim == 3:
        a = a.reshape(-1, a.shape[-1])
    a = a[~(a == 0).all(axis=1)]
    if body_only:
        a = a[:18]
    return a[:, :2]


def mindist(pa, pb):
    if len(pa) == 0 or len(pb) == 0:
        return None
    return float(np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2).min())


def main():
    index = {}
    for split in ('test', 'val', 'train'):
        for line in (PAIRS_ROOT / f'pairs_1500_{split}.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            index[(split, r['pair'], r['action'], r['camera_id'],
                   r['source_frame_id'], r['target_frame_id'])] = r

    rows = []
    for split in ('test', 'val', 'train'):
        for line in (EXP / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl').read_text(
                encoding='utf-8').splitlines():
            if line.strip():
                rows.append(json.loads(line))

    diffs = []
    bands = {'agree_le2': 0, 'd2_10': 0, 'd10_30': 0, 'd_gt30': 0}
    threshold_flip = 0
    n = 0
    for rec in rows:
        key = (rec['split'], rec['pair'], rec['action'], rec['camera_id'],
               rec['source_frame_id'], rec['target_frame_id'])
        row = index.get(key)
        mine = rec.get('min_keypoint_distance')
        if row is None or mine is None:
            continue
        body = mindist(pts(row['target_pose_A_npy'], True), pts(row['target_pose_B_npy'], True))
        allp = mindist(pts(row['target_pose_A_npy'], False), pts(row['target_pose_B_npy'], False))
        best = min(v for v in (body, allp) if v is not None)
        d = abs(best - float(mine))
        diffs.append(d)
        if d <= 2:
            bands['agree_le2'] += 1
        elif d <= 10:
            bands['d2_10'] += 1
        elif d <= 30:
            bands['d10_30'] += 1
        else:
            bands['d_gt30'] += 1
        # would the injected contact_fact band change?
        def band(v):
            return 'apart' if v > 45 else ('close' if v > 20 else 'contact')
        if band(float(mine)) != band(best):
            threshold_flip += 1
        n += 1

    diffs.sort()
    print('compared:', n)
    print('abs diff  min/median/p90/max:',
          round(diffs[0], 2), round(diffs[len(diffs) // 2], 2),
          round(diffs[len(diffs) * 9 // 10], 2), round(diffs[-1], 2))
    print('bands:', bands)
    print('records whose injected contact band would change with the true distance:',
          threshold_flip, f'({100.0*threshold_flip/max(n,1):.1f}%)')


if __name__ == '__main__':
    main()
