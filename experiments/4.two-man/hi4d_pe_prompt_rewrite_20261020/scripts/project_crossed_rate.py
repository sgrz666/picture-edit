"""Project the final `is_crossed` share for the whole train pool, the way the worker computes it.

Not a shortcut: is_crossed is "the person who is on the LEFT IN THE SOURCE FRAME ends up on the
RIGHT in the target frame", so it needs the source order first. That is exactly what
pe_rewrite_hi4d_q4_v2.py does -- source order from the 512-wide source masks, then the two
identities' target keypoint centroids.
"""
import collections
import glob as G
import json
import os
import sys

import numpy as np

MANIFEST = ('/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/'
            'final_manifests/pairs_1500_train.jsonl')
RECORDS = ('/home/shangguanrz/project/pic-edit/experiments/4.two-man/'
           'hi4d_pe_prompt_rewrite_20261020/v3_plan_a/records/train')


def centroid_x(path):
    if not path or not os.path.exists(str(path)):
        return None
    if str(path).endswith('.png'):
        from PIL import Image
        a = np.asarray(Image.open(str(path)).convert('L'))
        _r, cols = np.nonzero(a > 10)
        return float(cols.mean()) if cols.size else None
    a = np.load(str(path))
    if a.ndim == 3:
        a = a.reshape(-1, a.shape[-1])
    a = a[:18]
    a = a[~(a == 0).all(axis=1)]
    return float(a[:, 0].mean()) if len(a) else None


def main():
    done = set()
    for f in G.glob(RECORDS + '/*.json'):
        try:
            r = json.load(open(f))
            # join on the fields themselves, never on a hand-formatted id string: a padding
            # difference would silently report every row as "pending".
            done.add((str(r['pair']), r['action'], str(r['camera_id']),
                      int(r['source_frame_id']), int(r['target_frame_id'])))
        except Exception:
            pass
    c = collections.Counter()
    fam_all = collections.Counter()
    fam_pending = collections.Counter()
    for line in open(MANIFEST):
        if not line.strip():
            continue
        r = json.loads(line)
        c['pool'] += 1
        a_src = centroid_x(r.get('source_person_mask_A'))
        b_src = centroid_x(r.get('source_person_mask_B'))
        if a_src is None or b_src is None:
            c['no_source_order'] += 1
            continue
        gap = abs(a_src - b_src)
        if gap < 20.0:                      # the bank's own unresolvable cut, 512-wide
            c['source_unresolvable'] += 1
            continue
        left = 'A' if a_src < b_src else 'B'
        right = 'B' if left == 'A' else 'A'
        p1 = centroid_x(r.get(f'target_pose_{left}_npy'))
        p2 = centroid_x(r.get(f'target_pose_{right}_npy'))
        if p1 is None or p2 is None:
            c['no_target_npy'] += 1
            continue
        crossed = p1 > p2
        key = (str(r['pair']), r['action'], str(r['camera_id']),
               int(r['source_frame_id']), int(r['target_frame_id']))
        is_done = key in done
        c['evaluated'] += 1
        c['crossed_' + ('done' if is_done else 'pending')] += crossed
        c['crossed_total'] += crossed
        if crossed:
            fam_all[r['action']] += 1
            if not is_done:
                fam_pending[r['action']] += 1
    print(json.dumps(dict(sorted(c.items())), indent=1))
    rate = 100.0 * c['crossed_total'] / max(1, c['evaluated'])
    print('projected crossed share over the evaluated pool: %.1f%%' % rate)
    print('crossed by family (whole pool):', fam_all.most_common(10))
    print('crossed still to come (pending rows):', sum(fam_pending.values()),
          dict(fam_pending.most_common(6)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
