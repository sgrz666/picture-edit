#!/usr/bin/env python3
"""Supplementary checks that need the images again, run over the whole bank.

1. Is "the left person in <image1>" even resolvable? For embracing pairs the two source
   silhouettes overlap, so the side word may not identify a person at all.
2. Does <image2> (the combined dual-person skeleton) actually contain both people? The
   contract calls it the combined layout; if one figure is missing the prompt's spatial
   claim has nothing behind it.

Usage:
  python audit_supplement_20261027.py --out supplement_20261027
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'


def mask_of(path):
    return np.array(Image.open(path).convert('L')) > 10


def ink_of(path):
    array = np.array(Image.open(path).convert('RGB')).astype(np.int32)
    return (array.sum(axis=2) > 60) & (array.max(axis=2) > 40)


def rows(split):
    out = {}
    for line in (PAIRS_ROOT / f'pairs_1500_{split}.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[(row['pair'], row['action'], row['camera_id'],
             row['source_frame_id'], row['target_frame_id'])] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', default='audit_smoke2,audit_full_20261027')
    ap.add_argument('--out', default='supplement_20261027')
    ap.add_argument('--exp-dir', default=str(EXP))
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    items = []
    for d in [x.strip() for x in args.dirs.split(',')]:
        f = Path(args.exp_dir) / 'report' / d / 'audit_items.jsonl'
        if f.is_file():
            items += [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]
    if args.limit:
        items = items[:args.limit]

    cache = {s: rows(s) for s in {it['split'] for it in items}}
    out_dir = Path(args.exp_dir) / 'report' / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    buckets = defaultdict(Counter)
    for it in items:
        row = cache[it['split']][(it['pair'], it['action'], it['camera_id'],
                                  it['source_frame_id'], it['target_frame_id'])]
        src_a, src_b = mask_of(row['source_person_mask_A']), mask_of(row['source_person_mask_B'])
        inter = np.logical_and(src_a, src_b).sum()
        union = np.logical_or(src_a, src_b).sum()
        iou = float(inter) / float(union) if union else 0.0
        cx_a = float(np.nonzero(src_a)[1].mean()) if src_a.any() else None
        cx_b = float(np.nonzero(src_b)[1].mean()) if src_b.any() else None
        src_gap = abs(cx_a - cx_b) if cx_a is not None and cx_b is not None else None

        comb = ink_of(row['target_pose_combined'])
        pose_a, pose_b = ink_of(row['target_pose_A']), ink_of(row['target_pose_B'])
        # how much of each isolated figure survives in the combined rendering
        cov_a = float(np.logical_and(comb, pose_a).sum()) / max(float(pose_a.sum()), 1.0)
        cov_b = float(np.logical_and(comb, pose_b).sum()) / max(float(pose_b.sum()), 1.0)

        src_band = ('lt_20px' if src_gap is None or src_gap < 20 else
                    '20_50px' if src_gap < 50 else '50_120px' if src_gap < 120 else 'gt_120px')
        iou_band = ('lt_0.05' if iou < 0.05 else '0.05_0.2' if iou < 0.2 else
                    '0.2_0.4' if iou < 0.4 else 'gt_0.4')
        comb_band = ('both' if min(cov_a, cov_b) > 0.5 else
                     'one_dominant' if max(cov_a, cov_b) > 0.5 else 'neither')
        records.append({'pair_id': it['pair_id'], 'split': it['split'], 'family': it['family'],
                        'verdict': it['verdict']['slot3_matches_contract'],
                        'src_gap': None if src_gap is None else round(src_gap, 1),
                        'src_iou': round(iou, 4), 'cov_a': round(cov_a, 3), 'cov_b': round(cov_b, 3),
                        'src_band': src_band, 'iou_band': iou_band, 'comb_band': comb_band})
        buckets['src_gap'][src_band] += 1
        buckets['src_iou'][iou_band] += 1
        buckets['combined'][comb_band] += 1
        if len(records) % 1000 == 0:
            print(f'{len(records)}/{len(items)}', flush=True)

    with open(out_dir / 'supplement_items.jsonl', 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    summary = {'n': len(records), 'bands': {k: dict(v) for k, v in buckets.items()}}
    gaps = sorted(r['src_gap'] for r in records if r['src_gap'] is not None)
    summary['src_gap_median'] = gaps[len(gaps) // 2]
    summary['src_gap_p10'] = gaps[len(gaps) // 10]
    ious = sorted(r['src_iou'] for r in records)
    summary['src_iou_median'] = ious[len(ious) // 2]
    summary['src_iou_p90'] = ious[len(ious) * 9 // 10]
    by_family = defaultdict(Counter)
    for r in records:
        by_family[r['family']]['combined_' + r['comb_band']] += 1
        by_family[r['family']]['gap_' + r['src_band']] += 1
    summary['by_family'] = {k: dict(v) for k, v in by_family.items()}
    (out_dir / 'supplement_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    print('WROTE', out_dir, flush=True)


if __name__ == '__main__':
    main()
