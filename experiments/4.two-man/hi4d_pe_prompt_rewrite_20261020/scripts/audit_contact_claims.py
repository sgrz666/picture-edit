#!/usr/bin/env python3
"""Does the prompt's contact claim match the target geometry?

A human pass over the review batches found prompts that describe the *source* embrace
("arms interlocked exactly as in <image1>") for pairs whose target skeletons are apart, and
prompts that invent "mutual back-to-back contact" for a target 190 px apart. Both are
decidable at scale: the minimum keypoint distance between tracked person A and tracked
person B in the target frame says whether the two bodies touch, independently of the
manifest's own `target_is_contact` flag -- which this script also cross-checks.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'

CONTACT_CLAIM = re.compile(
    r'\bhug\w*|\bembrac\w*|wrap(?:s|ped)? around|arms? (?:around|wrapped around|linked|interlocked)'
    r'|\bholding (?:him|her|the other|each other)|hold(?:s|ing)? each other'
    r'|\blean(?:s|ing)? against|\bpressed against|\bback-to-back|\bforeheads?\b'
    r'|hand (?:on|resting on|placed on|gripping) (?:his|her|the other)'
    r'|arms? (?:around|across) (?:his|her|the (?:other|partner))|piggyback|clutch(?:es)? '
    r'(?:him|her)|embrace', re.I)
NO_CONTACT = re.compile(
    r'no (?:body |physical |any )?contact|without (?:touching|contact)|stand(?:s|ing)? apart'
    r'|clear (?:gap|separation)|gap between|remain separated|not touching|at a (?:slight )?distance',
    re.I)
SOURCE_COPY = re.compile(r'exactly as in <image1>|as in <image1>|same as (?:the )?source|'
                         r'as (?:they|the two) (?:are|stand) in <image1>|preserv\w+ the (?:current|existing) (?:embrace|hug)', re.I)


def min_distance(a, b):
    pa = a[:, :2]
    pb = b[:, :2]
    pa = pa[~(pa == 0).all(axis=1)]
    pb = pb[~(pb == 0).all(axis=1)]
    if len(pa) == 0 or len(pb) == 0:
        return None
    d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
    return float(d.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp-dir', default=str(EXP))
    ap.add_argument('--out', default='contact_20261027')
    ap.add_argument('--touch-threshold', type=float, default=16.0)
    ap.add_argument('--scored', default='report/prompt_audit_20261027/audit_items_scored.jsonl')
    args = ap.parse_args()

    index = {}
    for split in ('test', 'val', 'train'):
        for line in (PAIRS_ROOT / f'pairs_1500_{split}.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            index[(split, row['pair'], row['action'], row['camera_id'],
                   row['source_frame_id'], row['target_frame_id'])] = row

    items = [json.loads(l) for l in (Path(args.exp_dir) / args.scored).read_text(encoding='utf-8')
             .splitlines() if l.strip()]

    out_dir = Path(args.exp_dir) / 'report' / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    table = Counter()
    by_family = defaultdict(Counter)
    rows = []
    misses = 0
    for it in items:
        key = (it['split'], it['pair'], it['action'], it['camera_id'],
               it['source_frame_id'], it['target_frame_id'])
        row = index.get(key)
        if row is None:
            misses += 1
            continue
        a = np.load(row['target_pose_A_npy'])
        b = np.load(row['target_pose_B_npy'])
        d = min_distance(a, b)
        if d is None:
            table['distance_unmeasurable'] += 1
            continue
        touches = d <= args.touch_threshold
        body = it['prompt_stripped']
        claims_contact = bool(CONTACT_CLAIM.search(body))
        claims_apart = bool(NO_CONTACT.search(body))
        copies_source = bool(SOURCE_COPY.search(it['prompt_inference']))

        if touches and not claims_contact:
            v = 'contact_missing'
        elif (not touches) and claims_contact and not claims_apart:
            v = 'contact_invented'
        elif touches and claims_apart:
            v = 'apart_claimed_but_touching'
        elif (not touches) and claims_apart:
            v = 'ok_apart'
        else:
            v = 'ok_contact'
        if copies_source:
            v += '+source_copy'
        table[v] += 1
        by_family[it['family']][v] += 1
        flag = bool(row.get('target_is_contact'))
        table[f'flag_{flag}_vs_geom_{touches}'] += 1
        if copies_source:
            table['source_copy_total'] += 1
        m = (CONTACT_CLAIM.search(body) or NO_CONTACT.search(body)
             or SOURCE_COPY.search(it['prompt_inference']))
        rows.append({'pair_id': it['pair_id'], 'split': it['split'], 'family': it['family'],
                     'action': it['action'], 'min_kp_distance_px': round(d, 1),
                     'geom_touches': touches, 'flag_is_contact': flag,
                     'claims_contact': claims_contact, 'claims_apart': claims_apart,
                     'copies_source': copies_source, 'verdict': v,
                     'side_verdict': it.get('verdict2'),
                     'snippet': m.group(0) if m else None})

    summary = {'n': len(rows), 'index_misses': misses,
               'touch_threshold_px': args.touch_threshold,
               'verdicts': dict(table), 'by_family': {k: dict(v) for k, v in by_family.items()}}
    dists = sorted(r['min_kp_distance_px'] for r in rows)
    summary['distance_min'] = dists[0]
    summary['distance_median'] = dists[len(dists) // 2]
    summary['distance_p90'] = dists[len(dists) * 9 // 10]
    summary['distance_max'] = dists[-1]
    (out_dir / 'contact_items.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    (out_dir / 'contact_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2)[:5000])
    print('WROTE', out_dir)


if __name__ == '__main__':
    main()
