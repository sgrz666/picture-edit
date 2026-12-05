#!/usr/bin/env python3
"""Does <image2> encode identity by colour, and does any prompt use that signal?

The combined skeleton renders each tracked person in its own colour. If the colour is
A=red / B=blue consistently, the generator already has an identity cue in <image2> that the
prompts never mention.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'


def hue_centroids(path):
    array = np.array(Image.open(path).convert('RGB')).astype(np.int16)
    r, g, b = array[:, :, 0], array[:, :, 1], array[:, :, 2]
    ink = (r + g + b) > 90
    red = ink & (r > 120) & (r - np.maximum(g, b) > 50)
    blue = ink & (b > 120) & (b - np.maximum(r, g) > 50)
    out = {}
    for name, mask in (('red', red), ('blue', blue), ('other', ink & ~red & ~blue)):
        ys, xs = np.nonzero(mask)
        out[name] = {'cx': float(xs.mean()) if xs.size else None, 'px': int(xs.size)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=300)
    ap.add_argument('--exp-dir', default=str(EXP))
    args = ap.parse_args()

    items = [json.loads(l) for l in (Path(args.exp_dir) / 'report' / 'prompt_audit_20261027'
                                     / 'audit_items_scored.jsonl').read_text(encoding='utf-8')
             .splitlines() if l.strip()]
    items = [it for it in items if it['split'] == args.split][:args.limit]

    index = {}
    for line in (PAIRS_ROOT / f'pairs_1500_{args.split}.jsonl').read_text(encoding='utf-8')\
            .splitlines():
        if not line.strip():
            continue
        cand = json.loads(line)
        index[(cand['pair'], cand['action'], cand['camera_id'], cand['source_frame_id'],
               cand['target_frame_id'])] = cand

    table = Counter()
    used_in_prompt = 0
    for it in items:
        key = (it['pair'], it['action'], it['camera_id'], it['source_frame_id'],
               it['target_frame_id'])
        row = index.get(key)
        if row is None:
            table['join_miss'] += 1
            continue
        cent = hue_centroids(row['target_pose_combined'])
        a_cx = it['geometry']['tgt_cx']['A']
        b_cx = it['geometry']['tgt_cx']['B']
        if cent['red']['cx'] is None or cent['blue']['cx'] is None:
            table['one_colour_missing'] += 1
            continue
        red_is_a = abs(cent['red']['cx'] - a_cx) < abs(cent['red']['cx'] - b_cx)
        table['red_is_A' if red_is_a else 'red_is_B'] += 1
        table['ink_is_two_colours' if cent['other']['px'] < 0.1 * (cent['red']['px'] + cent['blue']['px'])
              else 'lots_of_uncoloured_ink'] += 1
        if re.search(r'\b(?:red|blue)\b[^.]{0,30}skeleton|skeleton[^.]{0,30}\b(?:red|blue)\b',
                     it['prompt_inference'], re.I):
            used_in_prompt += 1
    table['prompt_uses_colour_cue'] = used_in_prompt
    table['n'] = len(items)
    print(json.dumps(dict(table), indent=2))


if __name__ == '__main__':
    main()
