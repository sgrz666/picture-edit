#!/usr/bin/env python3
"""Which tracked person does native geometry slot 0 (== <image3>) hold?

The remediated prompts assert "<image3> guides person 1 on the left in <image1>", and the
rewrite fed the source-left actor's skeleton into that slot. But the training condition is
assembled from the native geometry cache as slots 0/1
(`assemble_qwen21_fixedpair_v5.py`: person_0_pose -> image3). If slot 0 is tracked identity A
rather than "the source-left person", then for every pair whose left_actor is B the new
sentence is false again -- while the remediation audit reports 0% inverted.

Prints the geometry record structure once, then for sampled pairs the manifest-side
centroids of tracked A and B so the slot<->identity map can be read from disk.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'
BANK = EXP / 'prompts/hi4d_train_prompts_v2.jsonl'


def summarize(obj, depth=0, key=''):
    pad = '  ' * depth
    if isinstance(obj, dict):
        print(f'{pad}{key}: dict keys={list(obj)[:14]}')
        if depth < 2:
            for k, v in list(obj.items())[:14]:
                summarize(v, depth + 1, k)
    elif isinstance(obj, list):
        try:
            arr = np.asarray(obj, dtype=np.float32)
        except Exception:
            print(f'{pad}{key}: list len={len(obj)} (non-numeric)')
            return
        print(f'{pad}{key}: list len={len(obj)} shape={arr.shape}')
        if arr.ndim >= 2 and arr.shape[-1] >= 2:
            flat = arr.reshape(-1, arr.shape[-1])
            valid = flat[~(flat[:, :2] == 0).all(axis=1)]
            if len(valid):
                print(f'{pad}  centroid_x={valid[:, 0].mean():.1f} '
                      f'centroid_y={valid[:, 1].mean():.1f} n={len(valid)}')
    else:
        print(f'{pad}{key}: {str(obj)[:120]}')


def npy_cx(path):
    a = np.load(path)
    if a.ndim == 3:
        a = a.reshape(-1, a.shape[-1])
    body = a[:18]
    body = body[~(body == 0).all(axis=1)]
    return round(float(body[:, 0].mean()), 1) if len(body) else None


def main():
    geometries = sorted(ROOT.glob('experiments/**/geometry_v3_v3/pairs.jsonl')) + \
        sorted(Path('/data/shangguanrz').glob('**/geometry_v3_v3/pairs.jsonl'))
    print('geometry candidates:', [str(g) for g in geometries[:6]])
    if geometries:
        rows = [json.loads(l) for l in geometries[0].read_text(encoding='utf-8').splitlines()
                if l.strip()]
        print('geometry rows:', len(rows))
        summarize(rows[0], 0, 'row[0]')

    manifest = {}
    for line in (PAIRS_ROOT / 'pairs_1500_train.jsonl').read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        manifest[(row['pair'], row['action'], row['camera_id'],
                  row['source_frame_id'], row['target_frame_id'])] = row

    bank = [json.loads(l) for l in BANK.read_text(encoding='utf-8').splitlines() if l.strip()]
    by_actor = {}
    for r in bank:
        by_actor.setdefault(r['left_actor'], []).append(r)
    print()
    for actor in ('A', 'B'):
        pool = by_actor.get(actor, [])
        print(f'=== left_actor == {actor}: {len(pool)} / {len(bank)} train pairs')
        for rec in pool[:3]:
            key = (rec['pair'], rec['action'], rec['camera_id'],
                   rec['source_frame_id'], rec['target_frame_id'])
            row = manifest.get(key)
            if row is None:
                print(f'  {rec["pair_id"]}: manifest row missing')
                continue
            print(f'  {rec["pair_id"]}  tracked cx: A={npy_cx(row["target_pose_A_npy"])} '
                  f'B={npy_cx(row["target_pose_B_npy"])}  '
                  f'src_mask_cx A/B from bank geometry not stored here')
            if geometries:
                hit = [g for g in rows if rec['sequence_id'] in json.dumps(g)]
                print(f'    geometry rows for this sequence: {len(hit)}')
                if hit:
                    summarize(hit[0], 2, 'geom')


if __name__ == '__main__':
    main()
