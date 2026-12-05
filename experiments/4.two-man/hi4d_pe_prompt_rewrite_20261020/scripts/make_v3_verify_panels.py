#!/usr/bin/env python3
"""Build verification panels for the v3 records.

The structural gate proves `<image3>` is fed the source-left identity. What it cannot see is
whether the *words* the rewrite model produced actually describe that skeleton. These panels
put the two claims side by side:

  tile 3 = the skeleton that is now fed as <image3>  (pose_{left_actor})
  tile 4 = the skeleton fed as <image4>              (pose_{right_actor})

so a reader can bind the prompt's Person-1 sentence to one of them without knowing the
internal A/B naming.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'


def mask_centroid(path):
    array = np.array(Image.open(str(path)).convert('L')) > 10
    _rows, cols = np.nonzero(array)
    return float(cols.mean()) if cols.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp-dir', default=str(EXP))
    ap.add_argument('--n', type=int, default=72)
    ap.add_argument('--out', default='v3_verify')
    ap.add_argument('--from-conditions', default=None,
                    help='directory holding the assembled *_person_0_pose.png / *_person_1_pose.png '
                         '/ *_combined_pose.png files. Without it, tiles 3/4/5 show the dataset\'s '
                         'own skeleton assets, which are NOT the images fed to the generator: the '
                         'fed guides are rendered by render_poseguide with a 12-colour limb palette, '
                         'so colour words in a prompt read differently on the two. Each tile is '
                         'labelled with whichever source was used.')
    ap.add_argument('--split', default='any', choices=('any', 'test', 'val', 'train'),
                    help='restrict the sample to one split; the earlier batches covered only '
                         'test/val, while train is 5,400 of the 6,600 rows the model trains on')
    args = ap.parse_args()

    root = Path(args.exp_dir)
    recs = []
    splits = ('test', 'val', 'train') if args.split == 'any' else (args.split,)
    for split in splits:
        for f in sorted((root / 'records' / split).glob('*.json')):
            try:
                d = json.loads(f.read_text(encoding='utf-8'))
            except Exception:
                continue
            if d.get('status') == 'complete':
                recs.append(d)
    if not recs:
        print('no complete records yet')
        return

    index = {}
    for split in ('test', 'val', 'train'):
        path = PAIRS_ROOT / f'pairs_1500_{split}.jsonl'
        if not path.is_file():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            index[(split, r['pair'], r['action'], r['camera_id'],
                   r['source_frame_id'], r['target_frame_id'])] = r

    # stratify by (left_actor, family) so both orderings and every activity get looked at
    groups = defaultdict(list)
    for d in recs:
        groups[(d.get('left_actor'), d.get('action', '')[:8])].append(d)
    rng = random.Random(11)
    picked = []
    per = max(1, args.n // max(len(groups), 1))
    for key in sorted(groups, key=str):
        picked += rng.sample(groups[key], min(per, len(groups[key])))
    if len(picked) < args.n:
        chosen = {d['pair_id'] for d in picked}
        rest = [d for d in recs if d['pair_id'] not in chosen]
        picked += rng.sample(rest, min(args.n - len(picked), len(rest)))
    picked = picked[:args.n]

    out_dir = root / args.out
    (out_dir / 'panels').mkdir(parents=True, exist_ok=True)
    manifest = []
    for d in picked:
        key = (d['split'], d['pair'], d['action'], d['camera_id'],
               d['source_frame_id'], d['target_frame_id'])
        row = index.get(key)
        if row is None:
            continue
        left = d['left_actor']
        right = 'B' if left == 'A' else 'A'
        src = Image.open(row['source_rgb']).convert('RGB')
        draw = ImageDraw.Draw(src)
        for person, colour in (('A', (255, 60, 60)), ('B', (60, 120, 255))):
            array = np.array(Image.open(row[f'source_person_mask_{person}']).convert('L')) > 10
            ys, xs = np.nonzero(array)
            if xs.size:
                cx, cy = int(xs.mean()), int(ys.mean())
                draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], outline=colour, width=6)
                draw.text((cx - 8, cy - 42), person, fill=colour)
        cond_dir = Path(args.from_conditions) if args.from_conditions else None

        def tile_source(kind, asset):
            """Prefer the file the generator was actually handed; fall back to the dataset asset."""
            if cond_dir is not None:
                candidate = cond_dir / f"{d['pair_id']}_{kind}.png"
                if candidate.exists():
                    return Image.open(candidate).convert('RGB'), f'fed {kind}'
            return Image.open(row[asset]).convert('RGB'), 'dataset asset'

        p3, s3 = tile_source('person_0_pose', f'target_pose_{left}')
        p4, s4 = tile_source('person_1_pose', f'target_pose_{right}')
        p5, s5 = tile_source('combined_pose', 'target_pose_combined')
        tiles = [(src, '1 source (A=red circle, B=blue circle)'),
                 (Image.open(row['target_rgb']).convert('RGB'), '2 target GT (hidden from model)'),
                 (p3, f'3 = <image3> fed to generator (pose_{left}) [{s3}]'),
                 (p4, f'4 = <image4> fed to generator (pose_{right}) [{s4}]'),
                 (p5, f'5 = <image2> combined [{s5}]')]
        tile = 256
        header = 96
        sheet = Image.new('RGB', (tile * len(tiles), tile + header), 'white')
        sd = ImageDraw.Draw(sheet)
        for i, (im, lab) in enumerate(tiles):
            sheet.paste(im.resize((tile, tile)), (i * tile, header))
            sd.text((i * tile + 4, 6), lab, fill='black')
        sd.text((4, 26), f"{d['pair_id']}  action={d['action']}  left_actor={left}  "
                        f"crossed={d.get('is_crossed')}  mindist={d.get('min_keypoint_distance')}  "
                        f"ambiguous={d.get('side_ambiguous')}", fill='black')
        sd.text((4, 44), f"src cx A={mask_centroid(row['source_person_mask_A']) and round(mask_centroid(row['source_person_mask_A']),1)}"
                         f" B={mask_centroid(row['source_person_mask_B']) and round(mask_centroid(row['source_person_mask_B']),1)}"
                         f"  words={len(d['compiled_prompt_inference'].split())}", fill='black')
        sd.text((4, 62), f"v3 gate verdict: slot0={left} == measured source-left (recomputed at "
                         f"assembly); this panel asks whether the WORDS match tile 3/4", fill='black')
        name = f"{d['split']}_{d['pair_id']}.png"
        sheet.save(out_dir / 'panels' / name)
        manifest.append({'pair_id': d['pair_id'], 'split': d['split'], 'family': d['action'],
                         'left_actor': left, 'side_ambiguous': d.get('side_ambiguous'),
                         'is_crossed': d.get('is_crossed'),
                         'min_keypoint_distance': d.get('min_keypoint_distance'),
                         'words': len(d['compiled_prompt_inference'].split()),
                         'panel': f'{args.out}/panels/{name}',
                         'prompt_for_generator': d['compiled_prompt_inference']})

    batch = 24
    for b in range(0, len(manifest), batch):
        chunk = manifest[b:b + batch]
        for i, m in enumerate(chunk, start=1):
            m['n'] = i
        (out_dir / f'verify_batch_{b // batch + 1}.json').write_text(
            json.dumps(chunk, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'verify_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                                  encoding='utf-8')
    print('panels written:', len(manifest), 'batches:', (len(manifest) + batch - 1) // batch)
    print('left_actor mix:', {k: sum(1 for m in manifest if m['left_actor'] == k) for k in ('A', 'B')})
    print('families:', len({m['family'][:6] for m in manifest}))


if __name__ == '__main__':
    main()
