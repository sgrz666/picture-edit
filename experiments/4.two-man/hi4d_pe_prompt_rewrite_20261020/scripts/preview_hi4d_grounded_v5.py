#!/usr/bin/env python3
"""Compare immutable v4/v5 bank text with official 3D and images; no model calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
DEFAULT_IDS = ['train_pair09_bend09_cam88_000101_000027',
               'train_pair09_bend09_cam88_000009_000130',
               'train_pair01_fight01_cam52_000022_000005',
               'train_pair10_dance10_cam4_000143_000002',
               'test_pair00_yoga00_cam4_000001_000092',
               'test_pair00_yoga00_cam4_000094_000038',
               'test_pair00_taichi00_cam4_000003_000072',
               'test_pair00_taichi00_cam4_000102_000073']


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def angle(joints, indices):
    a, b, c = joints[list(indices)]
    x, y = a - b, c - b
    return math.degrees(math.acos(float(np.clip(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1))))


def bank(root):
    result = {}
    for split in ('train', 'val', 'test'):
        result.update({r['pair_id']: r for r in read_rows(Path(root) / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl')})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v5-root', type=Path, default=EXP / 'v5_grounded_3d_20261030')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--ids', nargs='+', default=DEFAULT_IDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    new, old = bank(args.v5_root), bank(EXP / 'v4_per_person')
    inputs = {}
    for split in ('train', 'val', 'test'):
        for row in read_rows(ROOT / 'datasets/Hi4D_pilot_v1/final_manifests' / f'pairs_1500_{split}.jsonl'):
            key = f"{split}_{row['pair']}_{row['action']}_cam{row['camera_id']}_{int(row['source_frame_id']):06d}_{int(row['target_frame_id']):06d}"
            if key in args.ids:
                inputs[key] = row
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
    bold = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18)
    index = []
    for key in args.ids:
        current, previous, row = new[key], old[key], inputs[key]
        if current['left_actor'] != previous['left_actor']:
            raise ValueError('Person identity changed in comparison: ' + key)
        identities = (current['left_actor'], 'B' if current['left_actor'] == 'A' else 'A')
        raw_path = ROOT / f"datasets/Hi4D_pilot_v1/raw/{row['pair']}/{row['action']}/smpl/{int(row['target_frame_id']):06d}.npz"
        with np.load(raw_path) as raw:
            joints = raw['joints_3d']
        facts, facts_text = {}, []
        for p, identity in enumerate(identities, 1):
            xyz = joints[0 if identity == 'A' else 1]
            measurements = {name: round(angle(xyz, ids), 2) for name, ids in {
                'left_elbow': (16,18,20), 'right_elbow': (17,19,21),
                'left_knee': (1,4,7), 'right_knee': (2,5,8)}.items()}
            facts['person_' + str(p)] = {'identity': identity, **measurements}
            facts_text.append(f"Official 3D P{p}={identity}: elbow L/R {measurements['left_elbow']}/{measurements['right_elbow']}; knee L/R {measurements['left_knee']}/{measurements['right_knee']}")
        before = textwrap.wrap(previous['extracted_pose_semantics'], 103)
        after = textwrap.wrap(current['extracted_pose_semantics'], 103)
        text_bottom = 125 + 23 * max(len(before), len(after))
        width, tile = 2200, 440
        image = Image.new('RGB', (width, text_bottom + tile + 50), 'white')
        draw = ImageDraw.Draw(image)
        draw.text((10,8), key, fill='black', font=bold)
        for i, line in enumerate(facts_text):
            draw.text((10,35+24*i), line, fill='black', font=font)
        for col, (title, lines) in enumerate((('v4: BEFORE',before),('v5: AFTER',after))):
            x = col*1100+10
            draw.text((x,91), title, fill='#a00000' if col == 0 else '#006020', font=bold)
            for n, line in enumerate(lines):
                draw.text((x,120+n*23), line, fill='black', font=font)
        refs = []
        sources = [('Source RGB',row['source_rgb']), ('Target RGB (QA only)',row['target_rgb']),
                   ('Combined guide',row['target_pose_combined']),
                   (f'P1={identities[0]}; QA labels L/R',row['target_pose_'+identities[0]]),
                   (f'P2={identities[1]}; QA labels L/R',row['target_pose_'+identities[1]])]
        for column,(label,path) in enumerate(sources):
            with Image.open(path) as source:
                frame = source.convert('RGB')
            if column in (3,4):
                identity = identities[column-3]
                xy = np.load(row['target_pose_' + identity + '_npy'])
                painter = ImageDraw.Draw(frame)
                for label_side, joint, offset in [('L',20,(-25,-25)),('R',21,(8,3))]:
                    point = xy[joint,:2]
                    if np.isfinite(point).all():
                        painter.text((float(point[0])+offset[0],float(point[1])+offset[1]),label_side,
                                     fill=(255,220,40),font=bold,stroke_width=1,stroke_fill='black')
            frame.thumbnail((tile,tile))
            draw.text((column*tile+8,text_bottom+7),label,fill='black',font=bold)
            image.paste(frame,(column*tile+(tile-frame.width)//2,text_bottom+37))
            refs.append({'label':label,'path':path,'sha256':digest(path)})
        output = args.out / (key + '_comparison.png')
        with output.open('xb') as stream:
            image.save(stream,format='PNG')
        index.append({'pair_id':key,'left_actor':identities[0],'official_3d':facts,
                      'raw':{'path':str(raw_path),'sha256':digest(raw_path)},
                      'v4':previous['extracted_pose_semantics'],'v5':current['extracted_pose_semantics'],
                      'source_files':refs,'panel':str(output),'sha256':digest(output)})
    with (args.out/'index.json').open('x',encoding='utf-8') as stream:
        json.dump({'schema':'hi4d_v5_comparison_v1','qa_overlays_only':True,'samples':index},stream,indent=2)
    print(json.dumps({'samples':len(index),'out':str(args.out)}))


if __name__ == '__main__':
    main()
