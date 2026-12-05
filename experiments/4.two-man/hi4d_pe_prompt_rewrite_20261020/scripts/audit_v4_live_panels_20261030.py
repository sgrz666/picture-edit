#!/usr/bin/env python3
"""Read live Hi4D v4 bank and render complete semantics in the expected input order.

Does not call PE, train, change bank rows, or claim these expected inputs were materialized
in the old fixed-pair training cache. Output files must be new.
"""
import argparse
import hashlib
import json
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont


DEFAULT_EXP = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020')
DEFAULT_PAIRS = Path('/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/final_manifests')
DEFAULT_IDS = ['train_pair09_bend09_cam88_000101_000027',
               'train_pair09_bend09_cam88_000009_000130',
               'train_pair01_fight01_cam52_000022_000005',
               'train_pair10_dance10_cam4_000143_000002']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp', type=Path, default=DEFAULT_EXP)
    parser.add_argument('--pairs', type=Path, default=DEFAULT_PAIRS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ids', nargs='+', default=DEFAULT_IDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    v4 = args.exp / 'v4_per_person'
    wanted, selected, source_pairs, banks = set(args.ids), {}, {}, {}
    bank_stats = {}
    for split in ('train', 'val', 'test'):
        bank = v4 / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl'
        banks[split] = {'path': str(bank), 'sha256': sha(bank)}
        count = bad_sha = 0
        for row in rows(bank):
            count += 1
            bad_sha += hashlib.sha256(row['compiled_prompt_inference'].encode()).hexdigest() != row['compiled_prompt_inference_sha256']
            if row['pair_id'] in wanted:
                selected[row['pair_id']] = row
        bank_stats[split] = {'rows': count, 'prompt_sha_mismatches': bad_sha}
        for row in rows(args.pairs / f'pairs_1500_{split}.jsonl'):
            key = f"{split}_{row['pair']}_{row['action']}_cam{row['camera_id']}_{int(row['source_frame_id']):06d}_{int(row['target_frame_id']):06d}"
            if key in wanted:
                source_pairs[key] = row
    if set(selected) != wanted or set(source_pairs) != wanted:
        raise ValueError('Missing selected pair in bank or source manifest')
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
    heading = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 17)
    evidence = []
    for key in args.ids:
        bank, pair = selected[key], source_pairs[key]
        p1 = bank['per_person']['person_1']['identity']
        p2 = bank['per_person']['person_2']['identity']
        text = [key, f'LIVE bank schema={bank["schema"]}; P1={p1}, P2={p2}, source-left={bank["left_actor"]}',
                'Expected v4 image order below; this is NOT the old fixed-pair cached condition.', '']
        text += textwrap.wrap(bank['extracted_pose_semantics'], width=175)
        caches = {}
        for person in ('person_1', 'person_2'):
            entry = bank['per_person'][person]
            cache = json.loads((v4 / entry['cache']).read_text())
            legs = cache['facts']['legs']
            text.append(f'{person}: knee angles={legs.get("left_knee_angle")}/{legs.get("right_knee_angle")}; final legs="{entry["description"]["legs"]}"')
            caches[person] = {'path': str(v4 / entry['cache']), 'sha256': sha(v4 / entry['cache']),
                              'declared_sha_matches': sha(v4 / entry['cache']) == entry['cache_sha256'],
                              'facts': cache['facts'], 'clauses': entry['description']}
        tile, line_h = 360, 23
        top = len(text) * line_h + 45
        sheet = Image.new('RGB', (tile * 5, top + tile + 40), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, line in enumerate(text):
            draw.text((8, 7 + i * line_h), line, fill='black', font=heading if i < 2 else font)
        images = [('<image1> source', pair['source_rgb']), ('<image2> combined', pair['target_pose_combined']),
                  (f'<image3> P1={p1}', pair['target_pose_' + p1]),
                  (f'<image4> P2={p2}', pair['target_pose_' + p2]), ('Target RGB: QC only', pair['target_rgb'])]
        refs = []
        for column, (label, path) in enumerate(images):
            draw.text((column * tile + 5, top - 30), label, fill='black', font=heading)
            with Image.open(path) as source:
                image = source.convert('RGB')
                image.thumbnail((tile, tile))
                sheet.paste(image, (column * tile + (tile-image.width)//2, top))
            refs.append({'role': label, 'path': path, 'sha256': sha(path)})
        output = args.out / (key + '_live.png')
        with output.open('xb') as stream:
            sheet.save(stream, format='PNG')
        evidence.append({'pair_id': key, 'left_actor': bank['left_actor'],
                         'semantics': bank['extracted_pose_semantics'], 'caches': caches,
                         'expected_images': refs, 'panel': str(output), 'panel_sha256': sha(output)})
    report = {'schema': 'hi4d_live_bank_panels_audit_v1', 'input_mutated': False,
              'banks': banks, 'bank_stats': bank_stats, 'selected_pairs': evidence,
              'scope': 'current bank text + expected v4 image order; actual training conditions audited separately'}
    write_new(args.out / 'live_bank_panels.json', report)
    print(json.dumps({'bank_stats': bank_stats, 'panels': len(evidence), 'out': str(args.out)}))


if __name__ == '__main__':
    main()
