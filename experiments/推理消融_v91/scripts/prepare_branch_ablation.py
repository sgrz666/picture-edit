#!/usr/bin/env python3
"""Lock the first-stage checkpoint, conditions and balanced held-out sample list."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from run_branch_ablation import ARMS, REPO, ROOT, asdict, load_row, sha256_file, verified, write_json

DATA = Path('/data/shangguanrz/pic-edit-experiments')
DUAL = DATA / 'two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1'
SEGMENT = DUAL / 'rl-direct-v1/output/segment-003'
SINGLE = DATA / 'one/native-v911-single-faceid-xhs-10k/data/test_64.jsonl'
DUAL_TEST = DUAL / 'rl-direct-v1/data/test.jsonl'
CKPT_SHA = 'b5b048799f441693a1fbff9b030400bd9ed09fef7bc51668348c493da7a42f43'


def ref(path):
    return {'path': str(path), 'sha256': sha256_file(path)}


def lock_input(row):
    original = row['qwen_condition']
    spec = json.loads(verified(original).read_text(encoding='utf-8'))
    changed = False
    for file in [spec['prompt']['bank'], *(image['file'] for image in spec['images'])]:
        old = '/datasets/xiaohongshu(single)/'
        if old in file['path'] and not Path(file['path']).exists():
            candidate = file['path'].replace(old, '/datasets/xiaohongshu(single-rl)/', 1)
            verified({**file, 'path': candidate})
            file['path'] = candidate
            changed = True
    if changed:
        destination = ROOT / 'input' / 'conditions' / (row['pair_id'] + '.json')
        if not destination.exists():
            write_json(destination, spec)
        row = {**row, 'original_qwen_condition': original, 'qwen_condition': ref(destination)}
    return row


def inspect(row):
    sample, spec = load_row(row)
    local = sample['local_condition_v4']
    hands = local.hand_point_valid[0].reshape(4, 21)
    minimum_distance = None
    overlap = None
    if sample['native_scene_kind'] == 'dual':
        points = local.hand_keypoints[0].reshape(4, 21, 3)[..., :2]
        a, b = points[:2][hands[:2]], points[2:][hands[2:]]
        if len(a) and len(b):
            minimum_distance = float(torch.cdist(a, b).amin())
        regions = local.region_masks[0, 2:].reshape(2, 2, *local.region_masks.shape[-2:]).amax(1) > 0.5
        overlap = float((regions[0] & regions[1]).sum() / (regions[0] | regions[1]).sum().clamp_min(1))
    return {
        'canvas_hw': sample['target_canvas']['canvas_hw'],
        'scene': sample['native_scene_kind'],
        'profile': spec['profile'],
        'hand_points': int(hands.sum()),
        'cross_person_hand_distance': minimum_distance,
        'cross_person_hand_mask_overlap': overlap,
    }


def supported_rows(path, limit):
    rows = []
    notes = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        original = json.loads(line)
        note = original.get('note_id')
        if path == SINGLE and note in notes:
            continue
        try:
            row = lock_input(original)
            metadata = inspect(row)
        except (FileNotFoundError, ValueError, StopIteration, KeyError) as error:
            print(f'[筛选] {original["pair_id"]} {type(error).__name__}: {error}', flush=True)
            continue
        notes.add(note)
        rows.append({**row, **metadata, 'source_manifest': str(path)})
        if len(rows) >= limit:
            break
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--locked-from', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in ('input/conditions', 'configs', 'data'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    if args.locked_from is not None:
        original = args.locked_from.resolve()
        config = original / 'configs/stage1.json'
        settings = json.loads(config.read_text(encoding='utf-8'))
        if settings['checkpoint']['sha256'] != CKPT_SHA or not settings['ode_gate']['passed']:
            raise ValueError('Source run is not the fixed, gate-approved checkpoint')
        verified(settings['samples'])
        settings.update(depth_detail=True, baseline_reuse={'root': str(original), 'config_sha256': sha256_file(config)})
        write_json(ROOT / 'configs' / 'stage1.json', settings)
        return
    commit = json.loads((SEGMENT / 'update-000125-batch-000125.commit.json').read_text(encoding='utf-8'))
    checkpoint = commit['checkpoint']
    if checkpoint['sha256'] != CKPT_SHA or not commit['ode_gate']['passed']:
        raise ValueError('Locked checkpoint commit or ODE gate differs')
    verified(checkpoint)
    verified(commit['ode_gate']['report'])
    lineage = json.loads((SEGMENT / 'run.json').read_text(encoding='utf-8'))

    single = supported_rows(SINGLE, 8)
    dual = supported_rows(DUAL_TEST, 25)
    dual = [row for row in dual if row['cross_person_hand_distance'] is not None]
    if len(single) != 8 or len(dual) < 12:
        raise ValueError(f'Need 8 single and 12 dual eligible pairs, found {len(single)} and {len(dual)}')
    # Keep hand-overlap stress cases separate from the general dual stratum.
    closest = sorted(dual, key=lambda row: (-row['cross_person_hand_mask_overlap'],
                                          row['cross_person_hand_distance']))
    complex_rows, ordinary_rows = closest[:6], closest[-6:]
    rows = [{**row, 'stratum': kind} for kind, group in [
        ('单人', single), ('双人', ordinary_rows), ('双人近手压力样本', complex_rows)
    ] for row in group]
    sample_path = ROOT / 'data' / 'samples.json'
    write_json(sample_path, rows)
    settings = {
        'checkpoint': checkpoint, 'checkpoint_commit': ref(SEGMENT / 'update-000125-batch-000125.commit.json'),
        'ode_gate': commit['ode_gate'], 'resume_from': lineage['resume_from'],
        'initialization': lineage['initialization'],
        'qwen_base_sha256': lineage['identity']['qwen_base_sha256'],
        'model': str(REPO / 'models/Qwen-Image-2.1'),
        'antelope_dir': lineage['settings']['antelope_dir'],
        'face_onnx': {path: sha for path, sha in lineage['evaluator_sha256'].items()
                      if path.endswith(('/glintr100.onnx', '/scrfd_10g_bnkps.onnx'))},
        'samples': ref(sample_path), 'original_test_manifests': [ref(SINGLE), ref(DUAL_TEST)],
        'base_commit': '77a1ebb7e7bdf91dd7bcc2c2c6a868575a619c3b',
        'seed': 42, 'steps': 20, 'dtype': 'torch.bfloat16', 'true_cfg_scale': 1.0, 'depth_detail': True,
        'hand_strength': 0.25, 'face_strength': 1.0, 'poselink_strength': 1.0,
        'branch_scales': {arm: None if scales is None else asdict(scales) for arm, scales in ARMS.items()},
        'gpus': [1, 2],
    }
    write_json(ROOT / 'configs' / 'stage1.json', settings)
    print(f'[锁定] {len(rows)} 对 × {len(ARMS)} = {len(rows) * len(ARMS)}', flush=True)


if __name__ == '__main__':
    main()
