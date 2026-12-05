#!/usr/bin/env python3
"""Read-only surface distances and world-foot heights for v4 audit examples."""
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'


def main():
    out = {}
    model_path = ROOT / 'add/tools/SMPLest-X/human_models/human_model_files/smpl/SMPL_NEUTRAL.pkl'
    try:
        with model_path.open('rb') as f:
            model = pickle.load(f, encoding='latin1')
        weights = np.asarray(model['weights'])
        dominant = weights.argmax(axis=1)
        out['model'] = {'path': str(model_path), 'weights_shape': list(weights.shape)}
    except Exception as e:
        out['model_error'] = repr(e)
        dominant = None
    out['samples'] = []
    selected = [('train', 'pair09', 'bend09', 88, 9, 130),
                ('train', 'pair09', 'bend09', 88, 101, 27),
                ('train', 'pair10', 'dance10', 4, 143, 2),
                ('test', 'pair00', 'taichi00', 4, 69, 16),
                ('test', 'pair00', 'taichi00', 4, 3, 72),
                ('test', 'pair00', 'taichi00', 4, 102, 73)]
    for split, pair, action, camera, source, target in selected:
        pair_id = f'{split}_{pair}_{action}_cam{camera}_{source:06d}_{target:06d}'
        path = EXP / 'v4_per_person/records' / split / f'{pair_id}.json'
        if not path.exists():
            candidates = list((EXP / 'v4_per_person/records' / split).glob(f'{split}_{pair}_{action}_cam{camera}_*_{target:06d}.json'))
            if not candidates:
                continue
            path = candidates[0]
            pair_id = path.stem
        row = json.loads(path.read_text())
        raw_path = ROOT / f'datasets/Hi4D_pilot_v1/raw/{pair}/{action}/smpl/{target:06d}.npz'
        with np.load(raw_path) as raw:
            joints, verts, contact = raw['joints_3d'], raw['verts'], raw['contact']
        meta_path = ROOT / f'datasets/Hi4D_pilot_v1/processed_512_1500/{pair}/{action}/sequence_meta.json'
        meta = json.loads(meta_path.read_text())
        cam = joints @ np.asarray(meta['R_world_to_camera']).T + np.asarray(meta['t_world_to_camera'])
        sample = {'pair_id': pair_id, 'raw': str(raw_path), 'target_rgb': str(meta_path.parent / f'rgb/{target:06d}.png'),
            'left_actor': row['left_actor'], 'semantics': row['extracted_pose_semantics'],
            'world_pelvis': joints[:, 0].tolist(), 'camera_pelvis': cam[:, 0].tolist(), 'hits': [], 'people': {}}
        for hit in row['interaction']['wrist_hits']:
            if hit['distance'] > 20:
                continue
            identity = row['left_actor'] if hit['person'] == '1' else ('B' if row['left_actor'] == 'A' else 'A')
            own = 0 if identity == 'A' else 1
            wrist = 20 if hit['joint_side'] == 'left' else 21
            entry = {**hit, 'own_identity': identity, 'other_identity': 'B' if own == 0 else 'A',
                'joint_distance_m': float(np.linalg.norm(joints[own, wrist] - joints[1-own, hit['other_index']])),
                'camera_wrist_depth': float(cam[own, wrist, 2]),
                'camera_other_joint_depth': float(cam[1-own, hit['other_index'], 2])}
            if dominant is not None:
                own_mask = np.isin(dominant, (20, 22) if wrist == 20 else (21, 23))
                other_mask = np.isin(dominant, (1, 2, 4, 5, 7, 8, 10, 11))
                all_distance, _ = cKDTree(verts[1-own]).query(verts[own, own_mask])
                leg_distance, _ = cKDTree(verts[1-own, other_mask]).query(verts[own, own_mask])
                entry.update({'hand_to_other_any_surface_min_m': float(all_distance.min()),
                    'hand_to_other_leg_surface_min_m': float(leg_distance.min()),
                    'official_contact_hand_vertices': int(np.asarray(contact[own, own_mask]).astype(bool).sum()),
                    'own_hand_vertices': int(own_mask.sum())})
            sample['hits'].append(entry)
        for i, identity in enumerate(('A', 'B')):
            person_cache = EXP / f'v4_per_person/person_cache/{split}/{split}__{pair}_{action}_cam{camera}_{target:06d}__{identity}.json'
            cache = json.loads(person_cache.read_text())
            person = {'facts': cache['facts'], 'clauses_cache': cache['clauses'],
                'clauses_final': row['per_person']['person_1' if identity == row['left_actor'] else 'person_2']['description'],
                'ankle_world_y': joints[i, [7, 8], 1].tolist(), 'foot_world_y': joints[i, [10, 11], 1].tolist(),
                'whole_body_surface_min_y': float(verts[i, :, 1].min())}
            if dominant is not None:
                person['foot_surface_min_y'] = [float(verts[i, np.isin(dominant, part), 1].min()) for part in ((7, 10), (8, 11))]
            ls, rs = joints[i, 16], joints[i, 17]
            axis = rs - ls
            width = np.linalg.norm(axis)
            person['arm_world'] = {}
            for field in ('arm_higher', 'arm_lower'):
                side = cache['facts']['arms'][field]['joint_side']
                wrist = joints[i, 20 if side == 'left' else 21]
                along = float(np.dot(wrist - (ls + rs)/2, axis/width)/width)
                own_side = -1 if side == 'left' else 1
                person['arm_world'][field] = {'side': side, 'wrist_shoulder_axis_projection': along,
                    'opposite_shoulder_margin': -along*own_side - .5,
                    'wrist_world_y': float(wrist[1]), 'own_shoulder_world_y': float((ls if side == 'left' else rs)[1])}
            sample['people'][identity] = person
        out['samples'].append(sample)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
