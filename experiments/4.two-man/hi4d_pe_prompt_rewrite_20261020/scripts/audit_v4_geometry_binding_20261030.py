#!/usr/bin/env python3
"""Read-only audit of v4 geometry facts, cache identity and asymmetric limbs."""
import collections
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

ARM_STRAIGHT = re.compile(r'\belbow (?:is |held |kept )?(?:nearly |almost |fairly |mostly )?straight\b|\b(?:nearly |almost )?straight elbow\b', re.I)
KNEES_STRAIGHT = re.compile(r'\b(?:both |the )?knees straight\b', re.I)

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
spec = importlib.util.spec_from_file_location('v4', EXP / 'scripts/pe_rewrite_hi4d_per_person_v4.py')
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def main():
    manifest = v4.read_manifests()
    targets, mapping = v4.target_index(manifest)
    collision = []
    for split, row in manifest:
        key = f"{split}__{row['sequence_id'].replace('/', '_')}_{int(row['target_frame_id']):06d}"
        for identity in ('A', 'B'):
            for kind in ('npy', 'png'):
                field = f'target_pose_{identity}' + ('_npy' if kind == 'npy' else '')
                if targets[key][kind][identity] != row[field]:
                    collision.append([key, field, row[field]])
    banks = []
    for split in ('test', 'val', 'train'):
        banks.extend(read_jsonl(v4.OUT / 'prompts' / f'{split}.jsonl'))
    counters = collections.Counter()
    examples = collections.defaultdict(list)
    caches = {}
    strict_keys = set()
    third_values = []
    lifted_3d = []
    raw_cache = {}
    physical_examples = collections.defaultdict(list)
    for path in sorted((v4.OUT / 'person_cache').glob('*/*.json')):
        cache = json.loads(path.read_text())
        key = (cache['target_key'], cache['identity'])
        caches[key] = cache
        arr = np.load(cache['npy'])
        fresh = v4.person_facts(arr)
        counters['cache_total'] += 1
        counters['facts_mismatch'] += fresh != cache['facts']
        counters['npy_hash_mismatch'] += digest(cache['npy']) != cache['npy_sha256']
        counters['png_hash_mismatch'] += digest(cache['png']) != cache['png_sha256']
        counters['npy_not_24x4'] += arr.shape != (24, 4)
        counters['confidence_not_all_1'] += not np.all(arr[:, 2] == 1)
        counters['col4_not_all_1'] += not np.all(arr[:, 3] == 1)
        third_values.extend(arr[:, 2].tolist())
        legs = fresh['legs']
        la, ra = legs.get('left_knee_angle'), legs.get('right_knee_angle')
        clause = cache['clauses']['legs']
        raw_key = (cache['pair'], cache['action'], cache['target_frame_id'])
        raw_path = ROOT / f"datasets/Hi4D_pilot_v1/raw/{raw_key[0]}/{raw_key[1]}/smpl/{raw_key[2]:06d}.npz"
        if raw_key not in raw_cache:
            with np.load(raw_path) as raw:
                raw_cache[raw_key] = raw['joints_3d']
        joints = raw_cache[raw_key][0 if cache['identity'] == 'A' else 1]
        physical_knees = [v4.angle_at(joints[h], joints[k], joints[a]) for h, k, a in ((1, 4, 7), (2, 5, 8))]
        if KNEES_STRAIGHT.search(clause) and min(physical_knees) < 140:
            physical_examples['knees_straight_but_3d_bent'].append({'key': key,
                'angles_2d': [la, ra], 'angles_3d': physical_knees, 'clause': clause})
        if 'both knees bent' in clause and max(physical_knees) >= 170:
            physical_examples['both_bent_but_3d_one_straight'].append({'key': key,
                'angles_2d': [la, ra], 'angles_3d': physical_knees, 'clause': clause})
        for field in (v4.FIELD_HIGH, v4.FIELD_LOW):
            arm = fresh['arms'][field]
            side = arm.get('joint_side')
            if side:
                h, k, a = (16, 18, 20) if side == 'left' else (17, 19, 21)
                physical_angle = v4.angle_at(joints[h], joints[k], joints[a])
                if ARM_STRAIGHT.search(cache['clauses'][field]) and physical_angle < 140:
                    physical_examples['arm_straight_but_3d_bent'].append({'key': key, 'field': field,
                        'angle_2d': arm.get('elbow_angle'), 'angle_3d': physical_angle,
                        'clause': cache['clauses'][field]})
        if la is not None and ra is not None and min(la, ra) < 145 and max(la, ra) >= 170 and 'both knees bent' in clause:
            strict_keys.add(key)
            counters['strict_both_bent_cache'] += 1
        if fresh['torso'].get('visible') and abs(fresh['torso']['lean_deg']) >= 25 and re.search(r'\bupright\b', cache['clauses']['torso'], re.I):
            examples['upright_contradiction'].append({'key': key, 'facts': fresh['torso'], 'clause': cache['clauses']['torso']})
        if fresh['head'].get('visible') and abs(fresh['head']['dx_from_shoulders']) > .4 * fresh['scale'] and re.search(r'\bcentered\b', cache['clauses']['head'], re.I):
            examples['head_centered_contradiction'].append({'key': key, 'facts': fresh['head'], 'clause': cache['clauses']['head']})
        if la is not None and ra is not None and min(la, ra) < 140 and max(la, ra) > 165:
            counters['clearly_asymmetric_knees'] += 1
            if 'both knees bent' in clause:
                counters['both_bent_despite_asymmetry'] += 1
                examples['asymmetric_knees'].append({'target_key': key[0], 'identity': key[1],
                    'angles': [la, ra], 'clause': clause})
        wrists = [fresh['arms'][f].get('wrist_xy') for f in (v4.FIELD_HIGH, v4.FIELD_LOW)]
        if all(wrists) and abs(wrists[0][1] - wrists[1][1]) < 3:
            counters['wrist_height_gap_lt3px'] += 1
        if legs.get('one_foot_lifted'):
            counters['one_foot_lifted_2d'] += 1
            examples['lifted'].append({'target_key': key[0], 'identity': key[1],
                'ankles_xy': arr[[7, 8], :2].tolist(), 'scale': fresh['scale'], 'clause': clause})
            if abs(joints[7, 1] - joints[8, 1]) < .02 and abs(joints[10, 1] - joints[11, 1]) < .02:
                lifted_3d.append({'key': key, 'clause': clause,
                    'ankle_world_heights': joints[[7, 8], 1].tolist(),
                    'foot_world_heights': joints[[10, 11], 1].tolist(),
                    'ankle_pixel_heights': arr[[7, 8], 1].tolist(), 'scale': fresh['scale']})
    row_asymmetric = []
    mapping_errors = []
    interaction_errors = []
    unique_targets_asym = set()
    strict_rows = set()
    target_rows = collections.defaultdict(list)
    final_physical = collections.defaultdict(lambda: {'clauses': set(), 'caches': set(), 'targets': set(), 'rows': set()})
    for row in banks:
        key = f"{row['split']}__{row['sequence_id'].replace('/', '_')}_{int(row['target_frame_id']):06d}"
        left = row['left_actor']
        target_rows[key].append(row['pair_id'])
        for slot, identity in [('person_1', left), ('person_2', 'B' if left == 'A' else 'A')]:
            person = row['per_person'][slot]
            cache = caches[(key, identity)]
            physical_joints = raw_cache[(cache['pair'], cache['action'], cache['target_frame_id'])][0 if identity == 'A' else 1]
            actual_knees = [v4.angle_at(physical_joints[h], physical_joints[k], physical_joints[a]) for h, k, a in ((1, 4, 7), (2, 5, 8))]
            final_tests = [('knees_straight_but_3d_bent', 'legs', bool(KNEES_STRAIGHT.search(person['description']['legs']) and min(actual_knees) < 140)),
                           ('both_bent_but_3d_one_straight', 'legs', bool('both knees bent' in person['description']['legs'] and max(actual_knees) >= 170))]
            for field in (v4.FIELD_HIGH, v4.FIELD_LOW):
                side = cache['facts']['arms'][field]['joint_side']
                h, k, a = (16, 18, 20) if side == 'left' else (17, 19, 21)
                actual_elbow = v4.angle_at(physical_joints[h], physical_joints[k], physical_joints[a])
                final_tests.append(('arm_straight_but_3d_bent', field, bool(ARM_STRAIGHT.search(person['description'][field]) and actual_elbow < 140)))
            for category, field, matches in final_tests:
                if matches:
                    sets = final_physical[category]
                    sets['clauses'].add((key, identity, field))
                    sets['caches'].add((key, identity))
                    sets['targets'].add(key)
                    sets['rows'].add(row['pair_id'])
            if person['identity'] != identity or person['cache_sha256'] != digest(v4.OUT / person['cache']):
                mapping_errors.append([row['pair_id'], slot])
            legs = cache['facts']['legs']
            angles = [legs.get('left_knee_angle'), legs.get('right_knee_angle')]
            if (key, identity) in strict_keys and 'both knees bent' in person['description']['legs']:
                strict_rows.add(row['pair_id'])
            if all(a is not None for a in angles) and min(angles) < 140 and max(angles) > 165 and 'both knees bent' in person['description']['legs']:
                row_asymmetric.append([row['pair_id'], slot, identity, angles])
                unique_targets_asym.add(key)
        interact = v4.interaction_facts(np.load(targets[key]['npy']['A']), np.load(targets[key]['npy']['B']), left)
        if any(interact[k] != row['interaction'][k] for k in row['interaction']):
            interaction_errors.append(row['pair_id'])
    summary = {'manifest_rows': len(manifest), 'unique_targets': len(targets), 'bank_rows': len(banks),
        'target_key_path_collisions': collision[:10], 'counts': dict(counters),
        'mapping_errors': mapping_errors[:10], 'interaction_errors': interaction_errors[:10],
        'both_bent_asymmetric_row_persons': len(row_asymmetric),
        'both_bent_asymmetric_unique_rows': len(set(x[0] for x in row_asymmetric)),
        'both_bent_asymmetric_unique_targets': len(unique_targets_asym),
        'strict_both_bent_rows': len(strict_rows),
        'strict_both_bent_targets': len(set(k[0] for k in strict_keys)),
        'third_column_range': [min(third_values), max(third_values)],
        'upright_contradiction': examples['upright_contradiction'],
        'head_centered_contradiction': examples['head_centered_contradiction'],
        'lifted_same_world_height_count': len(lifted_3d),
        'lifted_same_world_height_examples': lifted_3d[:16],
        'physical_mismatch_counts': {k: len(v) for k, v in physical_examples.items()},
        'final_physical_mismatch_counts': {k: {unit: len(values) for unit, values in sets.items()} for k, sets in final_physical.items()},
        'final_physical_predicates': {'arm': ARM_STRAIGHT.pattern, 'knees': KNEES_STRAIGHT.pattern,
            'bent_3d_angle_degrees': '<140', 'one_straight_3d_angle_degrees': '>=170'},
        'physical_mismatch_examples': {k: v[:18] for k, v in physical_examples.items()},
        'asymmetric_examples': examples['asymmetric_knees'][:12], 'lifted_examples': examples['lifted'][:12]}
    for example in summary['lifted_same_world_height_examples']:
        example['live_pair_ids'] = target_rows[example['key'][0]]
        example['target_rgb'] = str(Path(caches[tuple(example['key'])]['npy']).parents[2] / 'rgb' / f"{caches[tuple(example['key'])]['target_frame_id']:06d}.png")
    for examples in summary['physical_mismatch_examples'].values():
        for example in examples:
            example['live_pair_ids'] = target_rows[example['key'][0]]
    selected = ['train_pair09_bend09_cam88_000101_000027', 'train_pair09_bend09_cam88_000009_000130',
                'train_pair01_fight01_cam52_000022_000005', 'train_pair09_bend09_cam88_000016_000126',
                'train_pair09_bend09_cam88_000024_000118', 'train_pair09_bend09_cam88_000071_000112']
    summary['selected'] = []
    by_id = {row['pair_id']: row for row in banks}
    for pair_id in selected:
        row = by_id.get(pair_id)
        if row is None:
            continue
        key = f"{row['split']}__{row['sequence_id'].replace('/', '_')}_{int(row['target_frame_id']):06d}"
        item = {'pair_id': pair_id, 'left_actor': row['left_actor'], 'interaction': row['interaction'],
                'semantics': row['extracted_pose_semantics'], 'persons': {}}
        for identity in ('A', 'B'):
            cache = caches[(key, identity)]
            arr = np.load(cache['npy'])
            item['persons'][identity] = {'facts': cache['facts'], 'clauses': cache['clauses'],
                'npy': arr.tolist(), 'png': cache['png'], 'raw': cache['attempts'][-1].get('raw')}
        raw_path = ROOT / f"datasets/Hi4D_pilot_v1/raw/{row['pair']}/{row['action']}/smpl/{int(row['target_frame_id']):06d}.npz"
        with np.load(raw_path, allow_pickle=True) as raw:
            item['raw_npz_schema'] = {k: list(raw[k].shape) for k in raw.files}
            for k in raw.files:
                if 'joint' in k:
                    item['raw_' + k] = raw[k].tolist()
            joints = raw['joints_3d']
            meta = json.loads((Path(targets[key]['npy']['A']).parents[2] / 'sequence_meta.json').read_text())
            item['official_sources'] = {'raw_smpl': str(raw_path),
                'sequence_meta': str(Path(targets[key]['npy']['A']).parents[2] / 'sequence_meta.json'),
                'camera_file': str(raw_path.parents[1] / 'cameras/rgb_cameras.npz'),
                'projection_formula': 'cam=world@R.T+t; uv=(cam@K_512.T)[:2]/cam_z; npy=[u,v,cam_z,1]',
                'R_world_to_camera': meta['R_world_to_camera'],
                't_world_to_camera': meta['t_world_to_camera'], 'K_512': meta['K_512']}
            cam = joints @ np.array(meta['R_world_to_camera']).T + np.array(meta['t_world_to_camera'])
            proj = cam @ np.array(meta['K_512']).T
            proj = proj[..., :2] / proj[..., 2:3]
            item['official_projection'] = {}
            for i, identity in enumerate(('A', 'B')):
                arr = np.load(targets[key]['npy'][identity])
                item['official_projection'][identity] = {'xy_max_abs_error': float(abs(proj[i] - arr[:, :2]).max()),
                    'depth_col3_max_abs_error': float(abs(cam[i, :, 2] - arr[:, 2]).max()),
                    'knee_3d_degrees': [v4.angle_at(joints[i, h], joints[i, k], joints[i, a]) for h, k, a in ((1, 4, 7), (2, 5, 8))]}
            item['contact_hits_3d'] = []
            for hit in row['interaction']['wrist_hits']:
                if hit['distance'] > 20:
                    continue
                identity = row['left_actor'] if hit['person'] == '1' else ('B' if row['left_actor'] == 'A' else 'A')
                i = 0 if identity == 'A' else 1
                wrist = 20 if hit['joint_side'] == 'left' else 21
                item['contact_hits_3d'].append({**hit, 'identity': identity,
                    'distance_3d_m': float(np.linalg.norm(joints[i, wrist] - joints[1 - i, hit['other_index']]))})
        summary['selected'].append(item)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
