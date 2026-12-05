#!/usr/bin/env python3
"""Build an immutable Hi4D prompt bank from official SMPL-24 world geometry.

Physical actions use official joints_3d and world +Y. Processed npy files contain
[u, v, camera_Z, 1], never confidence. Their projection and A/B actor assignment
are checked before any output is created. Screen positions only describe guide
layout. No model call, appearance inference, ground-contact claim or head yaw.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

SCHEMA = 'hi4d_pei2i_q4_plan_a_v5'
CACHE_SCHEMA = 'hi4d_grounded_person_v5'
ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
DEFAULT_OUT = EXP / 'v5_grounded_3d_20261030_r4'
HEAD_SEGMENTATION = Path('add/hi4d_contact_semantics_v1/assets/smpl_vert_segmentation.json')
FIELDS = ('torso', 'left_arm', 'right_arm', 'left_leg', 'right_leg', 'stance')
ARM_IDS = {'left': (16, 18, 20), 'right': (17, 19, 21)}
LEG_IDS = {'left': (1, 4, 7), 'right': (2, 5, 8)}
NEAR_INDICES = (0, 12, 15, 16, 17, 18, 19, 20, 21, 4, 5, 7, 8)
PART_NAMES = {0: 'waist', 12: 'base of the neck', 15: 'head',
              16: 'anatomical left shoulder', 17: 'anatomical right shoulder',
              18: 'anatomical left elbow', 19: 'anatomical right elbow',
              20: 'anatomical left hand', 21: 'anatomical right hand',
              4: 'anatomical left knee', 5: 'anatomical right knee',
              7: 'anatomical left ankle', 8: 'anatomical right ankle'}
THRESHOLDS = {'elbow_knee_angle_deg': [165, 145, 100],
              'torso_inclination_deg': [8, 20, 40],
              'hand_relative_height_torso': .12, 'hand_above_head_torso': .08,
              'torso_segment_distance_ratio': [.3, .8], 'ankle_separation_torso': [.55, 1.0],
              'lateral_own_shoulder_widths': [-.7, -.25, .25],
              'interperson_near_m': .20, 'projected_layout_gap_px': 20.0,
              'source_resolvable_gap_fraction': 20/512,
              'projection_xy_atol_px': .001, 'projection_depth_atol_m': .00001}

TEMPLATE_INFERENCE = (
    'Edit the two existing people in <image1> to match the interaction pose guided by the skeletons. '
    '<image2> defines the combined dual-person spatial layout, while <image3> guides Person 1, '
    'the person on the left in <image1>, and <image4> guides Person 2, the person on the right in <image1>. '
    'Anatomical left and right refer to each person\'s own body. Re-pose both individuals: {semantics} '
    'Preserve both individuals\' facial identities, hairstyles, clothing, and the studio background from <image1> '
    'without identity swap, letting fabric folds, shadows, and occlusions adapt naturally to the new pose. '
    'Do not add new objects, do not copy appearance from the pose guides, and do not render skeleton lines or guide colors.'
)
TEMPLATE_TRAINING = (
    'Edit the two existing people in the source photograph to match the interaction pose described in this instruction. '
    'The combined dual-person skeleton defines their mutual spatial layout. Person 1 is the person on the left '
    'in the source photograph and follows the first isolated skeleton; Person 2 is the person on the right '
    'and follows the second isolated skeleton. Anatomical left and right refer to each person\'s own body. '
    'Re-pose both individuals: {semantics} Preserve both individuals\' facial identities, hairstyles, clothing, '
    'and the studio background from the source photograph without identity swap, letting fabric folds, shadows, '
    'and occlusions adapt naturally to the new pose. Do not add new objects, do not copy appearance from the pose '
    'guides, and do not render skeleton lines or guide colors.'
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def rounded(value):
    return round(float(value), 6)


def angle_at(a, b, c):
    u, v = np.asarray(a)-np.asarray(b), np.asarray(c)-np.asarray(b)
    lengths = np.linalg.norm(u)*np.linalg.norm(v)
    if lengths < 1e-10:
        raise ValueError('degenerate joint angle')
    return math.degrees(math.acos(float(np.clip(np.dot(u, v)/lengths, -1, 1))))


def angle_band(angle):
    return ('nearly straight' if angle >= 165 else 'slightly bent' if angle >= 145
            else 'bent' if angle >= 100 else 'sharply bent')


def relative_height(delta, scale):
    ratio = delta/scale
    return 'above' if ratio > .12 else 'below' if ratio < -.12 else 'near'


def validate_projection(joints, npy_a, npy_b, meta):
    joints = np.asarray(joints, dtype=float)
    if joints.shape != (2, 24, 3) or not np.isfinite(joints).all():
        raise ValueError(f'official joints must be finite (2,24,3), got {joints.shape}')
    r, t, k = (np.asarray(meta[name], dtype=float) for name in
               ('R_world_to_camera', 't_world_to_camera', 'K_512'))
    if r.shape != (3, 3) or t.shape != (3,) or k.shape != (3, 3):
        raise ValueError('invalid camera matrix shape')
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-5) or np.linalg.det(r) < .999:
        raise ValueError('camera rotation must be proper orthonormal')
    camera = joints @ r.T + t
    if np.min(camera[..., 2]) <= 0:
        raise ValueError('official joints behind the camera')
    homogeneous = camera @ k.T
    xy = homogeneous[..., :2]/homogeneous[..., 2:3]
    out = {}
    for actor, (identity, arr) in enumerate(zip(('A', 'B'), (npy_a, npy_b))):
        arr = np.asarray(arr, dtype=float)
        if arr.shape != (24, 4) or not np.isfinite(arr).all():
            raise ValueError(f'{identity}: expected finite npy (24,4), got {arr.shape}')
        xy_error = float(np.max(np.abs(xy[actor]-arr[:, :2])))
        z_error = float(np.max(np.abs(camera[actor, :, 2]-arr[:, 2])))
        if xy_error > .001 or z_error > .00001 or not np.allclose(arr[:, 3], 1, atol=1e-7):
            raise ValueError(f'{identity}: official actor {actor} projection mismatch xy={xy_error} z={z_error}')
        out[identity] = {'official_actor_index': actor, 'xy_max_abs_error_px': xy_error,
                         'depth_max_abs_error_m': z_error}
    return out


def head_mesh_crowns(vertices, head_vertex_ids):
    vertices = np.asarray(vertices, dtype=float)
    if vertices.shape != (2, 6890, 3) or not np.isfinite(vertices).all():
        raise ValueError('official vertices must be finite (2,6890,3)')
    indices = np.asarray(head_vertex_ids)
    if (indices.ndim != 1 or not indices.size or
            not np.issubdtype(indices.dtype, np.integer) or
            np.any(indices < 0) or np.any(indices >= vertices.shape[1])):
        raise ValueError('head vertices must be nonempty valid integer SMPL indices')
    return vertices[:, indices, 1].max(axis=1)


def person_facts(joints, *, head_crown_y=None, head_reference=None):
    j = np.asarray(joints, dtype=float)
    if j.shape != (24, 3) or not np.isfinite(j).all():
        raise ValueError('person joints must be finite (24,3)')
    if head_crown_y is not None and not math.isfinite(float(head_crown_y)):
        raise ValueError('head crown must be a finite world Y coordinate')
    reference = dict(head_reference or {})
    reference.update({'status': 'available' if head_crown_y is not None else 'unavailable',
                      'kind': reference.get('kind', 'explicit_head_crown_world_y'),
                      'reference_y_m': rounded(head_crown_y) if head_crown_y is not None else None})
    scale = float(np.linalg.norm(j[12]-j[0]))
    shoulders, hips = (j[16]+j[17])/2, (j[1]+j[2])/2
    trunk, axis = shoulders-hips, j[17]-j[16]
    width = float(np.linalg.norm(axis))
    if scale < .1 or width < .05 or np.linalg.norm(trunk) < .1:
        raise ValueError('degenerate torso or shoulder geometry')
    inclination = math.degrees(math.acos(float(np.clip(trunk[1]/np.linalg.norm(trunk), -1, 1))))
    torso_band = ('upright' if inclination < 8 else 'slightly inclined' if inclination < 20
                  else 'inclined' if inclination < 40 else 'strongly inclined')
    arms, legs = {}, {}
    for side, (sh, el, wr) in ARM_IDS.items():
        elbow = angle_at(j[sh], j[el], j[wr])
        segment_fraction = float(np.clip(np.dot(j[wr]-hips, trunk)/np.dot(trunk, trunk), 0, 1))
        distance_to_torso = float(np.linalg.norm(j[wr]-(hips+segment_fraction*trunk)))
        reach = distance_to_torso/scale
        along = float(np.dot(j[wr]-shoulders, axis/width)/width)
        own = along * (-1 if side == 'left' else 1)
        lateral = ('across_body' if own < -.7 else 'opposite_side' if own < -.25
                   else 'near_midline' if abs(along) <= .25 else 'own_side')
        arms[side] = {'joint_ids': [sh, el, wr], 'elbow_angle_deg': rounded(elbow),
                      'elbow_band': angle_band(elbow), 'wrist_world_xyz_m': [rounded(x) for x in j[wr]],
                      'shoulder_height_delta_m': rounded(j[wr, 1]-j[sh, 1]),
                      'waist_height_delta_m': rounded(j[wr, 1]-j[0, 1]),
                      'shoulder_height': relative_height(j[wr, 1]-j[sh, 1], scale),
                      'waist_height': relative_height(j[wr, 1]-j[0, 1], scale),
                      'above_head': bool(head_crown_y is not None and j[wr, 1] > head_crown_y + .08*scale),
                      'distance_to_torso_segment_m': rounded(distance_to_torso),
                      'nearest_torso_segment_fraction': rounded(segment_fraction),
                      'reach_ratio': rounded(reach),
                      'reach_band': 'near' if reach < .3 else 'away' if reach < .8 else 'well_away',
                      'shoulder_axis_ratio': rounded(along), 'own_side_ratio': rounded(own),
                      'lateral_band': lateral}
    for side, (hip, knee, ankle) in LEG_IDS.items():
        angle = angle_at(j[hip], j[knee], j[ankle])
        legs[side] = {'joint_ids': [hip, knee, ankle], 'knee_angle_deg': rounded(angle),
                      'knee_band': angle_band(angle)}
    separation = float(np.linalg.norm(j[7]-j[8]))
    stance = separation/scale
    return {'scale_m': rounded(scale), 'world_up': [0, 1, 0], 'head_reference': reference,
            'torso': {'inclination_deg': rounded(inclination), 'band': torso_band},
            'arms': arms, 'legs': legs,
            'stance': {'ankle_separation_m': rounded(separation), 'ratio': rounded(stance),
                       'band': 'narrow' if stance < .55 else 'moderate' if stance < 1 else 'wide'}}


def person_clauses(facts):
    band = facts['torso']['band']
    ankle_phrase = {'narrow': 'held close together', 'moderate': 'held moderately apart', 'wide': 'held well apart'}
    clauses = {'torso': 'upright with the shoulders above the hips' if band == 'upright'
               else f'{band} from vertical', 'stance': ankle_phrase[facts['stance']['band']]}
    lateral_phrases = {'own_side': 'on its own anatomical side', 'near_midline': 'near the torso midline',
                       'opposite_side': 'toward the opposite anatomical side',
                       'across_body': 'reaching across toward the opposite anatomical side'}
    for side in ('left', 'right'):
        arm = facts['arms'][side]
        clauses[f'{side}_arm'] = (f"has a {arm['elbow_band']} elbow, with the hand "
            f"{arm['shoulder_height']} shoulder height and {arm['waist_height']} waist height, "
            f"{lateral_phrases[arm['lateral_band']]}"
            + (', above head height' if arm['above_head'] else ''))
        clauses[f'{side}_leg'] = f"has a {facts['legs'][side]['knee_band']} knee"
    return clauses


def person_sentence(label, clauses):
    return (f"{label}'s torso is {clauses['torso']}. "
            f"{label}'s anatomical left arm {clauses['left_arm']}. "
            f"{label}'s anatomical right arm {clauses['right_arm']}. "
            f"{label}'s anatomical left leg {clauses['left_leg']}. "
            f"{label}'s anatomical right leg {clauses['right_leg']}. "
            f"{label}'s ankles are {clauses['stance']}.")


def layout_facts(a, b, left_identity):
    first, second = (a, b) if left_identity == 'A' else (b, a)
    cx1, cx2 = float(np.mean(first[:18, 0])), float(np.mean(second[:18, 0]))
    gap = abs(cx1-cx2)
    if gap < 20:
        band = 'nearly_aligned'
        text = 'In the target guide images, the two people have nearly aligned horizontal centers.'
    else:
        band = 'person_1_left' if cx1 < cx2 else 'person_1_right'
        side = 'left' if cx1 < cx2 else 'right'
        text = f"In the target guide images, Person 1's projected center lies to the {side} of Person 2's projected center."
    return {'person_1_center_x_px': rounded(cx1), 'person_2_center_x_px': rounded(cx2),
            'gap_px': rounded(gap), 'band': band, 'text': text}


def interaction_facts(joints, left_identity):
    if left_identity not in ('A', 'B'):
        raise ValueError('invalid source-left identity')
    order = (0, 1) if left_identity == 'A' else (1, 0)
    hits, clauses = [], []
    for number, actor in enumerate(order, start=1):
        other_number, other_actor = 3-number, 1-actor
        for side, wrist in (('left', 20), ('right', 21)):
            distances = [float(np.linalg.norm(joints[actor, wrist]-joints[other_actor, i])) for i in NEAR_INDICES]
            best = min(range(len(distances)), key=distances.__getitem__)
            index, distance = NEAR_INDICES[best], distances[best]
            if distance <= .20:
                hits.append({'person': str(number), 'side': side, 'wrist_index': wrist,
                             'identity': 'A' if actor == 0 else 'B', 'other_person': str(other_number),
                             'other_identity': 'A' if other_actor == 0 else 'B',
                             'other_index': index, 'other_part': PART_NAMES[index], 'distance_m': rounded(distance)})
                clauses.append(f"Person {number}'s anatomical {side} hand is near Person {other_number}'s {PART_NAMES[index]}.")
    return {'near_threshold_m': .20, 'near_hits': hits, 'text': ' '.join(clauses)}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def pair_id(split, row):
    return (f"{split}_{row['pair']}_{row['action']}_cam{row['camera_id']}_"
            f"{int(row['source_frame_id']):06d}_{int(row['target_frame_id']):06d}")


def target_key(split, row):
    return f"{split}__{row['sequence_id'].replace('/', '_')}_{int(row['target_frame_id']):06d}"


def measure_source_order(mask_a, mask_b):
    centroids, widths = [], []
    for path in (mask_a, mask_b):
        arr = np.asarray(Image.open(path).convert('L'))
        xs = np.nonzero(arr > 10)[1]
        if not xs.size:
            raise ValueError(f'empty source mask {path}')
        centroids.append(float(xs.mean()))
        widths.append(arr.shape[1])
    fraction = abs(centroids[0]-centroids[1])/max(widths)
    return {'resolvable': bool(fraction >= 20/512), 'cx_A': rounded(centroids[0]),
            'cx_B': rounded(centroids[1]), 'gap_fraction': rounded(fraction),
            'left_actor': 'A' if centroids[0] < centroids[1] else 'B'}


def build_bank(root=ROOT, exp=EXP, out=DEFAULT_OUT, ids=None):
    root, exp, out = Path(root), Path(exp), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'output is immutable; choose a new path: {out}')
    hash_cache = {}

    def reference(path):
        path = str(path)
        if path not in hash_cache:
            hash_cache[path] = {'path': path, 'sha256': sha256(path)}
        return dict(hash_cache[path])

    code_path = Path(__file__).resolve()
    code_bytes = code_path.read_bytes()
    code = {'path': str(out/'provenance/hi4d_grounded_v5.py'),
            'sha256': hashlib.sha256(code_bytes).hexdigest(), 'source_path': str(code_path)}
    segmentation_path = root / HEAD_SEGMENTATION
    segmentation = json.loads(segmentation_path.read_text(encoding='utf-8'))
    head_vertex_ids = segmentation.get('head')
    if not isinstance(head_vertex_ids, list) or not head_vertex_ids:
        raise ValueError('head vertices are missing from the SMPL segmentation')
    segmentation_source = reference(segmentation_path)
    manifest_root = root / 'datasets/Hi4D_pilot_v1/final_manifests'
    manifests, manifest_sources, old_banks, bank_sources = {}, {}, {}, {}
    selected = []
    wanted = set(ids or [])
    for split in ('test', 'val', 'train'):
        path = manifest_root / f'pairs_1500_{split}.jsonl'
        manifest_sources[split] = reference(path)
        for row in read_jsonl(path):
            manifests[pair_id(split, row)] = row
        bank = exp / f'v4_per_person/prompts/{split}.jsonl'
        bank_sources[split] = reference(bank)
        rows = read_jsonl(bank)
        old_banks[split] = rows
        selected.extend((split, rec) for rec in rows if not wanted or rec['pair_id'] in wanted)
    found = {rec['pair_id'] for _, rec in selected}
    if wanted-found:
        raise ValueError(f'pair IDs absent from v4 bank: {sorted(wanted-found)}')
    if not wanted and len(selected) != 6558:
        raise ValueError(f'expected complete v4 bank of 6558, got {len(selected)}')
    if not selected:
        raise ValueError('no selected rows')
    targets, source_orders, cache_records = {}, {}, {}
    new_rows = {split: [] for split in ('test', 'val', 'train')}
    for split, old in selected:
        row = manifests[old['pair_id']]
        key = target_key(split, row)
        left = old.get('left_actor')
        if left not in ('A', 'B') or old.get('side_ambiguous'):
            raise ValueError(f"{old['pair_id']}: invalid or ambiguous identity contract")
        mask_key = (row['source_person_mask_A'], row['source_person_mask_B'])
        if mask_key not in source_orders:
            source_orders[mask_key] = measure_source_order(*mask_key)
        measured_order = source_orders[mask_key]
        if not measured_order['resolvable'] or left != measured_order['left_actor']:
            raise ValueError(f"{old['pair_id']}: source-left identity no longer matches current masks")
        if key not in targets:
            base = Path(row['target_pose_A_npy']).parents[2]
            raw_path = root / f"datasets/Hi4D_pilot_v1/raw/{row['pair']}/{row['action']}/smpl/{int(row['target_frame_id']):06d}.npz"
            meta_path = base / 'sequence_meta.json'
            camera_path = raw_path.parents[1] / 'cameras/rgb_cameras.npz'
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            with np.load(raw_path, allow_pickle=False) as raw:
                joints = raw['joints_3d'].astype(float)
                if 'verts' not in raw.files:
                    raise ValueError(f'{raw_path}: official vertices are required for the head crown')
                crowns = head_mesh_crowns(raw['verts'], head_vertex_ids)
            arrays = {i: np.load(row[f'target_pose_{i}_npy']) for i in ('A', 'B')}
            proof = validate_projection(joints, arrays['A'], arrays['B'], meta)
            sources = {'official_smpl': reference(raw_path), 'sequence_meta': reference(meta_path),
                       'official_camera_file': reference(camera_path), 'head_segmentation': segmentation_source}
            for i, identity in enumerate(('A', 'B')):
                head_reference = {'kind': 'smpl_head_mesh_max_world_y', 'part': 'head',
                                  'vertex_count': len(head_vertex_ids), 'official_actor_index': i,
                                  'mesh_source': reference(raw_path), 'segmentation_source': segmentation_source}
                facts = person_facts(joints[i], head_crown_y=float(crowns[i]), head_reference=head_reference)
                cache = {'schema': CACHE_SCHEMA, 'status': 'complete', 'target_key': key,
                         'split': split, 'pair': row['pair'], 'action': row['action'],
                         'camera_id': row['camera_id'], 'target_frame_id': int(row['target_frame_id']),
                         'identity': identity, 'official_actor_index': i, 'code': code,
                         'code_sha256': code['sha256'], 'coordinate_convention': 'official world +Y up; SMPL-24 anatomical sides',
                         'npy_columns': ['u', 'v', 'camera_Z', 'one'], 'thresholds': THRESHOLDS,
                         'sources': {**sources, 'npy': reference(row[f'target_pose_{identity}_npy']),
                                     'png': reference(row[f'target_pose_{identity}'])},
                         'projection': proof[identity], 'head_reference': facts['head_reference'],
                         'facts': facts, 'clauses': person_clauses(facts)}
                cache_records[(key, identity)] = cache
            targets[key] = {'joints': joints, 'arrays': arrays, 'sources': sources,
                            'paths': {i: row[f'target_pose_{i}_npy'] for i in ('A', 'B')}}
        target = targets[key]
        if any(target['paths'][i] != row[f'target_pose_{i}_npy'] for i in ('A', 'B')):
            raise ValueError(f'{key}: target-key collision')
        right = 'B' if left == 'A' else 'A'
        layout = layout_facts(target['arrays']['A'], target['arrays']['B'], left)
        interaction = interaction_facts(target['joints'], left)
        persons = {}
        for number, identity in enumerate((left, right), start=1):
            cache = cache_records[(key, identity)]
            rel = f'person_cache/{split}/{key}__{identity}.json'
            cache_text = json.dumps(cache, indent=2, ensure_ascii=False)+'\n'
            persons[f'person_{number}'] = {'identity': identity, 'official_actor_index': 0 if identity == 'A' else 1,
                'description': cache['clauses'], 'cache': rel, 'facts_cache': rel,
                'cache_sha256': text_sha(cache_text), 'problems': [], 'fallback_fields': []}
        sentence1 = person_sentence('Person 1', persons['person_1']['description'])
        sentence2 = person_sentence('Person 2', persons['person_2']['description'])
        semantics = ' '.join(x for x in (layout['text'], interaction['text'], sentence1, sentence2) if x)
        inference, training = (template.format(semantics=semantics) for template in (TEMPLATE_INFERENCE, TEMPLATE_TRAINING))
        updated = dict(old)
        updated.update({'schema': SCHEMA, 'left_actor': left, 'right_actor': right,
            'extracted_pose_semantics': semantics, 'rewritten_prompt': semantics,
            'compiled_prompt': training, 'compiled_prompt_training': training,
            'compiled_prompt_inference': inference, 'compiled_prompt_sha256': text_sha(training),
            'compiled_prompt_inference_sha256': text_sha(inference), 'per_person': persons,
            'pose_words': len(semantics.split()), 'interaction': interaction, 'projected_layout': layout,
            'grounding': {'schema': CACHE_SCHEMA, 'code': code, 'code_sha256': code['sha256'],
                'source_v4_bank': bank_sources[split], 'manifest': manifest_sources[split],
                'source_order_measured': measured_order, 'source_masks': {i: reference(row[f'source_person_mask_{i}']) for i in ('A', 'B')},
                'source_rgb': reference(row['source_rgb']), 'target_rgb': reference(row['target_rgb']),
                'target_guides': {i: reference(row[f'target_pose_{i}']) for i in ('A', 'B')},
                'target_combined_guide': reference(row['target_pose_combined']),
                'official_inputs': target['sources'], 'target_key': key}})
        new_rows[split].append(updated)
    if not wanted and (len(targets) != 1500 or len(cache_records) != 3000):
        raise ValueError(f'incomplete target coverage: {len(targets)} targets, {len(cache_records)} people')
    # All source checks have succeeded. Existing trees are always refused, even after a failed build.
    out.mkdir(parents=True, exist_ok=False)
    (out/'provenance').mkdir()
    (out/'provenance/hi4d_grounded_v5.py').write_bytes(code_bytes)
    for (key, identity), cache in cache_records.items():
        path = out / f"person_cache/{cache['split']}/{key}__{identity}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    summaries = {}
    for split, rows in new_rows.items():
        if not rows:
            continue
        records = out / f'records/{split}'
        records.mkdir(parents=True)
        for row in rows:
            (records / f"{row['pair_id']}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        text = '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows)+'\n'
        (out/'prompts').mkdir(exist_ok=True)
        for name in (f'{split}.jsonl', f'hi4d_{split}_prompts_v2.jsonl'):
            (out/'prompts'/name).write_text(text, encoding='utf-8')
        summaries[split] = {'rows': len(rows), 'bank': str(out/f'prompts/{split}.jsonl'), 'sha256': text_sha(text)}
    all_rows = [r for rows in new_rows.values() for r in rows]
    summary = {'schema': SCHEMA, 'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'output': str(out), 'code': code, 'thresholds': THRESHOLDS, 'source_banks': bank_sources,
               'head_reference': {'kind': 'smpl_head_mesh_max_world_y', 'part': 'head',
                                  'vertex_count': len(head_vertex_ids), 'segmentation_source': segmentation_source},
               'manifests': manifest_sources, 'rows': len(all_rows), 'targets': len(targets),
               'person_cache': len(cache_records), 'source_left_counts': dict(Counter(r['left_actor'] for r in all_rows)),
               'projected_layout_counts': dict(Counter(r['projected_layout']['band'] for r in all_rows)),
               'near_rows': sum(bool(r['interaction']['near_hits']) for r in all_rows), 'splits': summaries}
    (out/'report').mkdir()
    (out/'report/build_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    (out/'BUILD_COMPLETE.json').write_text(json.dumps({'schema': SCHEMA, 'summary_sha256': sha256(out/'report/build_summary.json'),
        'code_sha256': code['sha256'], 'banks': summaries}, indent=2)+'\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build')
    build.add_argument('--root', type=Path, default=ROOT)
    build.add_argument('--exp', type=Path, default=EXP)
    build.add_argument('--out', type=Path, default=DEFAULT_OUT)
    build.add_argument('--ids', default='')
    args = parser.parse_args()
    result = build_bank(args.root, args.exp, args.out, [x.strip() for x in args.ids.split(',') if x.strip()])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
