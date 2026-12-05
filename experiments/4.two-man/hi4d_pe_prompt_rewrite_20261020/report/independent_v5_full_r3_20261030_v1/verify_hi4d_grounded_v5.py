#!/usr/bin/env python3
"""Read-only v5 audit from official inputs, without importing producer code.

The source of truth is raw/smpl joints_3d and the manifest's camera and SMPL24
arrays. Text is validated using a closed grammar: every generated clause and
every byte of the assembled prompt must be accounted for.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from PIL import Image

SCHEMA = 'hi4d_pei2i_q4_plan_a_v5'
DEFAULT_ROOT = Path('/home/shangguanrz/project/pic-edit')
DEFAULT_EXP = DEFAULT_ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
FIELDS = ('torso', 'left_arm', 'right_arm', 'left_leg', 'right_leg', 'stance')
THRESHOLDS = {
    'elbow_knee_angle_deg': [165, 145, 100], 'torso_inclination_deg': [8, 20, 40],
    'hand_relative_height_torso': .12, 'hand_above_head_torso': .08,
    'torso_segment_distance_ratio': [.3, .8], 'ankle_separation_torso': [.55, 1.0],
    'lateral_own_shoulder_widths': [-.7, -.25, .25], 'interperson_near_m': .20,
    'projected_layout_gap_px': 20.0, 'source_resolvable_gap_fraction': 20 / 512,
    'projection_xy_atol_px': .001, 'projection_depth_atol_m': .00001,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def angle(u, v):
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    length = np.linalg.norm(u) * np.linalg.norm(v)
    if length < 1e-12:
        raise ValueError('degenerate 3D bone')
    # atan2 is stable for nearly straight joints and independent of producer acos.
    return math.degrees(math.atan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v)))


def recompute_geometry(joints):
    j = np.asarray(joints, dtype=np.float64)
    if j.shape != (24, 3) or not np.isfinite(j).all():
        raise ValueError(f'official joints must have shape (24, 3), got {j.shape}')
    shoulders, hips = j[[16, 17]].mean(axis=0), j[[1, 2]].mean(axis=0)
    scale = float(np.linalg.norm(j[12] - j[0]))
    if scale < 1e-8:
        raise ValueError('degenerate torso scale')
    shoulder_axis = j[17] - j[16]
    shoulder_width_squared = float(np.dot(shoulder_axis, shoulder_axis))
    if shoulder_width_squared < 1e-12:
        raise ValueError('degenerate shoulder width')
    trunk = shoulders - hips
    trunk_squared = float(np.dot(trunk, trunk))
    if trunk_squared < 1e-12:
        raise ValueError('degenerate torso segment')
    # Use a point-to-segment projection in full 3D. A wrist alongside a bent
    # torso can be close even when its world-horizontal offset is large.
    fractions = {side: min(1., max(0., float(np.dot(j[w] - hips, trunk) / trunk_squared)))
                 for side, w in {'left': 20, 'right': 21}.items()}
    return {
        'scale_m': scale,
        'torso_angle': angle(shoulders - hips, [0., 1., 0.]),
        'elbow_angles': {side: angle(j[a] - j[b], j[c] - j[b])
                         for side, (a, b, c) in {'left': (16, 18, 20), 'right': (17, 19, 21)}.items()},
        'knee_angles': {side: angle(j[a] - j[b], j[c] - j[b])
                        for side, (a, b, c) in {'left': (1, 4, 7), 'right': (2, 5, 8)}.items()},
        'hand_shoulder_dy_scale': {side: float((j[w, 1] - j[s, 1]) / scale)
                                   for side, (s, w) in {'left': (16, 20), 'right': (17, 21)}.items()},
        'hand_pelvis_dy_scale': {side: float((j[w, 1] - j[0, 1]) / scale)
                                for side, w in {'left': 20, 'right': 21}.items()},
        'hand_torso_segment_m': {side: float(np.linalg.norm(j[w] - (hips + fractions[side] * trunk)))
                                for side, w in {'left': 20, 'right': 21}.items()},
        'nearest_torso_segment_fraction': fractions,
        'hand_shoulder_axis': {side: float(np.dot(j[w] - shoulders, shoulder_axis) / shoulder_width_squared)
                              for side, w in {'left': 20, 'right': 21}.items()},
        'ankle_distance_m': float(np.linalg.norm(j[7] - j[8])),
    }


def recompute_proximity(people):
    """All four nearest 3D wrist/joint pairs; this does not establish contact."""
    joints = np.asarray(people, dtype=np.float64)
    candidates = [0, 12, 15, 16, 17, 18, 19, 20, 21, 4, 5, 7, 8]
    results = []
    for person, identity in enumerate(('A', 'B')):
        for side, wrist in (('left', 20), ('right', 21)):
            distances = np.linalg.norm(joints[1 - person, candidates] - joints[person, wrist], axis=1)
            nearest = int(np.argmin(distances))
            results.append({'identity': identity, 'side': side, 'other_joint': candidates[nearest],
                            'distance_m': float(distances[nearest])})
    return results


def projection_problems(raw_joints, meta, arrays):
    errors = []
    world = np.asarray(raw_joints, dtype=np.float64)
    if world.shape != (2, 24, 3) or not np.isfinite(world).all():
        return [f'raw_joints_shape:{world.shape}']
    camera = world @ np.asarray(meta['R_world_to_camera'], dtype=np.float64).T
    camera += np.asarray(meta['t_world_to_camera'], dtype=np.float64)
    hom = camera @ np.asarray(meta['K_512'], dtype=np.float64).T
    image = hom[..., :2] / hom[..., 2:]
    for i, identity in enumerate(('A', 'B')):
        a = np.asarray(arrays[identity])
        if a.shape != (24, 4) or not np.isfinite(a).all():
            errors.append(f'{identity}:npy_shape_or_nonfinite:{a.shape}')
            continue
        for name, observed, expected, tolerance in (
            ('xy', a[:, :2], image[i], 1e-3),
            ('camera_Z', a[:, 2], camera[i, :, 2], 1e-5),
            ('homogeneous_1', a[:, 3], np.ones(24), 1e-7),
        ):
            error = float(np.max(np.abs(observed - expected)))
            if error > tolerance:
                errors.append(f'{identity}:{name}:max_abs_error={error:.9g}')
    return errors


def camera_problems(meta, official, camera_id):
    """The processed metadata must still refer to the official selected camera."""
    indices = np.flatnonzero(np.asarray(official['ids']) == camera_id)
    if len(indices) != 1:
        return ['official_camera:id_missing_or_duplicated']
    index = int(indices[0])
    raw_k = np.asarray(official['intrinsics'][index], dtype=np.float64)
    raw_rt = np.asarray(official['extrinsics'][index], dtype=np.float64)
    checks = {
        'official_R': (meta['R_world_to_camera'], raw_rt[:, :3]),
        'official_t': (meta['t_world_to_camera'], raw_rt[:, 3]),
        'official_K': (meta['original_K'], raw_k),
        'crop_K_512': (meta['K_512'], np.asarray(meta['A_original_to_512']) @ raw_k),
    }
    errors = [name for name, (observed, expected) in checks.items()
              if not np.allclose(observed, expected, atol=1e-9, rtol=0)]
    if int(meta['camera_id']) != int(camera_id):
        errors.append('official_camera:metadata_id')
    if meta['extrinsic_mode'] != 'direct':
        errors.append('official_camera:unsupported_extrinsic_mode')
    return errors


@lru_cache(maxsize=None)
def mask_centroid(path):
    mask = np.asarray(Image.open(path).convert('L'))
    cols = np.nonzero(mask > 10)[1]
    if not cols.size:
        raise ValueError(f'empty person mask: {path}')
    return float(cols.mean()), int(mask.shape[1])


def source_measurement(manifest):
    a, width_a = mask_centroid(manifest['source_person_mask_A'])
    b, width_b = mask_centroid(manifest['source_person_mask_B'])
    return {'left_actor': 'A' if a < b else 'B', 'cx_A': a, 'cx_B': b,
            'gap_fraction': abs(a - b) / max(width_a, width_b),
            'resolvable': abs(a - b) / max(width_a, width_b) >= 20. / 512.}


def source_order_problems(row, manifest):
    measured = source_measurement(manifest)
    left = measured['left_actor']
    errors = []
    if not measured['resolvable']:
        errors.append('source_left:mask_centroids_unresolvable')
    if row.get('left_actor') != left:
        errors.append(f'source_left:expected={left}:actual={row.get("left_actor")}')
    if row.get('right_actor') != ('B' if left == 'A' else 'A'):
        errors.append('source_right:identity_mismatch')
    if row.get('side_ambiguous') is not False:
        errors.append('source_left:side_ambiguous')
    recorded = row.get('source_order', {})
    if recorded.get('left_actor') != left or recorded.get('resolvable') is not True:
        errors.append('source_order:evidence_mismatch')
    for field in ('cx_A', 'cx_B'):
        if field in recorded and abs(recorded[field] - measured[field]) > .051:
            errors.append(f'source_order:{field}:centroid_mismatch')
    return errors


def coverage_problems(rows, expected_by_split):
    errors = []
    counts = Counter(row['pair_id'] for row in rows)
    if any(count != 1 for count in counts.values()):
        errors.append('coverage:duplicate_pair_id')
    for split, expected in expected_by_split.items():
        observed = {row['pair_id'] for row in rows if row['split'] == split}
        if expected - observed:
            errors.append(f'coverage:{split}:missing_pair_ids={len(expected - observed)}')
        if observed - expected:
            errors.append(f'coverage:{split}:unexpected_pair_ids={len(observed - expected)}')
    if any(row['split'] not in expected_by_split for row in rows):
        errors.append('coverage:unknown_split')
    return errors


def joint_adjective(degrees):
    for limit, word in ((165., 'nearly straight'), (145., 'slightly bent'), (100., 'bent')):
        if degrees >= limit:
            return word
    return 'sharply bent'


def expected_facts(joints):
    """Independently derived values in the published v5 wire schema."""
    j = np.asarray(joints, dtype=np.float64)
    g = recompute_geometry(j)
    scale = g['scale_m']
    inclination = g['torso_angle']
    torso_words = next((word for limit, word in ((8, 'upright'), (20, 'slightly inclined'),
                       (40, 'inclined')) if inclination < limit), 'strongly inclined')
    arms, legs = {}, {}
    for side, ids in (('left', [16, 18, 20]), ('right', [17, 19, 21])):
        shoulder, _, wrist = ids
        along = g['hand_shoulder_axis'][side]
        own = along * (-1 if side == 'left' else 1)
        lateral = ('across_body' if own < -.7 else 'opposite_side' if own < -.25
                   else 'near_midline' if abs(along) <= .25 else 'own_side')
        reach = g['hand_torso_segment_m'][side] / scale
        height = lambda ratio: 'above' if ratio > .12 else 'below' if ratio < -.12 else 'near'
        arms[side] = {
            'joint_ids': ids, 'elbow_angle_deg': round(g['elbow_angles'][side], 6),
            'elbow_band': joint_adjective(g['elbow_angles'][side]),
            'wrist_world_xyz_m': [round(float(x), 6) for x in j[wrist]],
            'shoulder_height_delta_m': round(float(j[wrist, 1] - j[shoulder, 1]), 6),
            'waist_height_delta_m': round(float(j[wrist, 1] - j[0, 1]), 6),
            'shoulder_height': height(g['hand_shoulder_dy_scale'][side]),
            'waist_height': height(g['hand_pelvis_dy_scale'][side]),
            'above_head': bool(j[wrist, 1] - j[15, 1] > .08 * scale),
            'distance_to_torso_segment_m': round(g['hand_torso_segment_m'][side], 6),
            'nearest_torso_segment_fraction': round(g['nearest_torso_segment_fraction'][side], 6),
            'reach_ratio': round(reach, 6),
            'reach_band': 'near' if reach < .3 else 'away' if reach < .8 else 'well_away',
            'shoulder_axis_ratio': round(along, 6), 'own_side_ratio': round(own, 6), 'lateral_band': lateral,
        }
        legs[side] = {'joint_ids': [1, 4, 7] if side == 'left' else [2, 5, 8],
                      'knee_angle_deg': round(g['knee_angles'][side], 6),
                      'knee_band': joint_adjective(g['knee_angles'][side])}
    stance = g['ankle_distance_m'] / scale
    return {'scale_m': round(scale, 6), 'world_up': [0, 1, 0],
            'torso': {'inclination_deg': round(inclination, 6), 'band': torso_words},
            'arms': arms, 'legs': legs,
            'stance': {'ankle_separation_m': round(g['ankle_distance_m'], 6),
                       'ratio': round(stance, 6), 'band': 'narrow' if stance < .55 else 'moderate' if stance < 1 else 'wide'}}


def expected_clauses(joints):
    facts = expected_facts(joints)
    torso = facts['torso']['band']
    result = {'torso': 'upright with the shoulders above the hips' if torso == 'upright'
              else torso + ' from vertical',
              'stance': {'narrow': 'held close together', 'moderate': 'held moderately apart',
                         'wide': 'held well apart'}[facts['stance']['band']]}
    lateral_text = {'own_side': 'on its own anatomical side', 'near_midline': 'near the torso midline',
                    'opposite_side': 'toward the opposite anatomical side',
                    'across_body': 'reaching across toward the opposite anatomical side'}
    for side in ('left', 'right'):
        arm = facts['arms'][side]
        pieces = [f"has a {arm['elbow_band']} elbow, with the hand {arm['shoulder_height']} shoulder height",
                  f" and {arm['waist_height']} waist height, ",
                  lateral_text[arm['lateral_band']]]
        if arm['above_head']:
            pieces.append(', above head height')
        result[side + '_arm'] = ''.join(pieces)
        result[side + '_leg'] = 'has a ' + facts['legs'][side]['knee_band'] + ' knee'
    return result


def description_problems(description, joints):
    expected = expected_clauses(joints)
    errors = [f'{field}:clause_mismatch' for field in FIELDS if description.get(field) != expected[field]]
    if set(description) != set(FIELDS):
        errors.append('description:field_set')
    return errors


def expected_person_text(number, joints):
    c = expected_clauses(joints)
    label = f'Person {number}'
    parts = [f"{label}'s torso is {c['torso']}."]
    for side, part in (('left', 'arm'), ('right', 'arm'), ('left', 'leg'), ('right', 'leg')):
        parts.append(f"{label}'s anatomical {side} {part} {c[side + '_' + part]}.")
    parts.append(f"{label}'s ankles are {c['stance']}.")
    return ' '.join(parts)


def expected_prompt_texts(semantics):
    inference = (
        'Edit the two existing people in <image1> to match the interaction pose guided by the skeletons. '
        '<image2> defines the combined dual-person spatial layout, while <image3> guides Person 1, '
        'the person on the left in <image1>, and <image4> guides Person 2, the person on the right in <image1>. '
        "Anatomical left and right refer to each person's own body. Re-pose both individuals: " + semantics + ' '
        "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1> "
        'without identity swap, letting fabric folds, shadows, and occlusions adapt naturally to the new pose. '
        'Do not add new objects, do not copy appearance from the pose guides, and do not render skeleton lines or guide colors.'
    )
    training = (
        'Edit the two existing people in the source photograph to match the interaction pose described in this instruction. '
        'The combined dual-person skeleton defines their mutual spatial layout. Person 1 is the person on the left '
        'in the source photograph and follows the first isolated skeleton; Person 2 is the person on the right '
        "and follows the second isolated skeleton. Anatomical left and right refer to each person's own body. "
        "Re-pose both individuals: " + semantics + " Preserve both individuals' facial identities, hairstyles, clothing, "
        'and the studio background from the source photograph without identity swap, letting fabric folds, shadows, '
        'and occlusions adapt naturally to the new pose. Do not add new objects, do not copy appearance from the pose '
        'guides, and do not render skeleton lines or guide colors.'
    )
    return {'compiled_prompt': training, 'compiled_prompt_training': training, 'compiled_prompt_inference': inference}


def prompt_problems(row, expected_semantics):
    texts = expected_prompt_texts(expected_semantics)
    texts.update(extracted_pose_semantics=expected_semantics, rewritten_prompt=expected_semantics)
    errors = [field + ':text' for field, expected in texts.items() if row.get(field) != expected]
    for field, sha_field in (('compiled_prompt', 'compiled_prompt_sha256'),
                             ('compiled_prompt_inference', 'compiled_prompt_inference_sha256')):
        if row.get(sha_field) != text_sha256(row.get(field, '')):
            errors.append(sha_field + ':sha256')
    return errors


@lru_cache(maxsize=None)
def source_digest(path):
    return sha256(path)


def reference_problems(reference, expected_path):
    errors = []
    if reference.get('path') != str(expected_path):
        errors.append('path')
    if reference.get('sha256') != source_digest(str(expected_path)):
        errors.append('sha256')
    return errors


def value_problems(observed, expected, prefix=''):
    """Compare the entire fact schema, including extra and missing fields."""
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            return [prefix + ':type']
        errors = [] if set(observed) == set(expected) else [prefix + ':keys']
        for key in expected.keys() & observed.keys():
            errors.extend(value_problems(observed[key], expected[key], prefix + '.' + key))
        return errors
    if isinstance(expected, list):
        if not isinstance(observed, list) or len(observed) != len(expected):
            return [prefix + ':list_length_or_type']
        return [error for i, (a, b) in enumerate(zip(observed, expected))
                for error in value_problems(a, b, prefix + f'[{i}]')]
    if isinstance(expected, bool):
        return [] if type(observed) is bool and observed == expected else [prefix + ':bool']
    if isinstance(expected, (int, float)):
        tolerance = 2e-5 if prefix.endswith(('_angle_deg', '.inclination_deg')) else 2e-6
        return ([] if isinstance(observed, (int, float)) and not isinstance(observed, bool)
                and math.isfinite(observed) and abs(observed - expected) <= tolerance else [prefix + ':number'])
    return [] if observed == expected else [prefix + ':value']


def person_binding_problems(persons, source_left):
    errors = []
    order = (source_left, 'B' if source_left == 'A' else 'A')
    for number, identity in enumerate(order, start=1):
        person = persons.get(f'person_{number}', {})
        if (person.get('identity') != identity
                or person.get('official_actor_index') != (0 if identity == 'A' else 1)):
            errors.append(f'person_{number}:identity_binding')
    if set(persons) != {'person_1', 'person_2'}:
        errors.append('per_person:field_set')
    return errors


def expected_interaction(joints, source_left):
    names = {0: 'waist', 12: 'base of the neck', 15: 'head',
             16: 'anatomical left shoulder', 17: 'anatomical right shoulder',
             18: 'anatomical left elbow', 19: 'anatomical right elbow',
             20: 'anatomical left hand', 21: 'anatomical right hand',
             4: 'anatomical left knee', 5: 'anatomical right knee',
             7: 'anatomical left ankle', 8: 'anatomical right ankle'}
    numbers = {source_left: 1, 'B' if source_left == 'A' else 'A': 2}
    candidates = sorted(recompute_proximity(joints), key=lambda hit: (numbers[hit['identity']], hit['side']))
    hits, sentences = [], []
    for hit in candidates:
        if hit['distance_m'] > .20:
            continue
        number, side = numbers[hit['identity']], hit['side']
        other = 3 - number
        part = names[hit['other_joint']]
        hits.append({'person': str(number), 'side': side, 'wrist_index': 20 if side == 'left' else 21,
                     'identity': hit['identity'], 'other_person': str(other),
                     'other_identity': 'B' if hit['identity'] == 'A' else 'A',
                     'other_index': hit['other_joint'], 'other_part': part,
                     'distance_m': round(hit['distance_m'], 6)})
        sentences.append(f"Person {number}'s anatomical {side} hand is near Person {other}'s {part}.")
    return {'near_threshold_m': .20, 'near_hits': hits, 'text': ' '.join(sentences)}


def expected_layout(arrays, source_left):
    order = (source_left, 'B' if source_left == 'A' else 'A')
    centers = [float(np.mean(arrays[identity][:18, 0])) for identity in order]
    gap = abs(centers[0] - centers[1])
    if gap < 20:
        band, text = 'nearly_aligned', 'In the target guide images, the two people have nearly aligned horizontal centers.'
    else:
        side = 'left' if centers[0] < centers[1] else 'right'
        band = 'person_1_' + side
        text = f"In the target guide images, Person 1's projected center lies to the {side} of Person 2's projected center."
    return {'person_1_center_x_px': round(centers[0], 6), 'person_2_center_x_px': round(centers[1], 6),
            'gap_px': round(gap, 6), 'band': band, 'text': text}


def manifest_id(split, row):
    return (f"{split}_{row['pair']}_{row['action']}_cam{row['camera_id']}_"
            f"{int(row['source_frame_id']):06d}_{int(row['target_frame_id']):06d}")


def manifest_target(split, row):
    return f"{split}__{row['sequence_id'].replace('/', '_')}_{int(row['target_frame_id']):06d}"


def load_target_evidence(manifest, root):
    raw_path = root / 'datasets/Hi4D_pilot_v1/raw' / manifest['pair'] / manifest['action'] / 'smpl' / f"{int(manifest['target_frame_id']):06d}.npz"
    meta_path = Path(manifest['target_pose_A_npy']).parents[2] / 'sequence_meta.json'
    camera_path = raw_path.parents[1] / 'cameras/rgb_cameras.npz'
    with np.load(raw_path, allow_pickle=False) as raw:
        joints = raw['joints_3d'].astype(np.float64)
    meta = read_json(meta_path)
    arrays = {identity: np.load(manifest[f'target_pose_{identity}_npy'], allow_pickle=False) for identity in ('A', 'B')}
    with np.load(camera_path, allow_pickle=False) as cameras:
        errors = ['camera:' + error for error in camera_problems(meta, cameras, manifest['camera_id'])]
    errors.extend('projection:' + error for error in projection_problems(joints, meta, arrays))
    camera = joints @ np.asarray(meta['R_world_to_camera']).T + np.asarray(meta['t_world_to_camera'])
    image = camera @ np.asarray(meta['K_512']).T
    image = image[..., :2] / image[..., 2:]
    projection = {
        identity: {'official_actor_index': index,
                   'xy_max_abs_error_px': float(np.max(np.abs(image[index] - arrays[identity][:, :2]))),
                   'depth_max_abs_error_m': float(np.max(np.abs(camera[index, :, 2] - arrays[identity][:, 2])))}
        for index, identity in enumerate(('A', 'B'))}
    return {'joints': joints, 'arrays': arrays, 'errors': errors, 'projection': projection,
            'sources': {'official_smpl': raw_path, 'sequence_meta': meta_path, 'official_camera_file': camera_path},
            'input_paths': {field: manifest[field] for field in
                            ('target_pose_A_npy', 'target_pose_B_npy', 'target_pose_A', 'target_pose_B')}}


def cache_problems(cache, manifest, identity, split, target, code_path):
    actor = 0 if identity == 'A' else 1
    key = manifest_target(split, manifest)
    expected_metadata = {
        'schema': 'hi4d_grounded_person_v5', 'status': 'complete', 'target_key': key,
        'split': split, 'pair': manifest['pair'], 'action': manifest['action'],
        'camera_id': manifest['camera_id'], 'target_frame_id': int(manifest['target_frame_id']),
        'identity': identity, 'official_actor_index': actor,
        'code_sha256': source_digest(str(code_path)),
        'coordinate_convention': 'official world +Y up; SMPL-24 anatomical sides',
        'npy_columns': ['u', 'v', 'camera_Z', 'one'], 'thresholds': THRESHOLDS,
    }
    errors = []
    for field, expected in expected_metadata.items():
        errors.extend(value_problems(cache.get(field), expected, field))
    errors.extend('code:' + error for error in reference_problems(cache.get('code', {}), code_path))
    sources = {**target['sources'], 'npy': Path(manifest[f'target_pose_{identity}_npy']),
               'png': Path(manifest[f'target_pose_{identity}'])}
    if set(cache.get('sources', {})) != set(sources):
        errors.append('sources:keys')
    for field, path in sources.items():
        errors.extend('sources.' + field + ':' + error for error in reference_problems(cache.get('sources', {}).get(field, {}), path))
    errors.extend(value_problems(cache.get('facts'), expected_facts(target['joints'][actor]), 'facts'))
    errors.extend('clauses.' + error for error in description_problems(cache.get('clauses', {}), target['joints'][actor]))
    errors.extend(value_problems(cache.get('projection'), target['projection'][identity], 'projection'))
    return errors


def row_problems(row, manifest, split, target, bank, exp, root):
    errors = source_order_problems(row, manifest)
    for field in ('split', 'sequence_id', 'pair', 'action', 'camera_id', 'source_frame_id', 'target_frame_id'):
        if row.get(field) != manifest.get(field):
            errors.append('manifest.' + field)
    if row.get('schema') != SCHEMA:
        errors.append('schema')
    left = source_measurement(manifest)['left_actor']
    order = (left, 'B' if left == 'A' else 'A')
    persons = row.get('per_person', {})
    errors.extend(person_binding_problems(persons, left))
    key = manifest_target(split, manifest)
    for number, identity in enumerate(order, start=1):
        person = persons.get(f'person_{number}', {})
        rel = f'person_cache/{split}/{key}__{identity}.json'
        for field in ('cache', 'facts_cache'):
            if person.get(field) != rel:
                errors.append(f'person_{number}.{field}:path')
        if person.get('cache_sha256') != source_digest(str(bank / rel)):
            errors.append(f'person_{number}.cache_sha256')
        errors.extend(f'person_{number}.description.' + error for error in description_problems(
            person.get('description', {}), target['joints'][0 if identity == 'A' else 1]))
        if person.get('problems') != [] or person.get('fallback_fields') != []:
            errors.append(f'person_{number}:unresolved_or_fallback')
    interaction = expected_interaction(target['joints'], left)
    layout = expected_layout(target['arrays'], left)
    errors.extend(value_problems(row.get('interaction'), interaction, 'interaction'))
    errors.extend(value_problems(row.get('projected_layout'), layout, 'projected_layout'))
    segments = [layout['text'], interaction['text']] + [expected_person_text(i + 1, target['joints'][0 if identity == 'A' else 1]) for i, identity in enumerate(order)]
    semantics = ' '.join(segment for segment in segments if segment)
    errors.extend(prompt_problems(row, semantics))
    if row.get('pose_words') != len(semantics.split()):
        errors.append('pose_words')
    grounding = row.get('grounding', {})
    for field, expected in (('schema', 'hi4d_grounded_person_v5'), ('target_key', key),
                            ('code_sha256', source_digest(str(bank / 'provenance/hi4d_grounded_v5.py')))):
        if grounding.get(field) != expected:
            errors.append('grounding.' + field)
    source_paths = {
        'code': bank / 'provenance/hi4d_grounded_v5.py',
        'source_v4_bank': exp / f'v4_per_person/prompts/{split}.jsonl',
        'manifest': root / f'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_{split}.jsonl',
        'source_rgb': Path(manifest['source_rgb']), 'target_rgb': Path(manifest['target_rgb']),
        'target_combined_guide': Path(manifest['target_pose_combined']),
    }
    for field, path in source_paths.items():
        errors.extend('grounding.' + field + ':' + error for error in reference_problems(grounding.get(field, {}), path))
    for section, paths in (('official_inputs', target['sources']),
                           ('source_masks', {i: Path(manifest[f'source_person_mask_{i}']) for i in ('A', 'B')}),
                           ('target_guides', {i: Path(manifest[f'target_pose_{i}']) for i in ('A', 'B')})):
        if set(grounding.get(section, {})) != set(paths):
            errors.append('grounding.' + section + ':keys')
        for field, path in paths.items():
            errors.extend('grounding.' + section + '.' + field + ':' + error
                          for error in reference_problems(grounding.get(section, {}).get(field, {}), path))
    measured = {k: round(v, 6) if type(v) is float else v for k, v in source_measurement(manifest).items()}
    errors.extend(value_problems(grounding.get('source_order_measured'), measured, 'grounding.source_order_measured'))
    record = read_json(bank / f"records/{split}/{row['pair_id']}.json")
    if record != row:
        errors.append('record:differs_from_bank')
    return errors


def audit_bank(root, exp, bank, out, ids=None):
    """Read every artifact; write a new audit directory only after all checks."""
    root, exp, bank, out = map(Path, (root, exp, bank, out))
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'audit output already exists; choose a new --out: {out}')
    all_manifest, expected_ids = {}, {split: set() for split in ('test', 'val', 'train')}
    wanted = set(ids or [])
    excluded = []
    for split in expected_ids:
        for manifest in read_jsonl(root / f'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_{split}.jsonl'):
            pair_id = manifest_id(split, manifest)
            all_manifest[pair_id] = (split, manifest)
            if (not wanted or pair_id in wanted) and source_measurement(manifest)['resolvable']:
                expected_ids[split].add(pair_id)
            elif not wanted and not source_measurement(manifest)['resolvable']:
                excluded.append(pair_id)
    errors, rows, checked_rows = [], [], []
    def add(unit, unit_id, problems):
        errors.extend({'unit': unit, 'id': unit_id, 'problem': problem} for problem in problems)
    add('coverage', 'requested_ids', [f'unknown_pair_id:{value}' for value in wanted - set(all_manifest)])
    split_counts = Counter()
    for split in expected_ids:
        path = bank / f'prompts/{split}.jsonl'
        if not path.is_file():
            add('bank', split, ['missing_split'] if expected_ids[split] else [])
            continue
        these = read_jsonl(path)
        split_counts[split] = len(these)
        rows.extend(these)
        add('bank', split, ['split_field'] if any(row.get('split') != split for row in these) else [])
        alias = bank / f'prompts/hi4d_{split}_prompts_v2.jsonl'
        add('bank', split, ['alias_sha256'] if not alias.is_file() or sha256(alias) != sha256(path) else [])
    add('coverage', 'rows', coverage_problems(rows, expected_ids))
    targets, cache_ids = {}, set()
    grammar_counts, nonverbalized_counts = Counter(), Counter()
    for row in rows:
        pair_id = row.get('pair_id')
        if pair_id not in all_manifest:
            add('row', str(pair_id), ['manifest_missing'])
            continue
        split, manifest = all_manifest[pair_id]
        key = manifest_target(split, manifest)
        try:
            if key not in targets:
                evidence = load_target_evidence(manifest, root)
                targets[key] = evidence
                add('target', key, evidence['errors'])
                for identity in ('A', 'B'):
                    rel = f'person_cache/{split}/{key}__{identity}.json'
                    cache_ids.add(rel)
                    cache = read_json(bank / rel)
                    add('cache', key + '__' + identity, cache_problems(cache, manifest, identity, split, evidence, bank / 'provenance/hi4d_grounded_v5.py'))
                    facts = expected_facts(evidence['joints'][0 if identity == 'A' else 1])
                    for side in ('left', 'right'):
                        for field in ('elbow_band', 'shoulder_height', 'waist_height', 'lateral_band', 'above_head'):
                            grammar_counts[f'arm.{field}:{facts["arms"][side][field]}'] += 1
                        nonverbalized_counts['torso_segment_reach_band:' + facts['arms'][side]['reach_band']] += 1
                        grammar_counts['leg.knee_band:' + facts['legs'][side]['knee_band']] += 1
                    grammar_counts['torso:' + facts['torso']['band']] += 1
                    grammar_counts['stance:' + facts['stance']['band']] += 1
            evidence = targets[key]
            # A duplicated target key must still refer to the same original assets.
            for field, reference in evidence['input_paths'].items():
                if manifest[field] != reference:
                    add('target', key, ['target_key_path_collision'])
            row_errors = row_problems(row, manifest, split, evidence, bank, exp, root)
            add('row', pair_id, row_errors)
            checked_rows.append({'pair_id': pair_id, 'target_key': key, 'split': split,
                                 'source_left': source_measurement(manifest)['left_actor'],
                                 'prompt_sha256': row.get('compiled_prompt_sha256'), 'problems': row_errors})
        except (OSError, ValueError, KeyError, TypeError) as error:
            add('row', pair_id, [f'validation_exception:{type(error).__name__}:{error}'])
    observed_caches = {str(path.relative_to(bank)).replace('\\', '/') for path in (bank / 'person_cache').glob('*/*.json')}
    if observed_caches != cache_ids:
        add('coverage', 'person_cache', [f'missing={len(cache_ids - observed_caches)}:extra={len(observed_caches - cache_ids)}'])
    observed_records = {str(path.relative_to(bank)).replace('\\', '/') for path in (bank / 'records').glob('*/*.json')}
    expected_records = {f"records/{row['split']}/{row['pair_id']}.json" for row in rows}
    if observed_records != expected_records:
        add('coverage', 'records', [f'missing={len(expected_records - observed_records)}:extra={len(observed_records - expected_records)}'])
    if not wanted:
        for label, actual, expected in (('rows', len(rows), 6558), ('targets', len(targets), 1500), ('persons', len(cache_ids), 3000)):
            if actual != expected:
                add('coverage', label, [f'actual={actual}:expected={expected}'])
        if dict(split_counts) != {'test': 600, 'val': 600, 'train': 5358}:
            add('coverage', 'splits', [f'counts={dict(split_counts)}'])
    marker = read_json(bank / 'BUILD_COMPLETE.json')
    build_summary = read_json(bank / 'report/build_summary.json')
    if marker.get('schema') != SCHEMA or marker.get('summary_sha256') != sha256(bank / 'report/build_summary.json'):
        add('build_marker', 'BUILD_COMPLETE', ['schema_or_summary_sha256'])
    for split, count in split_counts.items():
        declared = build_summary.get('splits', {}).get(split, {})
        if declared.get('rows') != count or declared.get('sha256') != sha256(bank / f'prompts/{split}.jsonl'):
            add('build_summary', split, ['count_or_bank_sha256'])
        if marker.get('banks', {}).get(split) != declared:
            add('build_marker', split, ['banks_differ_from_summary'])
    unit_failures = Counter(error['unit'] for error in errors)
    summary = {
        'schema': 'hi4d_grounded_v5_independent_audit_v1', 'status': 'PASS' if not errors else 'FAIL',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'bank': str(bank),
        'validator': {'path': str(out / 'verify_hi4d_grounded_v5.py'), 'sha256': sha256(__file__),
                      'source_path': str(Path(__file__).resolve())},
        'producer': {'path': str(bank / 'provenance/hi4d_grounded_v5.py'), 'sha256': sha256(bank / 'provenance/hi4d_grounded_v5.py')},
        'counts': {'rows': len(rows), 'rows_checked': len(checked_rows), 'targets': len(targets), 'persons': len(cache_ids),
                   'split_rows': dict(split_counts), 'unresolvable_manifest_rows_excluded': len(excluded),
                   'source_left': dict(Counter(item['source_left'] for item in checked_rows))},
        'checks': ['official raw 3D SMPL24 joints', 'official camera ID/R/t/K and crop K_512',
                   'projection xy/camera_Z/one and A/B identity', 'all numeric facts and categories',
                   'all six clauses and exact full training/inference/semantic text',
                   'source-left masks and anatomical limb IDs', 'all source/cache/prompt SHA256',
                   'exact manifest row/split coverage, cache and record sets, bank aliases/build marker'],
        'grammar_variant_counts': dict(sorted(grammar_counts.items())),
        'nonverbalized_fact_counts': dict(sorted(nonverbalized_counts.items())),
        'error_count': len(errors), 'errors_by_unit': dict(unit_failures),
        'unique_failed_rows': len({error['id'] for error in errors if error['unit'] == 'row'}),
        'error_examples': errors[:30], 'excluded_manifest_pair_ids': excluded,
        'bank_sha256': {split: sha256(bank / f'prompts/{split}.jsonl') for split in split_counts},
        'limitations': ['Joint nearness is not a surface-contact test.',
                        'No floor-contact or head-yaw facts are asserted or certified.',
                        'Visual semantic review and consumer/frozen-cache execution are separate checks.'],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / 'verify_hi4d_grounded_v5.py').write_bytes(Path(__file__).read_bytes())
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for name, items in (('errors.jsonl', errors), ('checked_rows.jsonl', checked_rows)):
        (out / name).write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--exp', type=Path, default=DEFAULT_EXP)
    parser.add_argument('--bank', type=Path, default=DEFAULT_EXP / 'v5_grounded_3d_20261030_r3')
    parser.add_argument('--out', type=Path, required=True, help='new audit directory; existing output is refused')
    parser.add_argument('--ids', default='', help='exact expected pilot IDs; omit to require the complete 6558-row bank')
    args = parser.parse_args()
    result = audit_bank(args.root, args.exp, args.bank, args.out, [item.strip() for item in args.ids.split(',') if item.strip()])
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
