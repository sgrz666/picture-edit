#!/usr/bin/env python3
"""Read-only semantic review using official raw SMPL joints and mesh vertices.

This deliberately does not import the bank producer or its verifier. Cache files
are read for paths and published prose; geometric evidence is rebuilt from raw.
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

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', type=Path, default=EXP/'v5_grounded_3d_20261030_r3')
    p.add_argument('--out', type=Path, default=EXP/'report/recheck_v5_20261030_v1/semantics.json')
    p.add_argument('--inspect', action='store_true')
    p.add_argument('--stdout-only', action='store_true', help='Recompute and print summary without writing a report')
    args = p.parse_args()
    seg_path = ROOT/'add/hi4d_contact_semantics_v1/assets/smpl_vert_segmentation.json'
    seg = json.loads(seg_path.read_text())
    samples = sorted((args.bank/'person_cache').glob('*/*.json'))
    first = json.loads(samples[0].read_text())
    raw_path = Path(first['sources']['official_smpl']['path'])
    if args.inspect:
        with np.load(raw_path, allow_pickle=False) as raw:
            print(json.dumps({'raw_path': str(raw_path), 'raw': {k: {'shape': list(raw[k].shape), 'dtype': str(raw[k].dtype)} for k in raw.files}, 'segmentation': {k: len(v) for k,v in seg.items()}}, indent=2))
        return
    if args.out.exists() and not args.stdout_only:
        raise FileExistsError(args.out)
    rows = []
    references = {}
    for split in ('test', 'val', 'train'):
        for line in (args.bank/f'prompts/{split}.jsonl').read_text().splitlines():
            row = json.loads(line)
            rows.append(row)
            for number in (1, 2):
                cp = row['per_person'][f'person_{number}']['cache']
                references.setdefault(cp, []).append({'pair_id': row['pair_id'], 'person': number, 'source_rgb': row['grounding']['source_rgb']['path'], 'target_rgb': row['grounding']['target_rgb']['path']})
    records, count = [], Counter()
    raw_cache = {}
    input_examples = {}
    for cp in samples:
        cache = json.loads(cp.read_text())
        src = Path(cache['sources']['official_smpl']['path'])
        if src not in raw_cache:
            with np.load(src, allow_pickle=False) as raw:
                raw_cache[src] = {k: raw[k].astype(float) for k in ('joints_3d', 'verts') if k in raw.files}
                if 'verts' not in raw_cache[src]:
                    for key in ('vertices', 'verts_3d'):
                        if key in raw.files:
                            raw_cache[src]['verts'] = raw[key].astype(float)
            input_examples.setdefault('raw_shape', {k: list(v.shape) for k,v in raw_cache[src].items()})
        raw = raw_cache[src]
        actor = 0 if cache['identity'] == 'A' else 1
        j, verts = raw['joints_3d'][actor], raw['verts'][actor]
        scale = float(np.linalg.norm(j[12]-j[0]))
        shoulder_mid = (j[16]+j[17])/2
        hip_mid = (j[1]+j[2])/2
        trunk = shoulder_mid-hip_mid
        incline = math.degrees(math.atan2(float(np.linalg.norm(trunk[[0,2]])), float(trunk[1])))
        axis = j[17]-j[16]
        width = float(np.linalg.norm(axis))
        axis_orthogonal = axis - trunk*np.dot(axis, trunk)/np.dot(trunk, trunk)
        # The segmentation labels provide a mesh-defined head surface, without
        # using posed joint15 as a surrogate for the crown.
        head_ids = np.asarray(seg['head'], dtype=int)
        head_top = float(np.max(verts[head_ids,1]))
        head_bottom = float(np.min(verts[head_ids,1]))
        ankle_sep = float(np.linalg.norm(j[7]-j[8]))
        ankle_horizontal = float(np.linalg.norm((j[7]-j[8])[[0,2]]))
        item = {'cache': str(cp.relative_to(args.bank)), 'identity': cache['identity'], 'official_actor_index': actor,
                'target_key': cache['target_key'], 'raw': str(src), 'raw_sha256': digest(src),
                'references': references[str(cp.relative_to(args.bank))],
                'scale_m': scale, 'torso_inclination_deg': incline,
                'shoulder_axis_vertical_fraction': float(abs(axis[1])/width),
                'head_joint_y_m': float(j[15,1]), 'head_mesh_top_y_m': head_top,
                'head_mesh_bottom_y_m': head_bottom,
                'ankle_separation_m': ankle_sep, 'ankle_horizontal_separation_m': ankle_horizontal,
                'published_clauses': cache['clauses'], 'arms': {}}
        count['persons'] += 1
        count['torso_over_90_deg'] += incline > 90
        count['ankle_vertical_separation_over_10cm'] += abs(j[7,1]-j[8,1]) > .1
        count['head_joint_inside_head_height_extent'] += head_bottom <= j[15,1] <= head_top
        for side, sh, elbow, wrist, hand in (('left',16,18,20,22), ('right',17,19,21,23)):
            own_sign = -1 if side == 'left' else 1
            lateral = own_sign*float(np.dot(j[wrist]-shoulder_mid, axis))/width**2
            orthogonal_lateral = own_sign*float(np.dot(j[wrist]-shoulder_mid, axis_orthogonal))/float(np.dot(axis_orthogonal,axis_orthogonal))
            axis_horizontal = axis.copy()
            axis_horizontal[1] = 0
            horizontal_lateral = own_sign*float(np.dot(j[wrist]-shoulder_mid, axis_horizontal))/float(np.dot(axis_horizontal,axis_horizontal))
            wrist_y = float(j[wrist,1])
            hand_ids = np.asarray(sorted(set(seg[side+'Hand']) | set(seg[side+'HandIndex1'])), dtype=int)
            hand_top = float(np.max(verts[hand_ids,1]))
            hand_bottom = float(np.min(verts[hand_ids,1]))
            above_phrase = 'above head height' in cache['clauses'][side+'_arm']
            metric = {'shoulder_joint_id': sh, 'elbow_joint_id': elbow, 'wrist_joint_id': wrist,
                      'hand_joint_id': hand, 'wrist_y_m': wrist_y,
                      'hand_joint_y_m': float(j[hand,1]), 'hand_mesh_top_y_m': hand_top,
                      'hand_mesh_bottom_y_m': hand_bottom,
                      'wrist_above_head_joint_m': wrist_y-float(j[15,1]),
                      'wrist_above_head_mesh_top_m': wrist_y-head_top,
                      'hand_joint_above_head_mesh_top_m': float(j[hand,1])-head_top,
                      'hand_mesh_top_above_head_mesh_top_m': hand_top-head_top,
                      'shoulder_delta_m': wrist_y-float(j[sh,1]),
                      'waist_delta_m': wrist_y-float(j[0,1]),
                      'own_side_ratio_from_shoulder_axis': lateral,
                      'own_side_ratio_from_trunk_orthogonal_axis': orthogonal_lateral,
                      'own_side_ratio_from_world_horizontal_axis': horizontal_lateral,
                      'above_head_height_phrase': above_phrase,
                      'shoulder_height_threshold_m': .12*scale,
                      'clause': cache['clauses'][side+'_arm']}
            item['arms'][side] = metric
            count['arms'] += 1
            count['above_head_height_phrases'] += above_phrase
            count['above_head_wrist_below_mesh_crown'] += above_phrase and wrist_y < head_top
            count['above_head_hand_joint_below_mesh_crown'] += above_phrase and j[hand,1] < head_top
            count['above_head_entire_hand_mesh_below_mesh_crown'] += above_phrase and hand_top < head_top
            count['across_body_phrases'] += 'reaching across' in metric['clause']
            count['opposite_side_phrases'] += 'toward the opposite' in metric['clause'] and 'reaching across' not in metric['clause']
            count['opposite_phrase_but_orthogonal_axis_own_side'] += 'toward the opposite' in metric['clause'] and orthogonal_lateral > .25
            count['opposite_phrase_but_horizontal_axis_own_side'] += 'toward the opposite' in metric['clause'] and horizontal_lateral > .25
        records.append(item)
    above = [(x,side,a) for x in records for side,a in x['arms'].items() if a['above_head_height_phrase']]
    above.sort(key=lambda x: x[2]['hand_mesh_top_above_head_mesh_top_m'])
    across = [(x,side,a) for x in records for side,a in x['arms'].items() if 'reaching across' in a['clause']]
    opposite = [(x,side,a) for x in records for side,a in x['arms'].items() if 'toward the opposite' in a['clause'] and 'reaching across' not in a['clause']]
    def selected(entries):
        return [{**{k:x[k] for k in ('target_key','identity','official_actor_index','raw','raw_sha256','cache','references','torso_inclination_deg','shoulder_axis_vertical_fraction','head_joint_y_m','head_mesh_top_y_m')}, 'side': side, 'arm': a} for x,side,a in entries]
    count = {k: int(v) for k,v in count.items()}
    out = {'audit': 'independent_raw_smpl_semantic_review', 'created_utc': datetime.now(timezone.utc).isoformat(),
           'bank': str(args.bank), 'bank_rows': len(rows), 'counts': dict(count),
           'raw_schema': input_examples,
           'segmentation': {'path': str(seg_path), 'sha256': digest(seg_path), 'head_vertices': len(seg['head'])},
           'scope': 'Counts are unique target-person/arm facts; row reuse is not an error-rate estimate. Head-height and tilted shoulder-axis language require semantic/visual review, not agreement with producer grammar.',
           'above_head_cases': selected(above), 'across_body_cases': selected(across),
           'opposite_side_cases': selected(opposite),
           'torso_over_90_cases': [x for x in records if x['torso_inclination_deg'] > 90],
           'largest_ankle_vertical_cases': sorted(records, key=lambda x: x['ankle_separation_m']-x['ankle_horizontal_separation_m'], reverse=True)[:15],
           'records': records}
    if not args.stdout_only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps({'output': str(args.out), 'counts': dict(count), 'above_head_most_negative': selected(above[:8]), 'across_body_cases': selected(across)}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
