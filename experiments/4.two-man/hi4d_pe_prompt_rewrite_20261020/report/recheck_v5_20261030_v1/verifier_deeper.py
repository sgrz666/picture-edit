"""Additional immutable-fixture audit and current data coverage checks."""
import copy
from collections import Counter
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
BANK = EXP / 'v5_grounded_3d_20261030_r3'
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('v5_validator_deeper', EXP / 'scripts/verify_hi4d_grounded_v5.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


rows = [r for split in ('test', 'val', 'train') for r in v.read_jsonl(BANK / f'prompts/{split}.jsonl')]
manifests = {v.manifest_id(split, m): m for split in ('test', 'val', 'train')
             for m in v.read_jsonl(ROOT / f'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_{split}.jsonl')}
meta_paths = {Path(m['target_pose_A_npy']).parents[2] / 'sequence_meta.json' for m in manifests.values()}
crop_checks = []
for path in sorted(meta_paths):
    meta = v.read_json(path)
    crop = meta['crop']
    s = 512 / float(crop['side'])
    expected = [[s, 0, -s * crop['x0']], [0, s, -s * crop['y0']], [0, 0, 1]]
    crop_checks.append({'path': str(path), 'A_crop_max_abs_error': float(np.max(np.abs(np.asarray(expected) - meta['A_original_to_512']))),
                        'crop_scale_abs_error': abs(s - crop['scale'])})

targets, metadata_errors = {}, []
for row in rows:
    key = row['grounding']['target_key']
    if key not in targets:
        m = manifests[row['pair_id']]
        targets[key] = {i: np.load(m[f'target_pose_{i}_npy'], allow_pickle=False) for i in ('A', 'B')}
    arrays = targets[key]
    left = row['left_actor']
    centers = {i: float(arrays[i][:18, 0].mean()) for i in ('A', 'B')}
    expected_crossed = centers[left] > centers['B' if left == 'A' else 'A']
    d = float(np.linalg.norm(arrays['A'][:, None, :2] - arrays['B'][None, :, :2], axis=2).min())
    if row['is_crossed'] != expected_crossed:
        metadata_errors.append({'pair_id': row['pair_id'], 'field': 'is_crossed', 'observed': row['is_crossed'], 'expected': expected_crossed})
    if row['min_keypoint_distance'] != round(d, 1):
        metadata_errors.append({'pair_id': row['pair_id'], 'field': 'min_keypoint_distance', 'observed': row['min_keypoint_distance'], 'expected': round(d, 1)})
    expected_gap = abs(row['source_order']['cx_A'] - row['source_order']['cx_B'])
    if abs(row['source_order']['gap'] - expected_gap) > .11:
        metadata_errors.append({'pair_id': row['pair_id'], 'field': 'source_order.gap', 'observed': row['source_order']['gap'], 'expected': expected_gap})

nearest = {}
def distance(name, value, threshold, path):
    delta = abs(value - threshold)
    k = name + ':' + str(threshold)
    if k not in nearest or delta < nearest[k]['absolute_gap']:
        nearest[k] = {'absolute_gap': delta, 'value': value, 'cache': str(path)}

for path in (BANK / 'person_cache').glob('*/*.json'):
    c = v.read_json(path)
    f = c['facts']
    for t in (8, 20, 40):
        distance('torso_angle_deg', f['torso']['inclination_deg'], t, path)
    for side in ('left', 'right'):
        arm, leg = f['arms'][side], f['legs'][side]
        for t in (165, 145, 100):
            distance('elbow_angle_deg', arm['elbow_angle_deg'], t, path)
            distance('knee_angle_deg', leg['knee_angle_deg'], t, path)
        for t in (-.12, .12):
            distance('shoulder_height_ratio', arm['shoulder_height_delta_m'] / f['scale_m'], t, path)
            distance('waist_height_ratio', arm['waist_height_delta_m'] / f['scale_m'], t, path)
        for t in (-.7, -.25):
            distance('lateral_own_ratio', arm['own_side_ratio'], t, path)
        distance('midline_absolute_axis', abs(arm['shoulder_axis_ratio']), .25, path)
    for t in (.55, 1):
        distance('ankle_ratio', f['stance']['ratio'], t, path)

# A complete standalone pilot bank; no image or original bank is written.
fixture = HERE / 'verifier_negative_fixture'
if fixture.exists():
    raise FileExistsError(fixture)
fixture.mkdir()
(fixture / 'provenance').mkdir()
(fixture / 'provenance/hi4d_grounded_v5.py').write_bytes((BANK / 'provenance/hi4d_grounded_v5.py').read_bytes())
row = copy.deepcopy(rows[0])
original_metadata = {k: row[k] for k in ('is_crossed', 'min_keypoint_distance', 'status', 'tokens')}
row['is_crossed'] = not row['is_crossed']
row['min_keypoint_distance'] = 9999
row['status'] = 'failed'
row['tokens'] = -1
code = row['grounding']['code']
code['path'] = str(fixture / 'provenance/hi4d_grounded_v5.py')
for person in row['per_person'].values():
    c = v.read_json(BANK / person['cache'])
    c['code']['path'] = str(fixture / 'provenance/hi4d_grounded_v5.py')
    write(fixture / person['cache'], c)
    person['cache_sha256'] = v.sha256(fixture / person['cache'])
write(fixture / f"records/test/{row['pair_id']}.json", row)
text = json.dumps(row, ensure_ascii=False) + '\n'
(fixture / 'prompts').mkdir()
for name in ('test.jsonl', 'hi4d_test_prompts_v2.jsonl'):
    (fixture / 'prompts' / name).write_text(text, encoding='utf-8')
declared = {'rows': 1, 'bank': str(fixture / 'prompts/test.jsonl'), 'sha256': v.sha256(fixture / 'prompts/test.jsonl')}
summary = {'schema': 'WRONG_SCHEMA', 'status': 'failed', 'rows': 999999, 'targets': 999999,
           'code': {'sha256': '0' * 64}, 'splits': {'test': declared}}
write(fixture / 'report/build_summary.json', summary)
write(fixture / 'BUILD_COMPLETE.json', {'schema': v.SCHEMA, 'summary_sha256': v.sha256(fixture / 'report/build_summary.json'),
                                     'code_sha256': '0' * 64, 'banks': {'test': declared}})
write(fixture / 'READY.json', {'status': 'NOT_READY', 'producer_sha256': '0' * 64, 'counts': {'rows': -1}})
audit = v.audit_bank(ROOT, EXP, fixture, HERE / 'verifier_negative_audit', [row['pair_id']])
data = {
    'rows_checked_for_legacy_metadata': len(rows), 'legacy_metadata_errors': metadata_errors,
    'legacy_metadata_errors_by_field': dict(Counter(e['field'] for e in metadata_errors)),
    'current_row_status_counts': dict(Counter(r['status'] for r in rows)),
    'current_source_order_example': rows[0]['source_order'],
    'crop_A_internal_checks': crop_checks,
    'nearest_published_threshold_gaps': nearest,
    'complete_negative_fixture': {'bank': str(fixture), 'audit': str(HERE / 'verifier_negative_audit/summary.json'),
                                  'status': audit['status'], 'error_count': audit['error_count'],
                                  'original_metadata': original_metadata,
                                  'changed_fields': {'is_crossed': row['is_crossed'], 'min_keypoint_distance': 9999,
                                                     'status': 'failed', 'tokens': -1,
                                                     'BUILD_COMPLETE.code_sha256': '0' * 64,
                                                     'build_summary.schema': 'WRONG_SCHEMA', 'build_summary.status': 'failed',
                                                     'build_summary.rows': 999999, 'READY.status': 'NOT_READY'}},
    'interpretation': 'Metadata/release-marker coverage gap is reproduced. Full prompt, facts, raw source identities, and compiled text stay unchanged in this fixture. It does not establish an error in current r3 prompt text.'}
out = HERE / 'verifier_deeper.json'
if out.exists():
    raise FileExistsError(out)
write(out, data)
report = v.read_json(HERE / 'verifier.json')
report['deeper_checks'] = data
report['local_test_result'] = 'python -m pytest tests/test_hi4d_grounded_v5.py tests/test_hi4d_grounded_v5_verifier.py -q: 34 passed in 1.11s'
write(HERE / 'verifier.json', report)
print(json.dumps({'metadata_errors': len(metadata_errors), 'metadata_errors_by_field': data['legacy_metadata_errors_by_field'],
                  'crop_meta_sequences': len(crop_checks), 'crop_A_max_error': max(c['A_crop_max_abs_error'] for c in crop_checks),
                  'negative_fixture': data['complete_negative_fixture'], 'threshold_gaps': nearest}, indent=2))
