"""Read-only validator coverage probe; writes only its sibling verifier.json."""
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
BANK = EXP / 'v5_grounded_3d_20261030_r3'
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('v5_validator_probe', EXP / 'scripts/verify_hi4d_grounded_v5.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def mutate(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, str):
        return value + ' __NEGATIVE__'
    if isinstance(value, (int, float)):
        return value + 100
    if value is None:
        return '__NEGATIVE__'
    if isinstance(value, list) and not value:
        return ['__NEGATIVE__']
    return None


def leaves(value, path=()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, path + (key,))
    elif isinstance(value, list) and value:
        for i, child in enumerate(value):
            yield from leaves(child, path + (i,))
    else:
        yield path, value


def replace(value, path, replacement):
    node = value
    for part in path[:-1]:
        node = node[part]
    node[path[-1]] = replacement


rows = v.read_jsonl(BANK / 'prompts/test.jsonl')
manifests = v.read_jsonl(ROOT / 'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_test.jsonl')
by_id = {v.manifest_id('test', m): m for m in manifests}
row = rows[0]
m = by_id[row['pair_id']]
target = v.load_target_evidence(m, ROOT)
baseline = v.row_problems(row, m, 'test', target, BANK, EXP, ROOT)
orig_read = v.read_json
results = []
for path, value in leaves(row):
    candidate = copy.deepcopy(row)
    replace(candidate, path, mutate(value))
    # Model the bank and records carrying the same changed row. This isolates
    # semantic/schema checks from byte equality with its duplicate record.
    v.read_json = lambda path, current=candidate: current if '/records/' in str(path) else orig_read(path)
    try:
        errors = v.row_problems(candidate, m, 'test', target, BANK, EXP, ROOT)
        results.append({'field': '.'.join(map(str, path)), 'rejected': bool(errors), 'errors': errors[:4]})
    except Exception as exc:
        results.append({'field': '.'.join(map(str, path)), 'rejected': True,
                        'exception': type(exc).__name__ + ': ' + str(exc)})
v.read_json = orig_read

cache_rel = row['per_person']['person_1']['cache']
cache = v.read_json(BANK / cache_rel)
identity = row['per_person']['person_1']['identity']
cache_baseline = v.cache_problems(cache, m, identity, 'test', target, BANK / 'provenance/hi4d_grounded_v5.py')
cache_results = []
for path, value in leaves(cache):
    candidate = copy.deepcopy(cache)
    replace(candidate, path, mutate(value))
    try:
        errors = v.cache_problems(candidate, m, identity, 'test', target, BANK / 'provenance/hi4d_grounded_v5.py')
        cache_results.append({'field': '.'.join(map(str, path)), 'rejected': bool(errors), 'errors': errors[:4]})
    except Exception as exc:
        cache_results.append({'field': '.'.join(map(str, path)), 'rejected': True,
                              'exception': type(exc).__name__ + ': ' + str(exc)})

meta = v.read_json(target['sources']['sequence_meta'])
camera_path = target['sources']['official_camera_file']
with np.load(camera_path, allow_pickle=False) as raw_cam:
    cameras = {k: raw_cam[k] for k in raw_cam.files}
meta_changed = copy.deepcopy(meta)
a = np.asarray(meta_changed['A_original_to_512'], dtype=float)
a[0, 2] += 100
meta_changed['A_original_to_512'] = a.tolist()
meta_changed['K_512'] = (a @ np.asarray(meta['original_K'])).tolist()
world = target['joints']
camera = world @ np.asarray(meta_changed['R_world_to_camera']).T + np.asarray(meta_changed['t_world_to_camera'])
hom = camera @ np.asarray(meta_changed['K_512']).T
arrays = {i: np.column_stack((hom[k, :, :2] / hom[k, :, 2:], camera[k, :, 2], np.ones(24)))
          for k, i in enumerate(('A', 'B'))}

code_path = BANK / 'provenance/hi4d_grounded_v5.py'
report = {
    'schema': 'hi4d_v5_validator_recheck_v1',
    'producer_sha256': v.sha256(code_path),
    'validator_sha256': v.sha256(EXP / 'scripts/verify_hi4d_grounded_v5.py'),
    'baseline': {'pair_id': row['pair_id'], 'target_errors': target['errors'],
                 'row_errors': baseline, 'cache_errors': cache_baseline},
    'row_leaf_mutations': results,
    'row_leaf_mutations_counts': {'total': len(results), 'rejected': sum(x['rejected'] for x in results),
                                 'accepted': sum(not x['rejected'] for x in results)},
    'cache_leaf_mutations': cache_results,
    'cache_leaf_mutations_counts': {'total': len(cache_results), 'rejected': sum(x['rejected'] for x in cache_results),
                                   'accepted': sum(not x['rejected'] for x in cache_results)},
    'unrejected_row_fields': [x['field'] for x in results if not x['rejected']],
    'unrejected_cache_fields': [x['field'] for x in cache_results if not x['rejected']],
    'crop_consistency_probe': {'change': 'A_original_to_512 x translation +100 px; K_512 and npy recomputed consistently in memory',
                               'camera_errors': v.camera_problems(meta_changed, cameras, m['camera_id']),
                               'projection_errors': v.projection_problems(world, meta_changed, arrays)},
    'sample_manifest': m, 'sample_sequence_meta': meta,
    'sample_row_keys': list(row), 'sample_cache_keys': list(cache),
}
out = HERE / 'verifier.json'
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({k: report[k] for k in ('baseline', 'row_leaf_mutations_counts', 'cache_leaf_mutations_counts',
                                       'unrejected_row_fields', 'unrejected_cache_fields', 'crop_consistency_probe',
                                       'sample_row_keys', 'sample_cache_keys', 'sample_sequence_meta')}, ensure_ascii=False, indent=2))
