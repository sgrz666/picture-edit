"""Full r4 pilot artifact regression for previously accepted metadata tampering."""
import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
BANK = EXP / 'v5_grounded_3d_20261030_r4'
HERE = Path(__file__).resolve().parent
BASE = HERE / 'verifier_negative_r4'
spec = importlib.util.spec_from_file_location('independent_negative_r4', EXP / 'scripts/verify_hi4d_grounded_v5.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


if BASE.exists():
    raise FileExistsError(BASE)
BASE.mkdir()
results = {}
for name in ('good', 'bad'):
    dest = BASE / name
    dest.mkdir()
    code_path = dest / 'provenance/hi4d_grounded_v5.py'
    code_path.parent.mkdir()
    code_path.write_bytes((BANK / 'provenance/hi4d_grounded_v5.py').read_bytes())
    row = copy.deepcopy(v.read_jsonl(BANK / 'prompts/test.jsonl')[0])
    row['grounding']['code']['path'] = str(code_path)
    for person in row['per_person'].values():
        cache = v.read_json(BANK / person['cache'])
        cache['code']['path'] = str(code_path)
        write(dest / person['cache'], cache)
        person['cache_sha256'] = v.sha256(dest / person['cache'])
    if name == 'bad':
        row.update(is_crossed=not row['is_crossed'], min_keypoint_distance=9999, status='failed', tokens=-1)
    write(dest / f"records/test/{row['pair_id']}.json", row)
    (dest / 'prompts').mkdir()
    text = json.dumps(row, ensure_ascii=False) + '\n'
    for filename in ('test.jsonl', 'hi4d_test_prompts_v2.jsonl'):
        (dest / 'prompts' / filename).write_text(text)
    summary = v.read_json(BANK / 'report/build_summary.json')
    summary.update(output=str(dest), rows=1, targets=1, person_cache=2,
                   source_left_counts={row['left_actor']: 1},
                   projected_layout_counts={row['projected_layout']['band']: 1},
                   near_rows=int(bool(row['interaction']['near_hits'])))
    summary['code']['path'] = str(code_path)
    summary['splits'] = {'test': {'rows': 1, 'bank': str(dest / 'prompts/test.jsonl'),
                                  'sha256': v.sha256(dest / 'prompts/test.jsonl')}}
    if name == 'bad':
        summary.update(schema='WRONG_SCHEMA', status='failed', rows=999999)
    write(dest / 'report/build_summary.json', summary)
    marker = {'schema': v.SCHEMA, 'summary_sha256': v.sha256(dest / 'report/build_summary.json'),
              'code_sha256': v.sha256(code_path), 'banks': summary['splits']}
    if name == 'bad':
        marker['code_sha256'] = '0' * 64
        audit_stub = {'schema': 'hi4d_grounded_v5_independent_audit_v1', 'status': 'PASS', 'bank': str(dest),
                      'counts': {'rows': 1, 'rows_checked': 1, 'targets': 1, 'persons': 2, 'split_rows': {'test': 1}},
                      'producer': {'sha256': v.sha256(code_path)}, 'validator': {'sha256': v.sha256(EXP / 'scripts/verify_hi4d_grounded_v5.py')},
                      'error_count': 0, 'bank_sha256': {'test': v.sha256(dest / 'prompts/test.jsonl')}}
        write(BASE / 'report/bad_stub/summary.json', audit_stub)
        write(dest / 'READY.json', {'schema': 'hi4d_grounded_prompt_release_v1', 'release': dest.name,
                                    'prompt_schema': v.SCHEMA, 'status': 'NOT_READY',
                                    'counts': {'rows': 1, 'targets': 1, 'person_cache': 2, 'test': 1},
                                    'producer_sha256': v.sha256(code_path),
                                    'independent_audit': '../report/bad_stub/summary.json',
                                    'independent_audit_rows': 1, 'independent_audit_errors': 0})
    write(dest / 'BUILD_COMPLETE.json', marker)
    audit = v.audit_bank(ROOT, EXP, dest, BASE / (name + '_audit'), [row['pair_id']])
    results[name] = {'status': audit['status'], 'error_count': audit['error_count'], 'errors_by_unit': audit['errors_by_unit'],
                     'error_examples': audit['error_examples']}
report = {'status': 'PASS' if results['good']['status'] == 'PASS' and results['bad']['status'] == 'FAIL' else 'FAIL',
          'cases': results, 'telemetry_note': 'tokens=-1 is deliberately not an authoritative geometry/release assertion; it is listed as historical telemetry.'}
write(HERE / 'verifier_negative_r4.json', report)
print(json.dumps(report, indent=2))
