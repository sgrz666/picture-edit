"""Attach final r4 remediation evidence to this review's verifier.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
report = read(HERE / 'verifier.json')
full = read(HERE / 'independent_r4_full_v2/summary.json')
negative = read(HERE / 'verifier_negative_r4.json')
head = read(HERE / 'verifier_head15.json')
report['remediation'] = {
    'status': 'PASS' if full['status'] == negative['status'] == head['status'] == 'PASS' else 'FAIL',
    'bank': full['bank'], 'producer_sha256': full['producer']['sha256'],
    'validator_sha256': full['validator']['sha256'],
    'independent_r4_full_report': str(HERE / 'independent_r4_full_v2/summary.json'),
    'counts': full['counts'], 'full_error_count': full['error_count'],
    'above_head_true': full['grammar_variant_counts']['arm.above_head:True'],
    'historical_head15': {'cases': head['cases'], 'errors': head['errors'],
                          'above_head_remaining': sum(r['above_head_observed'] for r in head['records'])},
    'metadata_negative_artifacts': negative['cases'],
    'unit_tests': {'command': 'python -m pytest tests/test_hi4d_grounded_v5.py tests/test_hi4d_grounded_v5_verifier.py -q',
                   'result': '50 passed in 1.42s', 'first_new_regressions_red': '8 failed, 24 passed',
                   'additional_ready_stale_hash_regression_red': '1 failed, 31 deselected'},
    'resolved_coverage': ['Raw head vertices and canonical head segmentation determine crown, never SMPL joint 15.',
                          'Unrounded raw crown and wrist coordinates determine the above-head threshold.',
                          'Declared crop and resize reconstruct A, K and actual official RGB/canonical-mask 512 canvases.',
                          'Legacy crossing, projected minimum distance, source gap, complete status and pair ID are recomputed.',
                          'Build summary and BUILD_COMPLETE metadata/code/counts/source references are checked.',
                          'Existing READY must reference a matching PASS audit with current producer/validator/prompt-bank hashes.'],
    'non_authoritative_legacy_telemetry': full['non_authoritative_legacy_telemetry'],
    'scope': 'The original review findings above are historical r3 evidence; this remediation section describes final r4 validation.'}
(HERE / 'verifier.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps(report['remediation'], indent=2, ensure_ascii=False))
