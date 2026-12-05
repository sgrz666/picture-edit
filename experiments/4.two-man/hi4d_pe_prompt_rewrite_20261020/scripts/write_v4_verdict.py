#!/usr/bin/env python3
"""Single verdict for the v4 per-person bank.

Reads the bank, the ordering gate and the contamination scan, and writes one JSON that a
reader can trust without re-deriving anything. A missing input is MISSING, never "passed".
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPECTED = {'test': 600, 'val': 600, 'train': 5358}
FIELDS = ('torso', 'head', 'arm_higher', 'arm_lower', 'legs')


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def cross_stats(root):
    """Unique arm clauses that named a crossing, and how many the shoulder-axis check rejects."""
    import importlib.util
    script = Path(root).resolve().parent / 'scripts/pe_rewrite_hi4d_per_person_v4.py'
    if not script.is_file():
        return None
    spec = importlib.util.spec_from_file_location('hi4d_v4_verdict', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    total = unsupported = 0
    for path in (Path(root) / 'person_cache').glob('*/*.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        for field in (module.FIELD_HIGH, module.FIELD_LOW):
            if module.CROSS_WORD.search(str(record['clauses'].get(field, ''))):
                total += 1
                if not module.clear_arm_cross(record, field):
                    unsupported += 1
    return {'unique_cross_claims': total, 'unique_unsupported_cross_arms': unsupported,
            'unique_kept_cross_arms': total - unsupported}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp-dir', required=True)
    ap.add_argument('--gate', required=True)
    ap.add_argument('--contamination', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(args.exp_dir)

    bank_rows, per_split = [], {}
    missing_banks = []
    for split in ('test', 'val', 'train'):
        path = root / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl'
        if not path.is_file():
            missing_banks.append(str(path))
            per_split[split] = 0
            continue
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        per_split[split] = len(rows)
        bank_rows += rows

    schema_set = sorted({r.get('schema') for r in bank_rows})
    sha_bad = [r['pair_id'] for r in bank_rows
               if hashlib.sha256(r.get('compiled_prompt_inference', '').encode()).hexdigest()
               != r.get('compiled_prompt_inference_sha256')]
    provenance_missing = [r['pair_id'] for r in bank_rows
                          if not r.get('interaction') or not r.get('per_person')]
    fallback_rows = [r['pair_id'] for r in bank_rows
                     if any(r['per_person'][p]['fallback_fields'] for p in ('person_1', 'person_2'))]
    partial_rows = [r['pair_id'] for r in bank_rows
                    if any(r['per_person'][p].get('problems') for p in ('person_1', 'person_2'))]
    repaired_arms = sum(len(r['per_person'][p].get('clause_repairs') or [])
                        for r in bank_rows for p in ('person_1', 'person_2'))
    repaired_rows = [r['pair_id'] for r in bank_rows
                     if any(r['per_person'][p].get('clause_repairs') for p in ('person_1', 'person_2'))]
    contact_kinds = Counter(r.get('interaction', {}).get('contact_kind') for r in bank_rows)

    cache_dir = root / 'person_cache'
    cache_files = list(cache_dir.glob('*/*.json')) if cache_dir.is_dir() else []

    gate = load(args.gate)
    contamination = load(args.contamination)
    contamination = contamination.get('summary') if contamination else None
    cont_counts = (contamination or {}).get('counts') or {}

    checks = {
        'cross_claims': cross_stats(root),
        'bank_rows': len(bank_rows),
        'per_split': per_split,
        'per_split_matches_expected': per_split == EXPECTED,
        'schema_set': schema_set,
        'schema_ok': schema_set == ['hi4d_pei2i_q4_plan_a_v4'],
        'sha_mismatch': len(sha_bad),
        'provenance_missing': len(provenance_missing),
        'fallback_rows': len(fallback_rows),
        'template_identical_field_rows': len(fallback_rows),
        'partial_rows': len(partial_rows),
        'partial_rate_pct': round(100.0 * len(partial_rows) / len(bank_rows), 2) if bank_rows else None,
        'repaired_arm_clauses': repaired_arms,
        'rows_with_repaired_arm': len(repaired_rows),
        'note_reuse': 'row-level repair counts repeat a cached target across its source frames; '
                      'use cross_claims for unique arm clauses',
        'contact_kinds': dict(contact_kinds),
        'person_cache_files': len(cache_files),
        'gate_records_checked': (gate or {}).get('records_checked'),
        'gate_new_order_failures': (gate or {}).get('NEW_order_failures'),
        'gate_colour_contract_records': (gate or {}).get('colour_contract_records'),
        'gate_coverage_shortfall': (gate or {}).get('coverage_shortfall'),
        'gate_absent_banks': (gate or {}).get('absent_banks'),
        'contamination_pixel_numbers': cont_counts.get('pixel_number', 0),
        'contamination_colour_claims': cont_counts.get('colour_skeleton_claim', 0),
        'contamination_meta_assert': cont_counts.get('meta_geometry_assert', 0),
        'contamination_negation': cont_counts.get('negation_clause', 0),
        'contamination_exact_distance': cont_counts.get('exact_distance_phrase', 0),
        'contamination_crossed_sentence': cont_counts.get('crossed_layout_sentence', 0),
        'contamination_records': cont_counts.get('records_measured'),
        'contamination_coverage_shortfall': cont_counts.get('coverage_shortfall', 0),
    }

    failures = []
    if missing_banks:
        failures.append(f'missing bank files: {missing_banks}')
    if not checks['per_split_matches_expected']:
        failures.append(f'split counts {per_split} != {EXPECTED}')
    if not checks['schema_ok']:
        failures.append(f'schema set {schema_set}')
    if sha_bad:
        failures.append(f'{len(sha_bad)} prompt self-sha mismatches')
    if provenance_missing:
        failures.append(f'{len(provenance_missing)} rows lack interaction/per_person provenance')
    if len(cache_files) < 3000:
        failures.append(f'person cache incomplete: {len(cache_files)}/3000')
    if gate is None:
        failures.append('gate summary MISSING')
    else:
        for key in ('NEW_order_failures', 'colour_contract_records', 'coverage_shortfall'):
            if gate.get(key):
                failures.append(f'gate {key}={gate[key]}')
        if gate.get('records_checked') != len(bank_rows):
            failures.append(f"gate checked {gate.get('records_checked')} != bank rows {len(bank_rows)}")
    if contamination is None:
        failures.append('contamination summary MISSING')
    else:
        for key in ('pixel_number', 'colour_skeleton_claim', 'meta_geometry_assert',
                    'negation_clause', 'exact_distance_phrase', 'crossed_layout_sentence'):
            if cont_counts.get(key):
                failures.append(f'contamination {key}={cont_counts[key]}')
        if (cont_counts.get('records_measured') or 0) != len(bank_rows):
            failures.append('contamination did not cover every bank row')

    verdict = 'READY' if not failures else 'NOT READY'
    report = {'VERDICT': verdict, 'failures': failures, 'checks': checks,
              'inputs': {'exp_dir': str(root), 'gate': str(args.gate),
                         'contamination': str(args.contamination)}}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print('WROTE', out)
    return 0 if verdict == 'READY' else 1


if __name__ == '__main__':
    raise SystemExit(main())
