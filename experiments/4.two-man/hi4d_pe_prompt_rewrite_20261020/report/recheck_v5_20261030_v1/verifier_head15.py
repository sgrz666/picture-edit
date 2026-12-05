"""Independently revisit fifteen historical head-height disagreements in r4."""
import importlib.util
import json
from pathlib import Path

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
BANK = EXP / 'v5_grounded_3d_20261030_r4'
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('independent_head15', EXP / 'scripts/verify_hi4d_grounded_v5.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
historical = v.read_json(HERE / 'semantics.json')['above_head_cases'][:15]
manifests = {v.manifest_id(split, m): m for split in ('test', 'val', 'train')
             for m in v.read_jsonl(ROOT / f'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_{split}.jsonl')}
records = []
for case in historical:
    pair_id = case['references'][0]['pair_id']
    split = pair_id.split('_')[0]
    manifest = manifests[pair_id]
    target = v.load_target_evidence(manifest, ROOT)
    actor, identity, side = case['official_actor_index'], case['identity'], case['side']
    cache = v.read_json(BANK / case['cache'])
    row = v.read_json(BANK / f'records/{split}/{pair_id}.json')
    reference = target['head_references'][identity]
    facts = v.expected_facts(target['joints'][actor], reference)
    errors = list(target['errors'])
    errors.extend(v.cache_problems(cache, manifest, identity, split, target, BANK / 'provenance/hi4d_grounded_v5.py'))
    errors.extend(v.row_problems(row, manifest, split, target, BANK, EXP, ROOT))
    records.append({'pair_id': pair_id, 'target_key': case['target_key'], 'identity': identity, 'side': side,
                    'raw_crown_y_m': reference['reference_y_m'],
                    'raw_wrist_y_m': float(target['joints'][actor, 20 if side == 'left' else 21, 1]),
                    'above_head_expected': facts['arms'][side]['above_head'],
                    'above_head_observed': cache['facts']['arms'][side]['above_head'],
                    'r4_clause': cache['clauses'][side + '_arm'], 'errors': errors})
report = {'schema': 'hi4d_r4_independent_head15_v1', 'cases': len(records),
          'status': 'PASS' if not any(r['errors'] for r in records) else 'FAIL',
          'errors': sum(len(r['errors']) for r in records), 'records': records}
out = HERE / 'verifier_head15.json'
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'status': report['status'], 'cases': len(records), 'errors': report['errors'],
                  'above_head_remaining': sum(r['above_head_observed'] for r in records)}, indent=2))
