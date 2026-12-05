#!/usr/bin/env python3
"""Collapse the automated tail into one machine-readable verdict file.

Reads the post-purge gate summary, the post-purge contamination summary and the exit codes recorded
in `logs/finisher.log`, and writes `report/FINAL_<date>.json`. The verdict is deliberately derived
from the recorded numbers -- a missing report is reported as MISSING, never as success -- so a future
session can tell "green" from "nothing ran" without re-deriving anything by hand.
"""
import json
import sys
from pathlib import Path

GATE_KEYS = ('records_checked', 'bank_rows_by_split', 'bank_rows_total', 'coverage_shortfall',
             'absent_banks', 'NEW_order_failures', 'OLD_order_failures',
             'colour_contract_records', 'side_claims', 'unresolvable_or_missing',
             'target_side_unverifiable', 'claimed_crossed_side_unverifiable')


def last_int(text: str, key: str):
    parts = text.split(key + '=')
    if len(parts) < 2:
        return None
    tail = parts[-1].strip()
    token = tail.split()[0] if tail else ''
    return int(token) if token.lstrip('-').isdigit() else None


def main() -> int:
    v3 = Path(sys.argv[1])
    out = v3 / 'report/FINAL_20261028.json'
    summary = {}

    gate_path = v3 / 'report/gate_v3_purged/gate_summary.json'
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding='utf-8'))
        summary['gate'] = {k: gate.get(k) for k in GATE_KEYS}
    else:
        summary['gate'] = 'MISSING: gate_v3_purged never produced a summary'

    contam_path = v3 / 'report/contamination_v3_purged/contamination_summary.json'
    if contam_path.exists():
        s = json.loads(contam_path.read_text(encoding='utf-8'))['summary']
        summary['contamination'] = {
            'n': s['n'], 'expected_records': s['expected_records'],
            'absent_bank_files': s.get('absent_bank_files'), 'rates': s['rates'],
            'counts': {k: v for k, v in s['counts'].items()
                       if k.startswith(('records_measured', 'rows_', 'coverage',
                                        'pixel', 'colour', 'negation_and'))}}
    else:
        summary['contamination'] = 'MISSING'

    log_path = v3 / 'logs/finisher.log'
    logs = log_path.read_text(encoding='utf-8', errors='replace') if log_path.exists() else ''
    summary['exits'] = {'purge': last_int(logs, 'PURGE_EXIT'), 'gate': last_int(logs, 'GATE_EXIT'),
                        'contamination': last_int(logs, 'CONTAM_EXIT'),
                        'pilot_prerequisites': last_int(logs, 'PILOT_READY_EXIT')}

    gate = summary['gate'] if isinstance(summary['gate'], dict) else {}
    green = (summary['exits'].get('purge') == 0 and summary['exits'].get('gate') == 0
             and gate.get('NEW_order_failures') == 0
             and gate.get('colour_contract_records') == 0
             and gate.get('coverage_shortfall') == 0
             and not gate.get('absent_banks') and bool(gate))
    summary['VERDICT'] = ('BANK READY: purge + gate green over the full bank; the next step needs '
                          'user approval -- build_v3_pilot.py --apply --confirm-pilot-build'
                          if green else
                          'BANK NOT READY: read the gate/contamination blocks in this file')

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'verdict': summary['VERDICT'], 'exits': summary['exits'],
                      'gate_present': bool(gate), 'written': str(out)}, indent=1))
    return 0 if green else 1


if __name__ == '__main__':
    raise SystemExit(main())
