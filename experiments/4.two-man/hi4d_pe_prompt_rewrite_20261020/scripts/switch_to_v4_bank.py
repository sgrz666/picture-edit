#!/usr/bin/env python3
"""Point the fixed-pair preparation at the v4 per-person bank, only when it is green.

The v4 bank changes the provenance of the prompts (schema `..._v4`, one description per person),
so the pin and the bank path in `scripts/data/prepare_qwen21_fixedpair_v5.py` must move together.
This script verifies the bank and the gate first, then patches those two anchors; a dry run is
the default.

It deliberately does NOT run `prepare_qwen21_fixedpair_v5.lock()`: that writes
`data/selection.json` into the hardcoded live pilot root. Build a new dated pilot root instead
(the same pattern as build_v3_pilot.py), after this patch.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
BANK = EXP / 'v4_per_person/prompts/hi4d_train_prompts_v2.jsonl'
GATE = EXP / 'v4_per_person/report/gate_v4/gate_summary.json'
PAIRS = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_train.jsonl'
SCHEMA = 'hi4d_pei2i_q4_plan_a_v4'
PREPARE = ROOT / 'scripts/data/prepare_qwen21_fixedpair_v5.py'
PILOT_IDS = ('train_pair12_highfive12_cam4_000011_000082',
             'train_pair12_highfive12_cam4_000011_000112')
EXPECTED_BANK_ROWS = 5358  # train split only; this is the file prepare reads
EXPECTED_TOTAL_ROWS = 6558

sys.path.insert(0, str(ROOT))
from src.pose_control.qwen21_full.native_v5.person_order import (  # noqa: E402
    resolve_slot_identities, verify_condition)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--confirm-switch', action='store_true')
    ap.add_argument('--bank', default=str(BANK))
    args = ap.parse_args()

    bank = Path(args.bank)
    problems = []
    if not bank.is_file():
        print(f'FAIL bank not found: {bank}')
        return 2
    rows = [json.loads(line) for line in bank.read_text(encoding='utf-8').splitlines() if line.strip()]
    by_id = {r['pair_id']: r for r in rows}
    schemas = sorted({r.get('schema') for r in rows})
    print(f'bank rows: {len(rows)}  schemas: {schemas}')

    if len(rows) != EXPECTED_BANK_ROWS:
        problems.append(f'row count {len(rows)} != {EXPECTED_BANK_ROWS}')
    if schemas != [SCHEMA]:
        problems.append(f'schema set {schemas} != [{SCHEMA}]')
    fallback_rows = [r['pair_id'] for r in rows
                     if any(r['per_person'][p]['fallback_fields'] for p in ('person_1', 'person_2'))]
    missing_provenance = [r['pair_id'] for r in rows
                          if not r.get('interaction') or not r.get('per_person')]
    bad_sha = []
    for r in rows:
        text = r['compiled_prompt_inference']
        if hashlib.sha256(text.encode()).hexdigest() != r.get('compiled_prompt_inference_sha256'):
            bad_sha.append(r['pair_id'])
    print(f'fallback rows: {len(fallback_rows)}  missing provenance: {len(missing_provenance)}  '
          f'bad prompt sha: {len(bad_sha)}')
    if missing_provenance:
        problems.append(f'{len(missing_provenance)} rows lack interaction/per_person')
    if bad_sha:
        problems.append(f'{len(bad_sha)} rows have a prompt sha that disagrees with its text')

    manifest = {}
    for line in PAIRS.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            manifest[(r['pair'], r['action'], r['camera_id'],
                      r['source_frame_id'], r['target_frame_id'])] = r
    for pid in PILOT_IDS:
        rec = by_id.get(pid)
        if rec is None:
            problems.append(f'{pid}: missing from the v4 bank')
            continue
        key = (rec['pair'], rec['action'], rec['camera_id'],
               rec['source_frame_id'], rec['target_frame_id'])
        row = manifest.get(key)
        if row is None:
            problems.append(f'{pid}: no manifest row to re-measure order')
            continue
        try:
            ids = resolve_slot_identities(rec, row['source_person_mask_A'],
                                          row['source_person_mask_B'])
        except Exception as error:
            problems.append(f'{pid}: {error}')
            continue
        for issue in verify_condition(rec['compiled_prompt_inference'], ids):
            problems.append(f'{pid}: {issue}')
        print(f"{pid}: left_actor={rec['left_actor']} slot0={ids['slot0_identity']} "
              f"words={len(rec['compiled_prompt_inference'].split())}")

    gate_ok = False
    if not GATE.is_file():
        problems.append(f'gate summary missing: {GATE}')
    else:
        summary = json.loads(GATE.read_text(encoding='utf-8'))
        ungreen = {k: summary.get(k) for k in
                   ('NEW_order_failures', 'colour_contract_records', 'coverage_shortfall')
                   if summary.get(k)}
        print(f"gate: checked={summary.get('records_checked')} "
              f"NEW={summary.get('NEW_order_failures')} "
              f"colour={summary.get('colour_contract_records')} "
              f"shortfall={summary.get('coverage_shortfall')}")
        if summary.get('records_checked') != EXPECTED_TOTAL_ROWS or ungreen:
            problems.append(f'gate is not green: {ungreen or "records_checked mismatch"}')
        else:
            gate_ok = True

    if problems:
        print('\nNOT READY:')
        for problem in problems:
            print('  -', problem)
        return 1
    print('\nready: v4 bank, both pilot pairs and the gate are consistent')

    text = PREPARE.read_text(encoding='utf-8')
    new_bank = 'hi4d_pe_prompt_rewrite_20261020/v4_per_person/prompts/hi4d_train_prompts_v2.jsonl'
    if f"'{SCHEMA}','dual_4ref')" in text and new_bank in text:
        print('already pointed at the v4 bank; nothing to patch')
        return 0
    schema_pattern = re.compile(r"'hi4d_pei2i_q4_plan_a_v[234]','dual_4ref'\)")
    bank_pattern = re.compile(
        r"hi4d_pe_prompt_rewrite_20261020/(?:v3_plan_a/)?prompts/hi4d_train_prompts_v2\.jsonl")
    if len(schema_pattern.findall(text)) != 1 or len(bank_pattern.findall(text)) != 1:
        print('REFUSING TO WRITE: patch anchors not found exactly once')
        return 1
    new_text = schema_pattern.sub(f"'{SCHEMA}','dual_4ref')", text)
    new_text = bank_pattern.sub(new_bank, new_text)
    if not args.apply or not args.confirm_switch:
        print('dry run: would patch', PREPARE)
        print('  bank   :', new_bank)
        print('  schema :', SCHEMA)
        print('  then   : build a NEW dated pilot root; do not run lock() in the live root')
        return 0
    PREPARE.write_text(new_text, encoding='utf-8')
    print('patched', PREPARE)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
