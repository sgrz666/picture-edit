#!/usr/bin/env python3
"""Prepare the v3 bank for consumption, without touching the finished v2 pilot artifacts.

Run this only after `run_v3_plan_a.sh` prints `v3 run finished` and the gate exits 0.

Why a new directory instead of editing the pilot in place: the completed 300-update pilot at
`/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-fixedpair-v5_20261025_v1/`
locks its own `data/selection.json` (bank path + prompt SHA + schema). Rewriting that file
would silently change the provenance of a run that already produced checkpoints, so the
v3 selection is written as a sibling experiment directory instead.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_full.native_v5.person_order import (  # noqa: E402
    resolve_slot_identities, verify_condition)

BANK = EXP / 'v3_plan_a/prompts/hi4d_train_prompts_v2.jsonl'
PAIRS = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests/pairs_1500_train.jsonl'
SCHEMA = 'hi4d_pei2i_q4_plan_a_v3'
# the two pairs the fixed-pair pilot uses: one train, one observation
PILOT_IDS = ('train_pair12_highfive12_cam4_000011_000082',
             'train_pair12_highfive12_cam4_000011_000112')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true',
                    help='rewrite the schema pin in prepare_qwen21_fixedpair_v5.py; '
                         'default is a dry run that only verifies')
    ap.add_argument('--confirm-switch', action='store_true',
                    help='required with --apply: the shared training entry is only repointed '
                         'once the v3 bank exists and the gate is green')
    ap.add_argument('--bank', default=None, help='bank jsonl to check (default: the v3 train bank)')
    ap.add_argument('--schema', default=None, help='expected schema')
    args = ap.parse_args()

    bank = Path(args.bank) if args.bank else BANK
    want_schema = args.schema or SCHEMA

    if not bank.is_file():
        print(f'FAIL bank not found: {bank}')
        return 2
    rows = {}
    for line in PAIRS.read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r['pair'], r['action'], r['camera_id'],
                  r['source_frame_id'], r['target_frame_id'])] = r

    found = {}
    problems = []
    for line in bank.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        found[rec['pair_id']] = rec
    print(f'bank records: {len(found)}  schema set: {sorted({r["schema"] for r in found.values()})}')

    ambiguous = [p for p, r in found.items() if r.get('side_ambiguous')]
    print(f'side_ambiguous records: {len(ambiguous)}')

    for pid in PILOT_IDS:
        rec = found.get(pid)
        if rec is None:
            problems.append(f'{pid}: missing from the v3 bank')
            continue
        if rec['schema'] != want_schema:
            problems.append(f"{pid}: schema {rec['schema']} != {want_schema}")
        text = rec['compiled_prompt_inference']
        if hashlib.sha256(text.encode()).hexdigest() != rec['compiled_prompt_inference_sha256']:
            problems.append(f'{pid}: prompt SHA differs from its own field')
        key = (rec['pair'], rec['action'], rec['camera_id'],
               rec['source_frame_id'], rec['target_frame_id'])
        row = rows.get(key)
        if row is None:
            problems.append(f'{pid}: no manifest row to re-measure the order')
            continue
        try:
            ids = resolve_slot_identities(rec, row['source_person_mask_A'],
                                          row['source_person_mask_B'])
        except Exception as error:
            problems.append(f'{pid}: {error}')
            continue
        for problem in verify_condition(text, ids):
            problems.append(f'{pid}: {problem}')
        print(f"{pid}: left_actor={rec['left_actor']} slot0={ids['slot0_identity']} "
              f"words={len(text.split())}")

    if problems:
        print('\nNOT READY:')
        for p in problems:
            print('  -', p)
        return 1
    print('\nready: both pilot pairs carry a consistent v3 record')

    pin = ROOT / 'scripts/data/prepare_qwen21_fixedpair_v5.py'
    text = pin.read_text(encoding='utf-8')
    old = "'hi4d_pei2i_q4_plan_a_v2','dual_4ref')"
    new = "'hi4d_pei2i_q4_plan_a_v3','dual_4ref')"
    bank_old = "hi4d_pe_prompt_rewrite_20261020/prompts/hi4d_train_prompts_v2.jsonl"
    bank_new = "hi4d_pe_prompt_rewrite_20261020/v3_plan_a/prompts/hi4d_train_prompts_v2.jsonl"
    if old not in text or bank_old not in text:
        print('PATCH ANCHORS NOT FOUND - refusing to write')
        return 1
    if not args.apply:
        print('dry run: would point the Hi4D case at')
        print('  bank   :', bank_new)
        print('  schema :', want_schema)
        # Corrected 2026-10-28: `lock()` does NOT write a new pilot directory -- it writes
        # data/selection.json into HROOT, which is the live pilot dir, so running it after this
        # patch would overwrite the finished pilot's selection. The sanctioned build is
        # build_v3_pilot.py, which creates a new dated root, links the read-only inputs and points
        # both scripts at it.
        print('  then    : python3 experiments/"4.two-man"/hi4d_pe_prompt_rewrite_20261020/'
              'scripts/build_v3_pilot.py --apply --confirm-pilot-build')
        print('  NOT     : prepare_qwen21_fixedpair_v5.py lock  (rewrites the live pilot '
              'selection.json in place)')
        return 0
    if not args.confirm_switch:
        print('REFUSING TO WRITE: --apply needs --confirm-switch, so the shared training '
              'entry cannot be repointed by a stray flag')
        return 1
    gate = EXP / 'v3_plan_a/report/gate_v3_purged/gate_summary.json'
    if not gate.is_file():
        print(f'REFUSING TO WRITE: the post-purge gate report does not exist yet ({gate}); '
              'wait for finish_v3.sh to record GATE_EXIT=0')
        return 1
    summary = json.loads(gate.read_text(encoding='utf-8'))
    ungreen = {key: summary.get(key) for key in
               ('NEW_order_failures', 'colour_contract_records', 'coverage_shortfall')
               if summary.get(key)}
    if ungreen:
        print(f'REFUSING TO WRITE: gate is not green, {ungreen}')
        return 1
    print(f'gate is green: {summary["records_checked"]} records, no order or colour failures')
    target = EXP / 'v3_plan_a/prompts/hi4d_train_prompts_v2.jsonl'
    if not target.is_file():
        print(f'REFUSING TO WRITE: the v3 bank does not exist yet ({target})')
        return 1
    pin.write_text(text.replace(old, new).replace(bank_old, bank_new), encoding='utf-8')
    print('patched prepare_qwen21_fixedpair_v5.py (bank path + schema pin)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
