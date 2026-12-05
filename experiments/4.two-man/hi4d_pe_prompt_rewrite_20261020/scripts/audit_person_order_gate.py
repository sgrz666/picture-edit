#!/usr/bin/env python3
"""Population gate: does every Hi4D dual pair's text agree with the skeleton fed as <image3>?

Run after any bank rebuild. It re-measures the source-left person from the pair masks instead
of trusting the bank's `left_actor`, then scores each record twice:

  NEW order -- <image3> carries the source-left person (what the assembler now does)
  OLD order -- <image3> carries tracked identity A (what it did before the fix)

Exits non-zero while any NEW-order record fails, so it can be wired in front of training.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path('/home/shangguanrz/project/pic-edit')
sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_full.native_v5.person_order import (  # noqa: E402
    PersonOrderError, advisories, measure_source_order, prompt_side_claim,
    resolve_slot_identities, slot_contract_problems, verify_condition)

EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp-dir', default=str(EXP))
    ap.add_argument('--out', default='report/person_order_gate_20261028')
    # A bank can be green and still be almost empty. The number of records the gate actually read
    # is therefore part of the pass condition, not a footnote: without it "0 failures" over one
    # finished split looks identical to "0 failures" over the whole dataset.
    ap.add_argument('--expect-records', type=int, default=6600,
                    help='minimum rows the banks must contain for a green result to mean anything')
    args = ap.parse_args()

    index = {}
    for split in ('test', 'val', 'train'):
        for line in (PAIRS_ROOT / f'pairs_1500_{split}.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            index[(split, row['pair'], row['action'], row['camera_id'],
                   row['source_frame_id'], row['target_frame_id'])] = row

    new_problems = Counter()
    old_problems = Counter()
    advisory_kinds = Counter()
    claims = Counter()
    rows = []
    unresolved = []
    checked = 0
    colour_records = 0
    target_unverifiable = 0
    crossed_unverifiable = 0
    per_split = Counter()
    absent_banks = []
    for split in ('test', 'val', 'train'):
        path = Path(args.exp_dir) / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl'
        if not path.exists():
            absent_banks.append(str(path))
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            per_split[split] += 1
            rec = json.loads(line)
            key = (split, rec['pair'], rec['action'], rec['camera_id'],
                   rec['source_frame_id'], rec['target_frame_id'])
            row = index.get(key)
            if row is None:
                unresolved.append((rec['pair_id'], 'manifest_row_missing'))
                continue
            try:
                ids = resolve_slot_identities(rec, row['source_person_mask_A'],
                                              row['source_person_mask_B'])
            except PersonOrderError as error:
                unresolved.append((rec['pair_id'], str(error)))
                continue
            # Advisory, not blocking: whether the TARGET frame's own silhouettes can confirm which
            # side each person ends up on. The prompt's side sentence is injected by the rewrite
            # instruction, so its agreement with the source order is close to a tautology -- what is
            # worth counting is the rows where the independent target evidence cannot speak at all
            # (the two people overlap), because there the claim rests on keypoints alone.
            target_order = measure_source_order(row['target_person_mask_A'],
                                                row['target_person_mask_B'])
            if not target_order['resolvable']:
                target_unverifiable += 1
                if rec.get('is_crossed'):
                    crossed_unverifiable += 1
            text = rec['compiled_prompt_inference']
            old = {'slot0_identity': 'A', 'slot1_identity': 'B', 'evidence': ids['evidence']}
            problems_new = verify_condition(text, ids)
            problems_old = verify_condition(text, old)
            # A colour word attached to <image3>/<image4> describes something that is not in the
            # image the generator is handed, so it blocks a bank just like a wrong order does --
            # but it is counted separately so the NEW/OLD comparison stays about ordering alone.
            colour = slot_contract_problems(text)
            colour_records += bool(colour)
            notes = advisories(text, ids)
            for note in notes:
                advisory_kinds[note[:56]] += 1
            claims[prompt_side_claim(text)] += 1
            for p in problems_new:
                new_problems[p.split(':')[0][:60]] += 1
            for p in problems_old:
                old_problems[p.split(':')[0][:60]] += 1
            rows.append({'pair_id': rec['pair_id'], 'split': split,
                         'slot0_identity': ids['slot0_identity'],
                         'claim': prompt_side_claim(text),
                         'problems_new': problems_new, 'problems_old': problems_old,
                         'colour_problems': colour,
                         'advisories': notes})
            checked += 1

    summary = {
        'records_checked': checked,
        'bank_rows_by_split': dict(per_split),
        'bank_rows_total': sum(per_split.values()),
        'expected_records': args.expect_records,
        'absent_banks': absent_banks,
        'coverage_shortfall': max(0, args.expect_records - sum(per_split.values())),
        'unresolvable_or_missing': len(unresolved),
        'side_claims': dict(claims),
        'NEW_order_failures': sum(1 for r in rows if r['problems_new']),
        'OLD_order_failures': sum(1 for r in rows if r['problems_old']),
        'colour_contract_records': colour_records,
        'target_side_unverifiable': target_unverifiable,
        'claimed_crossed_side_unverifiable': crossed_unverifiable,
        'NEW_failure_kinds': dict(new_problems),
        'OLD_failure_kinds': dict(old_problems),
        'advisories': dict(advisory_kinds),
        'unresolvable_examples': unresolved[:10],
    }
    out_dir = Path(args.exp_dir) / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'gate_items.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    (out_dir / 'gate_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('WROTE', out_dir)
    incomplete = summary['coverage_shortfall'] or absent_banks
    if incomplete:
        print('GATE NOT MEANINGFUL: bank coverage', sum(per_split.values()), 'of',
              args.expect_records, '| absent banks:', absent_banks,
              '| a split that was never written cannot be certified by its absence')
    return 1 if (summary['NEW_order_failures'] or colour_records or incomplete) else 0


if __name__ == '__main__':
    raise SystemExit(main())
