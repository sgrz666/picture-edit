#!/usr/bin/env python3
"""Scan the remediated bank for numeric / negation contamination injected into the prompt.

The v2 rewrite hands the model measured geometry facts (minimum keypoint distance, crossed
layout). If those numbers or their negations leak into the generator prompt verbatim, the
text stops being a usable editing instruction: a diffusion model cannot act on "3.3 pixels",
and a hard "no physical contact" clause can contradict the very skeleton it is pointing at.

Reports prevalence, and cross-checks every injected separation claim against the measured
minimum keypoint distance at three thresholds so the threshold semantics are visible.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

EXP = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020')

# A human pass caught hyphenated forms ("7.8-pixel proximity"), which the first version of
# this pattern missed, so the earlier 37.6% was an undercount.
PIXEL_NUMBER = re.compile(r'\b\d+(?:\.\d+)?\s*-?\s*(?:pixels?|px)\b', re.I)
EXACT_DISTANCE = re.compile(r'distance of \d+(?:\.\d+)?\s*(?:pixels|px)', re.I)
NEGATION = re.compile(r'\bno physical contact\b|\bno hug\b|\bno touch(?:ing)?\b|\bno hold\b'
                      r'|\bremain separated\b|\bwithout any contact\b|\bnot touching\b', re.I)
META_ASSERT = re.compile(r'matching the skeleton geometry exactly|exactly as the target skeletons'
                         r' show|exactly the skeleton geometry|as the skeletons show', re.I)
COLOUR_SKELETON = re.compile(
    r'\b(?:red|blue|green|yellow|orange|cyan|magenta|pink)\b[^.]{0,25}\bskeleton'
    r'|\bskeleton[^.]{0,25}\b(?:red|blue|green|yellow|orange|cyan|magenta|pink)\b', re.I)
CROSS_SENT = re.compile(r'crossed over|has moved to the (?:left|right) side|originally on the', re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp-dir', default=str(EXP))
    ap.add_argument('--out', default='contamination_20261028')
    ap.add_argument('--expect-records', type=int, default=6600,
                    help='rows the bank must contain for these rates to describe the whole dataset')
    args = ap.parse_args()

    root = Path(args.exp_dir)
    items = []
    per_split = {}
    absent = []
    for split in ('test', 'val', 'train'):
        f = root / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl'
        if not f.exists():
            # Report a missing split instead of dying on it: the scan is part of the audit trail,
            # and a crash gives the reader no number to interpret.
            absent.append(str(f))
            per_split[split] = 0
            continue
        rows_here = [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]
        per_split[split] = len(rows_here)
        items += rows_here
    shortfall = max(0, args.expect_records - len(items))

    table = Counter()
    examples = defaultdict(list)
    threshold_matrix = Counter()
    rows = []
    for it in items:
        text = it.get('compiled_prompt_inference', '')
        dist = it.get('min_keypoint_distance')
        flags = {
            'pixel_number': bool(PIXEL_NUMBER.search(text)),
            'exact_distance_phrase': bool(EXACT_DISTANCE.search(text)),
            'negation_clause': bool(NEGATION.search(text)),
            'meta_geometry_assert': bool(META_ASSERT.search(text)),
            'crossed_layout_sentence': bool(CROSS_SENT.search(text)),
            'colour_skeleton_claim': bool(COLOUR_SKELETON.search(text)),
        }
        for k, v in flags.items():
            if v:
                table[k] += 1
                if len(examples[k]) < 6:
                    m = (EXACT_DISTANCE.search(text) or NEGATION.search(text)
                         or META_ASSERT.search(text) or CROSS_SENT.search(text)
                         or COLOUR_SKELETON.search(text)
                         or PIXEL_NUMBER.search(text))
                    s = max(0, m.start() - 90)
                    examples[k].append({'pair_id': it['pair_id'], 'dist': dist,
                                        'snippet': re.sub(r'\s+', ' ', text[s:m.end() + 110])})
        # separation claim vs measured distance, at three thresholds
        if flags['negation_clause'] and dist is not None:
            for th in (5, 16, 50):
                touching = dist <= th
                threshold_matrix[f'negation_and_touching_le{th}'] += int(touching)
        table['left_actor_' + str(it.get('left_actor'))] += 1
        if bool(it.get('is_crossed')):
            table['is_crossed_true'] += 1
        rows.append({'pair_id': it['pair_id'], 'split': it['split'], 'dist': dist,
                     'left_actor': it.get('left_actor'), 'is_crossed': it.get('is_crossed'),
                     **flags})

    n = len(items)
    # Coverage goes in the same summary as the rates: 0.00% over a fraction of the bank is not a
    # clean dataset, and a reader must be able to tell the two apart without counting by hand.
    table['records_measured'] = n
    for split_name, count in per_split.items():
        table[f'rows_{split_name}'] = count
    table['coverage_shortfall'] = shortfall
    defect_keys = {'pixel_number', 'exact_distance_phrase', 'negation_clause',
                   'meta_geometry_assert', 'crossed_layout_sentence', 'colour_skeleton_claim'}
    summary = {'n': n, 'expected_records': args.expect_records,
               'absent_bank_files': absent,
               'counts': dict(table),
               'rates': {k: round(100.0 * v / n, 2) for k, v in table.items() if k in defect_keys},
               'negation_vs_distance_matrix': dict(threshold_matrix),
               'dist_distribution_of_negation_items': sorted(
                   r['dist'] for r in rows if r['negation_clause'] and r['dist'] is not None)[::max(
                   1, len([r for r in rows if r['negation_clause']]) // 20 or 1)]}
    out_dir = root / 'report' / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'contamination_items.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    (out_dir / 'contamination_summary.json').write_text(json.dumps(
        {'summary': summary, 'examples': examples}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('--- examples ---')
    for k, ex in examples.items():
        print('##', k)
        for e in ex[:3]:
            print('  ', e['pair_id'], 'dist=', e['dist'], '::', e['snippet'][:220])
    print('WROTE', out_dir)
    if shortfall or absent:
        print('SCAN COVERAGE INCOMPLETE: measured', n, 'of', args.expect_records,
              '| absent bank files:', absent,
              '| these rates describe a partial bank only')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
