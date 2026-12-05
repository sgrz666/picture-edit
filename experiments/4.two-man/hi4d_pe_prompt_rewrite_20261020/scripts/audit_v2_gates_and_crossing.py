#!/usr/bin/env python3
"""Two claims that must be measured, not inferred.

1. Does the v5 fixed-pair selector still accept the regenerated bank? It pins schema
   `hi4d_pei2i_q4_plan_a_v1` and re-hashes the prompt text; reproduce that check read-only.
2. For the pairs flagged `is_crossed`, does the prompt say the person crossed, or does it
   assert they "remain on the left side" -- which is the opposite of the target geometry?
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

EXP = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020')
PINNED_SCHEMA = 'hi4d_pei2i_q4_plan_a_v1'   # scripts/data/prepare_qwen21_fixedpair_v5.py:46
PINNED_IDS = ('train_pair12_highfive12_cam4_000011_000082',
              'train_pair12_highfive12_cam4_000011_000112')

REMAINS = re.compile(r'remains? on the left side|remains? on the right side|'
                     r'stays? on the left|stays? on the right', re.I)
CROSSED = re.compile(r'crossed over|has moved to the (?:left|right) side|'
                     r'moved to the opposite side|originally on the left', re.I)


def main():
    bank = {}
    for split in ('test', 'val', 'train'):
        for line in (EXP / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl').read_text(
                encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                bank[rec['pair_id']] = rec

    print('=== 1. v5 selector gate (read-only reproduction) ===')
    for pid in PINNED_IDS:
        r = bank.get(pid)
        if r is None:
            print(f'  {pid}: MISSING from bank -> KeyError in selector')
            continue
        text = r['compiled_prompt_inference']
        sha_ok = hashlib.sha256(text.encode()).hexdigest() == r['compiled_prompt_inference_sha256']
        schema_ok = r['schema'] == PINNED_SCHEMA
        verdict = 'would RAISE' if (not schema_ok or not sha_ok) else 'would pass'
        print(f'  {pid}: schema={r["schema"]} schema_ok={schema_ok} sha_ok={sha_ok} -> {verdict}')

    print()
    print('=== 2. crossed pairs: what does the text actually assert? ===')
    crossed = [r for r in bank.values() if r.get('is_crossed')]
    table = Counter()
    examples = []
    for r in crossed:
        text = r['compiled_prompt_inference']
        has_crossed = bool(CROSSED.search(text))
        has_remains = bool(REMAINS.search(text))
        if has_crossed and not has_remains:
            table['says_crossed_only'] += 1
        elif has_crossed and has_remains:
            table['says_both_contradictory'] += 1
        elif has_remains and not has_crossed:
            table['WRONG_says_remains_put'] += 1
            if len(examples) < 5:
                m = REMAINS.search(text)
                examples.append((r['pair_id'], re.sub(r'\s+', ' ', text[max(0, m.start() - 90):m.end() + 90])))
        else:
            table['says_neither'] += 1
    print('  is_crossed records:', len(crossed))
    for k, v in table.most_common():
        print(f'  {k}: {v}')
    for e in examples:
        print('   *', e[0], '::', e[1][:200])

    print()
    print('=== 3. non-crossed pairs: sanity on the same wording ===')
    stable = [r for r in bank.values() if r.get('is_crossed') is False]
    t2 = Counter()
    for r in stable:
        text = r['compiled_prompt_inference']
        t2['says_remains'] += int(bool(REMAINS.search(text)))
        t2['says_crossed'] += int(bool(CROSSED.search(text)))
    print('  is_crossed=False records:', len(stable), dict(t2))


if __name__ == '__main__':
    main()
