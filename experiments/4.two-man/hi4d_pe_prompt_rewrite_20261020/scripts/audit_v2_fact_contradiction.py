#!/usr/bin/env python3
"""Does the compiled text contradict the geometry fact the pipeline itself injected?

`pe_rewrite_hi4d_q4_v2.py` hands the model a `contact_fact` sentence (contact when
min_keypoint_distance <= 20 px, "close proximity" 20-45 px, "NO physical contact" > 45 px)
and a `layout_fact`. If the resulting prompt then says the opposite, the rewrite stage
ignored its grounding and nothing downstream catches it. Also checks the 45-80 word
instruction for the pose description.
"""

import json
import re
from collections import Counter
from pathlib import Path

EXP = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020')

NEGATION = re.compile(r'no physical contact|no hug|no touch(?:ing)?|no hold|remain separated'
                      r'|without (?:any )?(?:touching|contact)|not touching|no direct contact', re.I)
CONTACT_WORDS = re.compile(r'\bcontact\b|\btouch(?:es|ing)?\b|\bwrap(?:s|ed)? around\b'
                           r'|\bembrace|\bhold(?:s|ing)?\b|\bresting on\b|\bplaced on\b', re.I)


def band(d):
    return 'apart' if d > 45 else ('close' if d > 20 else 'contact')


def main():
    rows = []
    for split in ('test', 'val', 'train'):
        for line in (EXP / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl').read_text(
                encoding='utf-8').splitlines():
            if line.strip():
                rows.append(json.loads(line))

    table = Counter()
    examples = []
    for r in rows:
        d = r.get('min_keypoint_distance')
        text = r.get('compiled_prompt_inference', '')
        if d is None:
            table['no_distance'] += 1
            continue
        b = band(d)
        neg = bool(NEGATION.search(text))
        contact = bool(CONTACT_WORDS.search(text))
        if b == 'contact':
            table['fact_contact_total'] += 1
            if neg:
                table['fact_contact_BUT_text_denies'] += 1
                if len(examples) < 6:
                    m = NEGATION.search(text)
                    examples.append((r['pair_id'], d,
                                     re.sub(r'\s+', ' ', text[max(0, m.start() - 80):m.end() + 100])))
        elif b == 'apart':
            table['fact_apart_total'] += 1
        elif b == 'close':
            table['fact_close_total'] += 1
        pw = r.get('pose_words')
        if pw is not None:
            if pw < 45:
                table['pose_words_lt45'] += 1
            elif pw > 80:
                table['pose_words_gt80'] += 1
            else:
                table['pose_words_in_range'] += 1
        table['pose_words_min'] = min(table.get('pose_words_min', 10**9), pw or 10**9)
        table['pose_words_max'] = max(table.get('pose_words_max', 0), pw or 0)

    n = len(rows)
    print('records:', n)
    for k in sorted(table):
        print(f'  {k}: {table[k]}')
    tot = table['fact_contact_total']
    bad = table['fact_contact_BUT_text_denies']
    print(f'\ninjected "direct physical contact" (<=20px) but prompt denies contact: '
          f'{bad}/{tot} = {100.0*bad/max(tot,1):.1f}% of that band, '
          f'{100.0*bad/n:.1f}% of the bank')
    for e in examples:
        print(' *', e[0], 'dist=', e[1], '::', e[2][:230])


if __name__ == '__main__':
    main()
