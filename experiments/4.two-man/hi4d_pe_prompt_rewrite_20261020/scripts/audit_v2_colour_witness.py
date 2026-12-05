#!/usr/bin/env python3
"""Population-level test of the colour self-incrimination.

The combined skeleton renders tracked identity A in red and B in blue (verified on a 500-item
sample). The rewrite model therefore sees "<image3> is the blue skeleton" only when it was fed
pose_B in slot 3 -- which happens exactly when left_actor is B. The training assembler, however,
always feeds slot 0 = identity A into <image3>. So the colour words inside the prompt are a
per-record witness to the divergence, and their agreement rate with `left_actor` is measurable
over the whole bank rather than over a handful of hand-checked panels.
"""

import json
import re
from collections import Counter
from pathlib import Path

EXP = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020')

IMG3 = r'(?:<image[\s_]*3>|image3)'
# The first version matched "Person 1 (left, blue top, ... from <image3>)" -- that is a
# garment colour, not a skeleton colour. Require the word "skeleton" between the colour and
# the image reference so only real skeleton-colour claims count.
COLOUR_NEAR_3 = re.compile(
    rf'\b(red|blue|green|yellow|orange|cyan|magenta|pink)\b[^.]{{0,30}}\bskeleton[^.]{{0,30}}{IMG3}'
    rf'|{IMG3}[^.]{{0,30}}\bskeleton[^.]{{0,30}}\b(red|blue|green|yellow|orange|cyan|magenta|pink)\b'
    rf'|\b(red|blue)\b[^.]{{0,15}}\bskeletons?\b|{IMG3}[^.]{{0,25}}\b(?:the\s+)?(red|blue)\b'
    rf'|\b(?:the\s+)?(red|blue)\b[^.]{{0,25}}{IMG3}', re.I)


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
        text = r.get('compiled_prompt_inference', '')
        actor = r.get('left_actor')
        for m in COLOUR_NEAR_3.finditer(text):
            colour = next((g.lower() for g in m.groups() if g), None)
            if colour is None or colour not in ('red', 'blue'):
                table[f'other_colour_{colour}'] += 1
                continue
            # red == identity A, blue == identity B in the combined skeleton
            implied_actor = 'A' if colour == 'red' else 'B'
            key = f'image3_called_{colour}_left_actor_{actor}'
            table[key] += 1
            consistent = implied_actor == actor
            table['consistent' if consistent else 'INCONSISTENT'] += 1
            table['colour_mentions_total'] += 1
            if not consistent and len(examples) < 5:
                examples.append((r['pair_id'], colour, actor,
                                 re.sub(r'\s+', ' ', text[max(0, m.start() - 60):m.end() + 80])))
            break  # one verdict per record

    print('records:', len(rows))
    for k in sorted(table):
        print(f'  {k}: {table[k]}')
    tot = table['consistent'] + table['INCONSISTENT']
    print(f'\ncolour word near <image3> implies the same tracked person as left_actor: '
          f'{table["consistent"]}/{tot} = '
          f'{100.0*table["consistent"]/max(tot,1):.1f}%')
    print('=> if this is ~100%, the prompt text was written against pose_{left_actor} in slot 3,')
    print('   while the assembler feeds slot 0 (= identity A) there.')
    for e in examples:
        print(' *', e[0], 'colour=', e[1], 'left_actor=', e[2], '::', e[3][:190])


if __name__ == '__main__':
    main()
