#!/usr/bin/env python3
"""Shape of the remediated bank: fixed boilerplate share, word counts, pixel leakage."""

import json
import re
from collections import Counter
from pathlib import Path

EXP = Path('/home/shangguanrz/project/pic-edit/experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020')

FIXED = {
    'F1_edit_two_existing': r'Edit the two existing people in <image1> to match the interaction pose guided by the skeletons',
    'F2_left_right_premise': r'<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> and <image4> guides person 2 on the right in <image1>',
    'F3_repose_header': r'Re-pose both individuals into the target interaction:',
    'F4_preserve_tail': r"Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1> without identity swap",
    'F5_no_objects_tail': r'Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors',
}


def main():
    items = []
    for split in ('test', 'val', 'train'):
        f = EXP / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl'
        items += [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]
    n = len(items)
    print('records:', n)
    for k, pat in FIXED.items():
        print(f'{k}: {sum(1 for it in items if re.search(pat, it["compiled_prompt_inference"], re.I))} / {n}')

    tail = Counter(re.sub(r'<image[ _]?[0-9]>', 'IMG',
                          it['compiled_prompt_inference'].lower())[-170:] for it in items)
    print('identical last 170 chars:', tail.most_common(1)[0][1], '/', n)

    words = sorted(len(it['compiled_prompt_inference'].split()) for it in items)
    print('words min/med/max:', words[0], words[len(words) // 2], words[-1],
          '| <150:', sum(1 for x in words if x < 150), '| >350:', sum(1 for x in words if x > 350))

    values = Counter()
    echo = 0
    for it in items:
        text = it['compiled_prompt_inference']
        for m in re.finditer(r'\b(\d+(?:\.\d+)?)\s*(?:pixels|px)\b', text, re.I):
            values[m.group(1)] += 1
        dist = it.get('min_keypoint_distance')
        if dist is not None and re.search(r'distance of ' + re.escape(str(dist)) + r'\b', text):
            echo += 1
    print('most frequent literal pixel values:', values.most_common(8))
    print('prompts echoing their own min_keypoint_distance number:', echo, '/', n)

    # how much of each prompt is the five fixed blocks
    shares = []
    for it in items:
        text = it['compiled_prompt_inference']
        total = len(text.split())
        fixed_words = 0
        for pat in FIXED.values():
            m = re.search(pat, text, re.I)
            if m:
                fixed_words += len(m.group(0).split())
        shares.append(round(100.0 * fixed_words / max(total, 1)))
    buckets = Counter((s // 10) * 10 for s in shares)
    print('boilerplate share of words (10%% buckets): %s' % dict(sorted(buckets.items())))
    print('boilerplate share median:', sorted(shares)[len(shares) // 2], '%')


if __name__ == '__main__':
    main()
