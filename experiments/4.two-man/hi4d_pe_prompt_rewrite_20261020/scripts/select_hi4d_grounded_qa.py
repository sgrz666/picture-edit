#!/usr/bin/env python3
"""Read-only deterministic QA selection beyond historical failures."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for split in ('val', 'test', 'train'):
        with (args.bank/'prompts'/f'{split}.jsonl').open(encoding='utf-8') as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    selected, found = [], set()
    cache = {}
    wanted = {'val_A','val_B','nearly_equal_wrists','actual_3d_across','nearly_aligned_centers'}
    for row in rows:
        reasons = []
        if row['split'] == 'val':
            reasons.append('val_'+row['left_actor'])
        if row['projected_layout']['band'] == 'nearly_aligned':
            reasons.append('nearly_aligned_centers')
        for person in row['per_person'].values():
            path = args.bank/person['cache']
            if path not in cache:
                cache[path] = json.loads(path.read_text(encoding='utf-8'))
            item = cache[path]
            xy = np.load(item['sources']['npy']['path'])
            if abs(float(xy[20,1]-xy[21,1])) < 3:
                reasons.append('nearly_equal_wrists')
            if any(arm['lateral_band'] == 'across_body' for arm in item['facts']['arms'].values()):
                reasons.append('actual_3d_across')
        fresh = set(reasons) & wanted - found
        if fresh:
            selected.append({'pair_id':row['pair_id'],'reasons':sorted(fresh)})
            found |= fresh
        if found == wanted:
            break
    if found != wanted:
        raise ValueError('QA coverage missing: '+str(wanted-found))
    with args.out.open('x',encoding='utf-8') as stream:
        json.dump({'schema':'hi4d_grounded_qa_selection_v1','bank':str(args.bank),
                   'coverage':sorted(found),'samples':selected},stream,indent=2)
    print(json.dumps(selected))


if __name__ == '__main__':
    main()
