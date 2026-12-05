from __future__ import annotations
import argparse
import glob
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_json, write_json_xb


def choose_representative(rows, count=6, categories=('severe', 'hug', 'light')):
    positive = [row for row in rows if row.get('status') == 'ok'
                and row.get('mean_positive_depth_m') is not None
                and row['mean_positive_depth_m'] > 0]
    seen, chosen = set(), []
    for category in categories:
        candidates = [row for row in positive if row.get('category') == category]
        if candidates:
            best = max(candidates, key=lambda row: row['mean_positive_depth_m'])
            if best['id'] not in seen:
                chosen.append(best); seen.add(best['id'])
    for row in sorted(positive, key=lambda item: item['mean_positive_depth_m'], reverse=True):
        if len(chosen) >= count:
            break
        if row['id'] not in seen:
            chosen.append(row); seen.add(row['id'])
    return chosen[:count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--arm', default='selected-init')
    parser.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        raise ValueError('count must be positive')
    selection, selection_sha = read_json(args.request.parent / 'selected.json')
    category_by_id = {row['id']: row['fit_record']['category'] for row in selection['records']}
    rows = []
    for path in glob.glob(str(args.baseline_root / args.arm / args.split / '*' / 'metrics.json')):
        result = json.loads(Path(path).read_text())
        rows.append({'id': result['id'], 'split': result['split'], 'status': result['status'],
                     'category': category_by_id[result['id']],
                     'mean_positive_depth_m': result['final']['mean_positive_depth_m']})
    chosen = choose_representative(rows, args.count)
    payload = {'schema': 'dual_mesh_representative_frames_v1', 'split': args.split,
               'selection_sha256': selection_sha, 'baseline_root': str(args.baseline_root),
               'available_positive_frames': sum(row['mean_positive_depth_m'] > 0 for row in rows),
               'frames': chosen}
    write_json_xb(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == '__main__':
    main()
