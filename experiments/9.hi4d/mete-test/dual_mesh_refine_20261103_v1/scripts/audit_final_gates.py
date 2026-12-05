from __future__ import annotations
import argparse
import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_json, sha256_file
from evaluate import build_summary


def make_depth_worse(rows):
    changed = copy.deepcopy(rows)
    for row in changed:
        if row['arm'] == 'joint-full' and row.get('mean_positive_depth_m') is not None:
            row['mean_positive_depth_m'] += .01
    return changed


def make_one_missing(rows):
    changed = copy.deepcopy(rows)
    for row in changed:
        if row['arm'] == 'joint-full' and row['status'] == 'ok':
            row['status'] = 'missing'
            row['mean_positive_depth_m'] = None
            row['root_mpjpe_mm'] = None
            row['absolute_mpjpe_mm'] = None
            row['pelvis_vector_error_mm'] = None
            return changed
    raise ValueError('No valid joint-full row to reverse')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    before = sha256_file(args.results)
    results, _ = read_json(args.results)
    rows = results['rows']
    base = build_summary(rows, total=127)
    depth = build_summary(make_depth_worse(rows), total=127)
    missing = build_summary(make_one_missing(rows), total=127)
    after = sha256_file(args.results)
    if before != after:
        raise AssertionError('Audit modified the original results file')
    if not base['promotion_pass']:
        raise AssertionError('Original final gate did not pass')
    if depth['gates'].get('mean_positive_depth_m') is not False:
        raise AssertionError('Reversed penetration direction did not fail its gate')
    if missing['gates'].get('coverage') is not False or missing['summaries']['joint-full']['state_rows'] != 127:
        raise AssertionError('Missing output did not fail coverage while retaining the 127 denominator')
    print({'original_promotion': base['promotion_pass'],
           'reversed_depth_gate': depth['gates']['mean_positive_depth_m'],
           'missing_coverage_gate': missing['gates']['coverage'],
           'state_rows_after_missing': missing['summaries']['joint-full']['state_rows'],
           'results_sha_unchanged': before == after})


if __name__ == '__main__':
    main()
