from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_json, write_json_xb


def selected_configurations(manifest):
    entries = manifest['configurations']
    candidates = manifest.get('candidate_ids')
    if not candidates:
        return entries
    return [entry for entry in entries if entry['config_id'] in set(candidates)]


def rank_screening(summaries, required_frames, required_valid,
                   required_arms=('selected-init', 'joint-full')):
    failures, eligible = {}, []
    for name, summary in summaries.items():
        if summary.get('status') not in ('analysis_complete', 'ok'):
            failures[name] = 'incomplete_run'
            continue
        paired = summary.get('paired', {})
        arm_summaries = summary.get('summaries', {})
        baseline = arm_summaries.get('selected-init', {})
        full = arm_summaries.get('joint-full', {})
        if any(arm_summaries.get(arm, {}).get('state_rows') != required_frames or
               arm_summaries.get(arm, {}).get('valid_two_person_frames', 0) < required_valid
               for arm in required_arms) or full.get('valid_two_person_frames', 0) < baseline.get('valid_two_person_frames', 0):
            failures[name] = 'coverage_below_baseline_or_required'
            continue
        values = {metric: paired.get(metric, {}).get('mean_delta') for metric in
                  ('mean_positive_depth_m', 'root_mpjpe_mm', 'absolute_mpjpe_mm',
                   'pelvis_vector_error_mm', 'e2e_pck10')}
        if any(value is None for value in values.values()):
            failures[name] = 'missing_paired_metric'
            continue
        if values['mean_positive_depth_m'] >= 0.:
            failures[name] = 'no_penetration_improvement'
            continue
        if values['root_mpjpe_mm'] > 5. or values['absolute_mpjpe_mm'] > 5. or values['pelvis_vector_error_mm'] > 5.:
            failures[name] = 'noninferiority_point_estimate'
            continue
        if values['e2e_pck10'] < -.005:
            failures[name] = 'pck10_point_estimate'
            continue
        eligible.append((name, values['mean_positive_depth_m']))
    return sorted(eligible, key=lambda item: item[1]), failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--summaries-dir', type=Path, required=True)
    parser.add_argument('--required-frames', type=int, required=True)
    parser.add_argument('--required-valid', type=int, required=True)
    parser.add_argument('--required-arms', nargs='+', default=['selected-init', 'joint-full'],
                        choices=['selected-init', 'reproj-only', 'collision-only', 'joint-full'])
    parser.add_argument('--top', type=int, default=2)
    parser.add_argument('--output-manifest', type=Path, required=True)
    args = parser.parse_args()
    if args.top <= 0:
        raise ValueError('top must be positive')
    manifest, _ = read_json(args.manifest)
    summaries = {}
    for entry in selected_configurations(manifest):
        summary, _ = read_json(args.summaries_dir / f"{entry['config_id']}.json")
        summaries[entry['config_id']] = summary
    ranked, failures = rank_screening(summaries, args.required_frames, args.required_valid,
                                      tuple(args.required_arms))
    manifest['candidate_ids'] = [name for name, _ in ranked[:args.top]]
    manifest['ranking'] = [{'config_id': name, 'mean_positive_depth_delta_m': delta} for name, delta in ranked]
    manifest['exclusions'] = failures
    write_json_xb(args.output_manifest, manifest)
    print(manifest['candidate_ids'], failures)


if __name__ == '__main__':
    main()
