from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
from common import write_json_xb

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ['sphere_signed_scale', 'reversed_winding', 'artificial_deeper_overlap',
            'swapped_observations', 'missing_candidate', 'duplicate_candidate']
NODES = {
    'sphere_signed_scale': 'tests.test_collision.CollisionTests.test_sphere_signed_depth_has_analytic_scale',
    'reversed_winding': 'tests.test_collision.CollisionTests.test_reversed_winding_fails_orientation_probe',
    'artificial_deeper_overlap': 'tests.test_collision.CollisionTests.test_artificially_deeper_query_has_larger_torch_loss',
    'swapped_observations': 'tests.test_selection.SelectionTests.test_forced_cross_person_observation_swap_has_high_matching_cost',
    'missing_candidate': 'tests.test_selection.SelectionTests.test_low_score_or_single_candidate_is_insufficient',
    'duplicate_candidate': 'tests.test_selection.SelectionTests.test_duplicate_candidates_cannot_become_two_people',
}


def summarize(outcomes):
    return {name: outcomes[name] == 0 for name in REQUIRED}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    outcomes, details = {}, {}
    for name in REQUIRED:
        completed = subprocess.run([args.python, '-m', 'unittest', NODES[name]], cwd=ROOT,
                                   text=True, capture_output=True, check=False)
        outcomes[name] = completed.returncode
        details[name] = {'node': NODES[name], 'returncode': completed.returncode,
                         'stdout': completed.stdout, 'stderr': completed.stderr}
    payload = dict(summarize(outcomes), details=details)
    write_json_xb(args.output, payload)
    print({name: payload[name] for name in REQUIRED})
    return 0 if all(payload[name] for name in REQUIRED) else 1


if __name__ == '__main__':
    raise SystemExit(main())
