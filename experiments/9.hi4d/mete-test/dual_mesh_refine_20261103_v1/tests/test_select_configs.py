import importlib.util
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('select_configs', ROOT / 'scripts/select_configs.py')
selector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selector)


class SelectionRuleTests(unittest.TestCase):
    def summary(self, depth=-.002, root=1., absolute=1., pelvis=1., pck=0.):
        return {'status': 'analysis_complete', 'paired': {
                    'mean_positive_depth_m': {'mean_delta': depth},
                    'root_mpjpe_mm': {'mean_delta': root},
                    'absolute_mpjpe_mm': {'mean_delta': absolute},
                    'pelvis_vector_error_mm': {'mean_delta': pelvis},
                    'e2e_pck10': {'mean_delta': pck}},
                'summaries': {'selected-init': {'state_rows': 77, 'valid_two_person_frames': 76},
                              'joint-full': {'state_rows': 77, 'valid_two_person_frames': 76}}}

    def test_eligible_config_is_sorted_by_penetration_improvement(self):
        summaries = {'a': self.summary(depth=-.001), 'b': self.summary(depth=-.003),
                     'c': self.summary(depth=-.002, root=6.)}
        ranked, failures = selector.rank_screening(summaries, required_frames=77, required_valid=76)
        self.assertEqual([name for name, _ in ranked], ['b', 'a'])
        self.assertIn('c', failures)

    def test_config_without_penetration_decrease_is_excluded(self):
        ranked, failures = selector.rank_screening({'a': self.summary(depth=0.)}, 77, 76)
        self.assertEqual(ranked, [])
        self.assertEqual(failures['a'], 'no_penetration_improvement')

    def test_coverage_or_incomplete_run_is_excluded(self):
        low = self.summary(); low['summaries']['joint-full']['valid_two_person_frames'] = 75
        incomplete = self.summary(); incomplete['status'] = 'incomplete'
        ranked, failures = selector.rank_screening({'low': low, 'incomplete': incomplete}, 77, 76)
        self.assertEqual(ranked, [])
        self.assertEqual(failures['low'], 'coverage_below_baseline_or_required')
        self.assertEqual(failures['incomplete'], 'incomplete_run')

    def test_only_candidate_ids_are_loaded_for_val(self):
        manifest = {'configurations': [{'config_id': 'a'}, {'config_id': 'b'}], 'candidate_ids': ['a']}
        self.assertEqual([entry['config_id'] for entry in selector.selected_configurations(manifest)], ['a'])

    def test_val_rank_requires_all_four_arm_states(self):
        missing = self.summary(depth=-.002)
        missing['summaries'].pop('reproj-only', None)
        ranked, failures = selector.rank_screening({'a': missing}, 26, 25,
                                                   required_arms=('selected-init', 'reproj-only', 'collision-only', 'joint-full'))
        self.assertEqual(ranked, [])
        self.assertEqual(failures['a'], 'coverage_below_baseline_or_required')


if __name__ == '__main__':
    unittest.main()
