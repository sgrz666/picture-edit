import importlib.util
from pathlib import Path
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_evaluate', ROOT / 'scripts/evaluate.py')
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)


class EvaluateTests(unittest.TestCase):
    def test_missing_person_keeps_gt_joint_denominator(self):
        row = {'gt_joint_count': 24, 'pck05_hits': 6, 'pck10_hits': 12, 'status': 'ok',
               'root_mpjpe_mm': None, 'absolute_mpjpe_mm': None, 'pelvis_vector_error_mm': None,
               'mean_positive_depth_m': None, 'penetrating_vertex_rate_2mm': None,
               'penetrating_p95_m': None, 'max_penetration_over_5mm': None}
        result = evaluate.coverage([row])
        self.assertEqual(result['frames'], 1)
        self.assertEqual(result['e2e_pck10'], .5)
        self.assertEqual(result['e2e_pck05'], .25)

    def test_delta_direction_is_joint_full_minus_selected_init(self):
        a = [{'id': 'x', 'value': .1, 'pair': 'p1', 'status': 'ok'}]
        b = [{'id': 'x', 'value': .2, 'pair': 'p1', 'status': 'ok'}]
        result = evaluate.paired_bootstrap(a, b, 'value', 'pair', seed=1, repetitions=100)
        self.assertAlmostEqual(result['mean_delta'], -.1)
        self.assertEqual(result['n'], 1)

    def test_cluster_bootstrap_resamples_actors_not_individual_frames(self):
        a = [{'id': str(i), 'value': 1., 'pair': 'p' + str(i % 2), 'status': 'ok'} for i in range(8)]
        b = [{'id': str(i), 'value': 0., 'pair': 'p' + str(i % 2), 'status': 'ok'} for i in range(8)]
        result = evaluate.paired_bootstrap(a, b, 'value', 'pair', seed=2, repetitions=100)
        self.assertEqual(result['actor_clusters'], 2)
        self.assertEqual(result['n'], 8)
        self.assertIsNotNone(result['ci95'])

    def test_effect_gate_must_fail_when_direction_is_reversed(self):
        intervals = {'mean_positive_depth_m': [-1., -.1], 'root_mpjpe_mm': [0., 1.],
                     'absolute_mpjpe_mm': [0., 1.], 'pelvis_vector_error_mm': [0., 1.],
                     'e2e_pck10': [0., .1]}
        self.assertTrue(evaluate.metric_gates(intervals)['mean_positive_depth_m'])
        intervals['mean_positive_depth_m'] = [-.1, .1]
        self.assertFalse(evaluate.metric_gates(intervals)['mean_positive_depth_m'])
        intervals['mean_positive_depth_m'] = [-1., -.1]
        intervals['root_mpjpe_mm'] = [0., 5.1]
        self.assertFalse(evaluate.metric_gates(intervals)['root_mpjpe_mm'])
        intervals['e2e_pck10'] = [-.01, 0.]
        self.assertFalse(evaluate.metric_gates(intervals)['e2e_pck10'])

    def test_coverage_gate_cannot_pass_with_partial_denominator(self):
        self.assertFalse(evaluate.coverage_gate(
            {'joint-full': 100, 'selected-init': 100, 'reproj-only': 100, 'collision-only': 100},
            {'joint-full': 100, 'selected-init': 100, 'reproj-only': 100, 'collision-only': 100}, 127))
        self.assertTrue(evaluate.coverage_gate(
            {'joint-full': 125, 'selected-init': 125, 'reproj-only': 125, 'collision-only': 125},
            {'joint-full': 127, 'selected-init': 127, 'reproj-only': 127, 'collision-only': 127}, 127))
        self.assertFalse(evaluate.coverage_gate(
            {'joint-full': 124, 'selected-init': 125, 'reproj-only': 125, 'collision-only': 125},
            {'joint-full': 127, 'selected-init': 127, 'reproj-only': 127, 'collision-only': 127}, 127))

    def test_one_actor_cluster_has_no_false_ci(self):
        a = [{'id': 'x', 'value': .1, 'pair': 'only', 'status': 'ok'}]
        b = [{'id': 'x', 'value': .2, 'pair': 'only', 'status': 'ok'}]
        result = evaluate.paired_bootstrap(a, b, 'value', 'pair', seed=1, repetitions=10)
        self.assertIsNone(result['ci95'])

    def test_score_missing_frame_keeps_gt_denominator_and_zero_pck(self):
        x = np.array([[20, 10], [60, 20], [10, 30], [80, 50], [5, 70], [90, 90],
                      [25, 60], [55, 65], [20, 100], [60, 115], [15, 150], [65, 170]], float)
        record = {'id': 'example', 'split': 'train', 'pair': 'pair01', 'category': 'severe',
                  'gt_xy': np.stack([x, x + [200, 0]]).tolist(), 'gt_valid': np.ones((2, 12), bool).tolist(),
                  'gt_boxes': [[0, 0, 100, 200], [180, 0, 380, 200]]}
        row = evaluate.score_gt_frame(record, None, 'missing')
        self.assertEqual(row['gt_joint_count'], 24)
        self.assertEqual(row['e2e_pck10'], 0.)
        self.assertIsNone(row['root_mpjpe_mm'])
        self.assertIsNone(row['mean_positive_depth_m'])

    def test_build_summary_keeps_state_rows_and_paired_direction(self):
        base = {'gt_joint_count': 10, 'pck05_hits': 5, 'pck10_hits': 7, 'e2e_pck10': .7,
                'e2e_pck05': .5, 'root_mpjpe_mm': 50., 'absolute_mpjpe_mm': 60.,
                'pelvis_vector_error_mm': 10., 'mean_positive_depth_m': .01,
                'penetrating_vertex_rate_2mm': .2, 'penetrating_p95_m': .02,
                'max_penetration_over_5mm': True, 'status': 'ok', 'split': 'train',
                'category': 'severe', 'pair': 'p1'}
        rows = []
        for arm, depth in [('selected-init', .01), ('joint-full', .005)]:
            row = dict(base, id='x', arm=arm, mean_positive_depth_m=depth)
            rows.append(row)
        for arm in ('reproj-only', 'collision-only'):
            rows.append(dict(base, id='x', arm=arm, e2e_pck10=.7, root_mpjpe_mm=50.,
                             absolute_mpjpe_mm=60., pelvis_vector_error_mm=10.))
        summary = evaluate.build_summary(rows, total=1)
        self.assertEqual(summary['summaries']['joint-full']['state_rows'], 1)
        self.assertAlmostEqual(summary['paired']['mean_positive_depth_m']['mean_delta'], -.005)
        self.assertEqual(summary['paired']['mean_positive_depth_m']['direction'],
                         'joint-full minus selected-init')

    def test_subset_analysis_has_no_promotion_claim(self):
        base = {'id': 'x', 'split': 'train', 'category': 'severe', 'pair': 'p1', 'status': 'ok',
                'gt_joint_count': 10, 'pck05_hits': 5, 'pck10_hits': 7, 'e2e_pck10': .7,
                'root_mpjpe_mm': 50., 'absolute_mpjpe_mm': 60., 'pelvis_vector_error_mm': 10.,
                'mean_positive_depth_m': .01, 'penetrating_vertex_rate_2mm': .2,
                'penetrating_p95_m': .02, 'max_penetration_over_5mm': True}
        rows = [dict(base, arm='selected-init', mean_positive_depth_m=.01),
                dict(base, arm='joint-full', mean_positive_depth_m=.005)]
        summary = evaluate.analysis_summary(rows, 2)
        self.assertFalse(summary['promotion_pass'])
        self.assertEqual(summary['total_denominator'], 2)
        self.assertEqual(summary['paired']['mean_positive_depth_m']['direction'],
                         'joint-full minus selected-init')

    def test_missing_ci_is_insufficient_power_not_improvement(self):
        text = evaluate.render_conclusion({'mean_positive_depth_m': None}, {'mean_positive_depth_m': -.01})
        self.assertIn('指标功效不足', text)
        self.assertNotIn('统计上可分辨的穿透下降', text)

    def test_selection_gap_lists_every_frame(self):
        records = [{'id': 'a', 'status': 'ok'}, {'id': 'b', 'status': 'insufficient_observation'},
                   {'id': 'c', 'status': 'insufficient_observation'}]
        self.assertEqual(evaluate.selection_gap(records), ['b', 'c'])

    def test_probe_status_defaults_missing_probes_to_false(self):
        result = evaluate.probe_status({'sphere_signed_scale': True, 'reversed_winding': 1})
        self.assertTrue(result['sphere_signed_scale'])
        self.assertFalse(result['reversed_winding'])
        self.assertEqual(sum(value is True for value in result.values()), 1)

    def test_selected_init_can_use_shared_baseline_root(self):
        run_root = Path('/run/screen/config')
        baseline_root = Path('/run/baseline')
        selected = evaluate.frame_path('selected-init', 'train', 'x', run_root, baseline_root)
        optimized = evaluate.frame_path('joint-full', 'train', 'x', run_root, baseline_root)
        self.assertEqual(selected, baseline_root / 'selected-init' / 'train' / 'x')
        self.assertEqual(optimized, run_root / 'joint-full' / 'train' / 'x')


if __name__ == '__main__':
    unittest.main()
