import importlib.util
from pathlib import Path
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_refine', ROOT / 'scripts/refine.py')
refine = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(refine)
K = np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]])
VIS = {'confidence': .3, 'ownership_margin': .02, 'maximum_projection_cost': .15,
       'occlusion_depth_margin_m': .05, 'occlusion_segment_distance': .08, 'border_px': 2}


def candidate(x, z):
    joints = np.zeros((127, 3)); joints[:, 2] = z; joints[:, 0] = x
    joints[0] = [x, 0., z]
    return {'j3d': joints, 'bbox_orig': [x * 100, 0, x * 100 + 100, 200]}


def observation(x, score=1.):
    return {'xy': np.tile([x * 100 + 50., 50.], (12, 1)).tolist(),
            'scores': [score] * 12, 'bbox': [x * 100, 0, x * 100 + 100, 200],
            'joint_names': list(refine.BODY_NAMES)}


class VisibilityTests(unittest.TestCase):
    def test_low_confidence_and_out_of_frame_points_are_not_supervision(self):
        obs = observation(0); obs['scores'][0] = .1; obs['xy'][1] = [-1, 50]; obs['xy'][2] = [350, 50]
        candidates = [candidate(0, 4), candidate(2, 4)]
        candidates[0]['j3d'][refine.SMPL_IDS[2], 0] = 12.
        gates = refine.build_gates(candidates, [obs, None], K, [400, 200], VIS)
        self.assertFalse(gates['valid'][0, 0]); self.assertFalse(gates['valid'][0, 1])
        self.assertTrue(gates['valid'][0, 2])
        self.assertEqual(int(gates['valid'].sum()), 10)

    def test_arm_occlusion_freezes_gradient_dimensions_not_only_learning_rate(self):
        candidates = [candidate(0, 4), candidate(0, 3)]
        gates = refine.build_gates(candidates, [observation(0), observation(0)], K, [200, 400], VIS)
        self.assertTrue(gates['freeze_body'][0, [15, 16, 17, 18, 19, 20]].any())
        initial = np.zeros((2, 63), np.float32)
        effective = refine.apply_frozen_delta(initial, np.ones((2, 63), np.float32), ~gates['freeze_body'])
        np.testing.assert_array_equal(effective[gates['freeze_body']], 0.)

    def test_missing_observation_has_no_loss_denominator(self):
        gates = refine.build_gates([candidate(0, 4), candidate(2, 4)], [None, None], K, [200, 400], VIS)
        self.assertEqual(gates['valid'].sum(), 0)
        self.assertEqual(gates['counts']['valid_joints'], 0)

    def test_visible_reprojection_is_confidence_weighted(self):
        import torch
        joints = np.zeros((2, 127, 3)); joints[..., 2] = 1.
        joints[0, refine.SMPL_IDS[0], 0] = .2; joints[0, refine.SMPL_IDS[1], 0] = .1
        xy = np.zeros((2, 12, 2)); xy[0, 0] = [80., 50.]; xy[0, 1] = [80., 50.]
        scores = np.zeros((2, 12)); scores[0, :2] = 1.
        valid = np.zeros((2, 12), bool); valid[0, :2] = True
        gates = {'xy': xy, 'scores': scores, 'valid': valid, 'scales': np.array([100., 100.])}
        result = refine.visible_reprojection(torch.as_tensor(joints), gates,
                                             torch.as_tensor(K, dtype=torch.float32))
        self.assertEqual(int(result.numel()), 2)
        np.testing.assert_allclose(sorted(float(x) for x in result), [.1, .2])


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {'penetration_epsilon_m': 1e-8, 'reprojection_tolerance': 1e-6,
                    'max_translation_drift_m': .15, 'max_root_drift_rad': .35,
                    'max_body_joint_drift_rad': .5}

    def row(self, depth=.01, reproj=.1, finite=True, depth_ok=True, frozen=True,
            translation=.0, root=.0, body=.0):
        return {'mean_positive_depth_m': depth, 'visible_reprojection': reproj,
                'finite': finite, 'positive_depth': depth_ok, 'frozen_unchanged': frozen,
                'translation_drift_m': translation, 'root_drift_rad': root,
                'body_joint_drift_rad_max': body}

    def test_acceptance_requires_real_penetration_decrease(self):
        initial = self.row(depth=.02)
        self.assertTrue(refine.acceptable(self.row(depth=.01), initial, self.cfg))
        self.assertFalse(refine.acceptable(self.row(depth=.02), initial, self.cfg))
        self.assertFalse(refine.acceptable(self.row(depth=.03), initial, self.cfg))

    def test_visible_reprojection_and_geometry_drift_are_noninferiority_gates(self):
        initial = self.row(depth=.02, reproj=.1)
        self.assertFalse(refine.acceptable(self.row(depth=.01, reproj=.10001), initial, self.cfg))
        self.assertFalse(refine.acceptable(self.row(depth=.01, translation=.2), initial, self.cfg))
        self.assertFalse(refine.acceptable(self.row(depth=.01, root=.4), initial, self.cfg))
        self.assertFalse(refine.acceptable(self.row(depth=.01, body=.6), initial, self.cfg))

    def test_nan_missing_depth_or_frozen_change_never_passes(self):
        initial = self.row(depth=.02)
        for changed in ({'finite': False}, {'depth_ok': False}, {'frozen': False}):
            self.assertFalse(refine.acceptable(self.row(**changed), initial, self.cfg))

    def test_fallback_is_explicit_and_keeps_initial(self):
        result = refine.choose_export([self.row(depth=.03), self.row(depth=.02)],
                                      self.row(depth=.02), self.cfg, iteration_rows=[])
        self.assertEqual(result['export_reason'], 'no_improving_iterate')
        self.assertEqual(result['selected_iteration'], -1)

    def test_lowest_penetration_feasible_iterate_wins_not_last_iterate(self):
        rows = [self.row(depth=.015), self.row(depth=.008), self.row(depth=.012)]
        result = refine.choose_export(rows, self.row(depth=.02), self.cfg, iteration_rows=[0, 1, 2])
        self.assertEqual(result['selected_iteration'], 1)


if __name__ == '__main__':
    unittest.main()
