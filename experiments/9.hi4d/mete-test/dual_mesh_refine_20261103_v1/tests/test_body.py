import importlib.util
from pathlib import Path
import pickle
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_body', ROOT / 'scripts/body.py')
body = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(body)


class BodyTests(unittest.TestCase):
    def setUp(self):
        self.rotvec = np.arange(159, dtype=np.float32).reshape(53, 3) / 1000
        self.shape = np.arange(10, dtype=np.float32) / 100

    def test_full53_layout_and_zero_expression(self):
        params = body.decode_full53(self.rotvec, self.shape)
        np.testing.assert_array_equal(params['global_orient'], self.rotvec[0])
        np.testing.assert_array_equal(params['body_pose'], self.rotvec[1:22].reshape(-1))
        np.testing.assert_array_equal(params['left_hand_pose'], self.rotvec[22:37].reshape(-1))
        np.testing.assert_array_equal(params['right_hand_pose'], self.rotvec[37:52].reshape(-1))
        np.testing.assert_array_equal(params['jaw_pose'], self.rotvec[52])
        np.testing.assert_array_equal(params['expression'], np.zeros(10))
        self.assertEqual(params['betas'].shape, (10,))

    def test_translation_is_camera_pelvis_minus_untranslated_pelvis(self):
        np.testing.assert_allclose(body.standard_translation([4., 5., 6.], [1., 2., 3.]), [3., 3., 3.])
        with self.assertRaises(ValueError):
            body.standard_translation([np.nan, 0., 1.], [0., 0., 0.])

    def test_trainable_delta_cannot_change_frozen_body_dimensions(self):
        initial = np.zeros((2, 63), np.float32)
        mask = np.ones((2, 63), bool)
        mask[0, 15:21] = False
        delta = np.full((2, 63), 3., np.float32)
        effective = body.apply_frozen_delta(initial, delta, mask)
        np.testing.assert_array_equal(effective[0, 15:21], np.zeros(6))
        np.testing.assert_array_equal(effective[1], np.full(63, 3.))

    def test_original_camera_path_matches_frozen_generator(self):
        k = np.array([[1117.305871202346, 0., 443.2719330596284],
                      [0., 1117.305871202346, 640.], [0., 0., 1.]])
        transformed, scale, offset = body.original_model_camera(k, [940, 1280], 672)
        self.assertAlmostEqual(scale, .525)
        np.testing.assert_array_equal(offset, [89., 0.])
        np.testing.assert_allclose(transformed[0, 2], 443.2719330596284 * .525 + 89.)

    @unittest.skipUnless(Path('/data/shangguanrz/models/two-man/M2_MultiHMR/code/blocks/smpl_layer.py').is_file(),
                         'requires original MultiHMR code and CUDA')
    def test_original_reconstructor_recovers_expression_and_body12(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        path = '/data/shangguanrz/models/two-man/benchmark_results/M2_MultiHMR_672/predictions.pkl'
        with open(path, 'rb') as stream:
            entry = pickle.load(stream)['809de42848f7edd5']
        reconstructor = body.InputReconstructor('/data/shangguanrz/models/two-man/M2_MultiHMR/code')
        result = reconstructor.reconstruct(entry['predictions'][0], entry['K_orig'], entry['orig_size'], steps=100)
        self.assertLess(result['body12_joint_max_error_m'], 1e-4)
        self.assertLess(result['body12_projection_max_error_px'], .25)
        self.assertGreater(result['mesh_max_error_m'], 0.)
        self.assertLess(result['mesh_max_error_m'], .01)
        self.assertTrue(np.isfinite(result['expression']).all())
        self.assertGreater(float(np.abs(result['expression']).max()), .01)
        standard = body.BodyModel('/home/shangguanrz/project/pic-edit/add/tools/multi-hmr/models/smplx/SMPLX_NEUTRAL.npz')
        params = standard.initial_parameters(entry['predictions'][0], result['expression'])
        np.testing.assert_array_equal(params['expression'], result['expression'])

    @unittest.skipUnless(Path('/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1/data/selected.json').is_file(),
                         'requires frozen remote selection')
    def test_diagnostic_mode_reports_projection_residual_without_raising(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        import json
        root = Path('/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1')
        request = json.loads((root / 'data/request.json').read_text())
        selected = json.loads((root / 'data/selected.json').read_text())
        row = next(record for record in selected['records'] if record['status'] == 'ok' and record['split'] == 'train')
        with open(request['predictions_pkl'], 'rb') as stream:
            entry = pickle.load(stream)[row['id']]
        reconstructor = body.InputReconstructor('/data/shangguanrz/models/two-man/M2_MultiHMR/code')
        results = [reconstructor.reconstruct(entry['predictions'][index], entry['K_orig'], entry['orig_size'],
                                             steps=200, enforce_gates=False)
                   for index in row['candidate_indices']]
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertTrue(np.isfinite(result['projection_max_error_px']))
            self.assertTrue(np.isfinite(result['mesh_max_error_m']))

    @unittest.skipUnless(Path('/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1/data/selected.json').is_file(),
                         'requires frozen remote selection')
    def test_severe_candidates_meet_body12_hard_gate(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        import json
        root = Path('/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1')
        request = json.loads((root / 'data/request.json').read_text())
        selected = json.loads((root / 'data/selected.json').read_text())
        row = next(record for record in selected['records'] if record['status'] == 'ok'
                   and record['split'] == 'train' and record['fit_record']['category'] == 'severe')
        with open(request['predictions_pkl'], 'rb') as stream:
            entry = pickle.load(stream)[row['id']]
        reconstructor = body.InputReconstructor('/data/shangguanrz/models/two-man/M2_MultiHMR/code')
        tolerances = request['input_precision']
        for index in row['candidate_indices']:
            result = reconstructor.reconstruct(entry['predictions'][index], entry['K_orig'], entry['orig_size'])
            self.assertLess(result['body12_joint_max_error_m'], tolerances['body12_joint_tolerance_m'])
            self.assertLess(result['body12_projection_max_error_px'], tolerances['body12_projection_tolerance_px'])


if __name__ == '__main__':
    unittest.main()
