import importlib.util
import tempfile
from pathlib import Path
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_refine_contract', ROOT / 'scripts/refine.py')
refine = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(refine)
CACHE_SPEC = importlib.util.spec_from_file_location('dual_cache_reconstructions', ROOT / 'scripts/cache_reconstructions.py')
cache_reconstructions = importlib.util.module_from_spec(CACHE_SPEC)
CACHE_SPEC.loader.exec_module(cache_reconstructions)


class RunContractTests(unittest.TestCase):
    def test_every_arm_has_127_slots_even_when_selection_failed(self):
        records = [{'id': f'{i:016x}', 'status': 'insufficient_observation',
                    'reason': 'no_reliable_nonduplicate_pair'} for i in range(127)]
        rows = refine.status_rows(records, 'joint-full')
        self.assertEqual(len(rows), 127)
        self.assertTrue(all(row['arm'] == 'joint-full' for row in rows))
        self.assertTrue(all(row['status'] == 'insufficient_observation' for row in rows))

    def test_cache_requires_same_config_and_input_hash(self):
        expected = {'id': 'a' * 16, 'arm': 'joint-full', 'selection_sha256': 'b' * 64,
                    'config_sha256': 'c' * 64, 'status': 'ok'}
        self.assertFalse(refine.cache_reusable(dict(expected, status='error'), expected))
        self.assertTrue(refine.cache_reusable(dict(expected), expected))
        with self.assertRaises(FileExistsError):
            refine.cache_reusable(dict(expected, config_sha256='d' * 64), expected)

    def test_load_reconstruction_preserves_selected_candidate_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'example.npz'
            np.savez(path, candidate_indices=np.array([3, 2], np.int64),
                     expressions=np.array([[1] * 10, [2] * 10], np.float32),
                     body12_joint_max_error_m=np.array([.1, .2]), body12_projection_max_error_px=np.array([.3, .4]),
                     joint_max_error_m=np.array([.5, .6]), projection_max_error_px=np.array([.7, .8]),
                     mesh_max_error_m=np.array([.9, 1.]))
            result = refine.load_reconstruction(path, [3, 2])
            self.assertEqual(list(result['candidate_indices']), [3, 2])
            np.testing.assert_array_equal(result['expressions'], [[1] * 10, [2] * 10])
            self.assertEqual(result['body12_projection_max_error_px'], [.3, .4])
            with self.assertRaises(ValueError):
                refine.load_reconstruction(path, [2, 3])

    def test_reconstruction_row_status_respects_calibrated_body12_gates(self):
        result = {'expression': np.zeros(10, np.float32), 'body12_joint_max_error_m': 1e-3,
                  'body12_projection_max_error_px': .9, 'joint_max_error_m': .002,
                  'projection_max_error_px': 1.1, 'mesh_max_error_m': .002}
        row = cache_reconstructions.reconstruction_row('a' * 16, 'train', 3, result, 'b' * 64,
                                                       1.1e-3, 1.1)
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(row['selection_sha256'], 'b' * 64)
        bad = dict(result, body12_projection_max_error_px=1.2)
        self.assertEqual(cache_reconstructions.reconstruction_row('a' * 16, 'train', 3, bad, 'b' * 64,
                                                                 1.1e-3, 1.1)['status'],
                         'input_reconstruction_failed')


if __name__ == '__main__':
    unittest.main()
