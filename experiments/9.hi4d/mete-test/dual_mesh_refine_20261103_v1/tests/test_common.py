import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
SPEC = importlib.util.spec_from_file_location('dual_common', ROOT / 'scripts/common.py')
common = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(common)


class CommonTests(unittest.TestCase):
    def test_body12_mapping_is_named_and_not_coco(self):
        self.assertEqual(common.BODY_NAMES[4:6], ['left_wrist', 'right_wrist'])
        self.assertEqual(common.SMPL_IDS, [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])

    def test_fit_view_drops_every_privileged_field(self):
        record = {key: 1 for key in common.FIT_RECORD_KEYS}
        record.update(gt_boxes=[[0, 0, 1, 1]], gt_xy='secret', gt_xyz='secret',
                      masks='secret', smpl='secret', contacts='secret')
        view = common.fit_record(record)
        self.assertEqual(set(view), set(common.FIT_RECORD_KEYS))
        encoded = json.dumps(view)
        for forbidden in ('secret', 'gt_', 'mask', 'smpl', 'contact'):
            self.assertNotIn(forbidden, encoded)

    def test_nonfinite_json_and_overwrite_are_rejected(self):
        with self.assertRaises(ValueError):
            common.strict_loads(b'{"x": NaN}')
        with self.assertRaises(FileExistsError):
            common.write_json_xb(Path(__file__), {'x': 1})

    def test_json_writer_serializes_numpy_scalars_and_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'example.json'
            common.write_json_xb(path, {'vector': np.arange(3, dtype=np.float32),
                                        'scalar': np.float64(1.5), 'flag': np.bool_(True)})
            self.assertEqual(json.loads(path.read_text()), {'vector': [0., 1., 2.], 'scalar': 1.5, 'flag': True})

    def test_projection_rejects_nonpositive_depth(self):
        k = np.array([[100., 0., 50.], [0., 200., 60.], [0., 0., 1.]])
        np.testing.assert_allclose(common.project(np.array([[1., 2., 4.]]), k), [[75., 160.]])
        with self.assertRaises(ValueError):
            common.project(np.array([[1., 2., 0.]]), k)


if __name__ == '__main__':
    unittest.main()
