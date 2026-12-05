"""Geometry provenance and camera contract regression tests (no GPU required)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'hia_geometry.py'


def module():
    spec = importlib.util.spec_from_file_location('hia_geometry', SCRIPT)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class GeometryTests(unittest.TestCase):
    def test_camera_projection_and_bad_depth(self):
        m = module()
        points = np.array([[1., 2., 2.], [0., 0., -1.]])
        xy = m.project_points(points, [100., 200.], [20., 30.])
        np.testing.assert_allclose(xy[0], [69.997500125, 229.9900005], atol=1e-6)
        self.assertTrue(np.isnan(xy[1]).all())

    def test_tiktok_depth_percentiles_and_background(self):
        m = module()
        raw = np.array([[0., 1.], [2., 3.]], dtype=np.float32)
        vis = m.depth_visualization(raw)
        self.assertEqual(int(vis[0, 0]), 0)
        self.assertEqual(int(vis[0, 1]), 255)
        self.assertEqual(int(vis[1, 1]), 1)
        self.assertGreater(int(vis[1, 0]), int(vis[1, 1]))

    def test_partial_or_tampered_artifact_never_resumes(self):
        m = module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / 'artifact.bin'
            artifact.write_bytes(b'geometry')
            source = root / 'source.bin'
            source.write_bytes(b'original-rgb')
            record = {'schema': m.SCHEMA, 'status': 'complete', 'identity_sha256': 'expected',
                      'input': {'image_path':str(source),'image_sha256':m.sha256_file(source)},
                      'artifacts': {'smplx_params': {'path': str(artifact), 'sha256': m.sha256_file(artifact)}}}
            path = root / 'record.json'
            path.write_text(json.dumps(record), encoding='utf-8')
            self.assertTrue(m.cache_valid(path, 'expected'))
            self.assertFalse(m.cache_valid(path, 'changed-input'))
            source.write_bytes(b'tampered-rgb')
            self.assertFalse(m.cache_valid(path, 'expected'))
            source.write_bytes(b'original-rgb')
            artifact.write_bytes(b'changed')
            self.assertFalse(m.cache_valid(path, 'expected'))

    def test_cross_split_duplicate_frame_is_rejected(self):
        m = module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ['train', 'val', 'test']:
                data = [] if split == 'test' else [{'frame_id': '000001_000002', 'clip_id': '000001',
                    'rgb_path': '/same.png', 'rgb_sha256': 'same', 'split': split}]
                (root / (split + '.jsonl')).write_text(''.join(json.dumps(x) + '\n' for x in data))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                m.load_frames(root)

    def test_parts_have_stable_background_and_hand_classes(self):
        m = module()
        weights = np.eye(55, dtype=np.float32)
        faces = np.array([[20, 25, 26], [21, 40, 41], [15, 12, 22]])
        labels = m.face_part_labels(weights, faces)
        np.testing.assert_array_equal(labels, [5, 8, 1])

    def test_explicit_fallback_requires_trusted_in_frame_primary(self):
        m = module()
        box, method = m.choose_person_box(np.empty((0,4)), [2.,3.,8.,9.], 10, 12, True)
        self.assertEqual(method, 'hia_primary_after_official_no_detection')
        np.testing.assert_array_equal(box, [2.,3.,8.,9.])
        with self.assertRaisesRegex(ValueError, 'person_not_detected'):
            m.choose_person_box(np.empty((0,4)), [2.,3.,8.,9.], 10, 12, False)
        with self.assertRaisesRegex(ValueError, 'trusted_primary'):
            m.choose_person_box(np.empty((0,4)), None, 10, 12, True)
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            m.choose_person_box(np.array([[0.,0.,1.,1.]]), [5.,5.,9.,9.], 10, 12, True)


if __name__ == '__main__':
    unittest.main()
