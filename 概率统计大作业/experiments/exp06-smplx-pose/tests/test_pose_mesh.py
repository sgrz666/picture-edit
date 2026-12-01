import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from pose_mesh import _mesh_faces_for_plot, _select_pose_samples, render_mesh_grid


class PoseMeshTest(unittest.TestCase):
    def test_first_four_samples_follow_method_order(self):
        poses = np.arange(6 * 63).reshape(6, 63)
        selected = _select_pose_samples({"reference": poses, "generated": poses[:2]})
        self.assertEqual(list(selected), ["reference", "generated"])
        np.testing.assert_array_equal(selected["reference"], poses[:4])
        np.testing.assert_array_equal(selected["generated"], poses[:2])

    def test_invalid_rows_are_rejected_before_model_loading(self):
        poses = np.zeros((5, 63))
        poses[-1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            render_mesh_grid({"sample": poses}, Path("missing.npz"), Path("mesh.png"), "cpu")
        with self.assertRaisesRegex(ValueError, "shape"):
            render_mesh_grid({"sample": poses[:, :62]}, Path("missing.npz"), Path("mesh.png"), "cpu")

    def test_existing_output_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "mesh.png"
            output.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                render_mesh_grid({"sample": np.zeros((1, 63))}, Path("missing.npz"), output, "cpu")
            self.assertEqual(output.read_bytes(), b"existing")

    def test_far_face_is_drawn_before_near_face(self):
        vertices = np.array([
            [0, 0, 2.0], [1, 0, 2.0], [0, 1, 2.0],
            [0, 0, -2.0], [2, 0, -2.0], [0, 2, -2.0],
        ])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        projected, colors = _mesh_faces_for_plot(vertices, faces)
        np.testing.assert_array_equal(projected[0], vertices[faces[1], :2])
        np.testing.assert_array_equal(projected[1], vertices[faces[0], :2])
        self.assertEqual(colors.shape, (2, 3))
        self.assertTrue(np.all((colors >= 0) & (colors <= 1)))
