"""Check the coordinate math independently of the detector and its weights."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from smoke_detector import expand_box, map_box_to_full, undo_letterbox


class SmokeGeometryTest(unittest.TestCase):
    def test_expanded_crop_clips_at_actual_canvas_border(self):
        requested, clipped = expand_box([52, 0, 362, 310], [1088, 1440])
        self.assertEqual(requested, [-26, -78, 440, 388])
        self.assertEqual(clipped, [0, 0, 440, 388])

    def test_fractional_box_uses_actual_clipped_origin(self):
        requested, clipped = expand_box([2, 20, 18, 32], [100, 100])
        self.assertEqual(requested, [-2, 17, 22, 35])
        self.assertEqual(map_box_to_full([0.5, 1.25, 19.0, 17.5], clipped, [100, 100]),
                         [0.5, 18.25, 19.0, 34.5])

    def test_letterbox_reverses_scaling_and_padding(self):
        self.assertEqual(undo_letterbox([14, 150, 64, 200], [640, 128], [200, 1000]),
                         [21.875, 234.375, 100.0, 312.5])
        self.assertEqual(undo_letterbox([-2, 14, 130, 68], [96, 128], [200, 100]),
                         [0, 0, 200, 81.25])

    def test_invalid_detection_coordinates_fail(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            map_box_to_full([0, 0, 201, 10], [10, 20, 210, 50], [300, 300])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            map_box_to_full([0, 0, float("nan"), 10], [10, 20, 210, 50], [300, 300])


if __name__ == "__main__":
    unittest.main()
