"""Small schema fixtures for the read-only on-disk inventory."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).parents[1] / "scripts" / "hia_inventory.py"


def inventory():
    if not SCRIPT.is_file():
        raise AssertionError("The inventory implementation has not been created")
    spec = importlib.util.spec_from_file_location("hia_inventory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class InventoryTests(unittest.TestCase):
    def test_hand_mapping_distribution_preserves_swapped_raw_blocks(self):
        mod = inventory()
        base = {"clip_id": "a", "group_id": "a", "hand_body_wrist_indices": {"hand_a": 4, "hand_b": 7}}
        normal = {**base, "frame_id": "a_0", "hand_block_slices": {"hand_a": [113, 134], "hand_b": [92, 113]}}
        swapped = {**base, "frame_id": "a_1", "hand_block_slices": {"hand_a": [92, 113], "hand_b": [113, 134]}}
        result = mod.summarize_rows([normal, swapped], "hia")
        self.assertIn("hand_mapping_distribution", result)
        self.assertEqual(len(result["hand_mapping_distribution"]), 2)
        self.assertEqual(sorted(item["frames"] for item in result["hand_mapping_distribution"]), [1, 1])

    def test_hia_counts_unique_frames_and_detects_missing_geometry(self):
        mod = inventory()
        with tempfile.TemporaryDirectory() as directory:
            rgb = Path(directory) / "frame.bin"
            rgb.write_bytes(b"fixture")
            pose = Path(directory) / "pose.json"
            pose.write_text(json.dumps({"candidate": [[0, 0]] * 134, "confidence": [1] * 134}))
            row = {"frame_id": "a_0", "clip_id": "a", "group_id": "video_a",
                   "rgb_path": str(rgb), "pose_path": str(pose), "schema": "hia_rgb_pose_v2",
                   "candidate": [[0, 0]] * 134, "confidence": [1] * 134,
                   "face_usable": True, "hand_a_usable": False, "hand_b_usable": True}
            result = mod.summarize_rows([row, row], "hia")
            self.assertEqual(result["frames"], 2)
            self.assertEqual(result["unique_frames"], 1)
            self.assertEqual(result["duplicate_frame_rows"], 1)
            self.assertEqual(result["videos_or_sequences"], 1)
            self.assertEqual(result["modalities"]["rgb"]["existing_nonempty"], 2)
            self.assertEqual(result["modalities"]["normal"]["declared"], 0)
            self.assertEqual(result["modalities"]["normal"]["coverage_rate"], 0)
            self.assertEqual(result["pose_json_shape"]["valid"], 2)

    def test_tiktok_top_level_dwpose_overrides_stale_nested_available_flag(self):
        mod = inventory()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dwpose.json"
            path.write_text(json.dumps({"keypoints_norm": [[0, 0]] * 134, "scores": [1] * 134}))
            row = {"sequence_id": "00001", "stem": "0001", "source_video_group": "raw_1",
                   "dwpose_json": str(path), "available": {"dwpose": False},
                   "paths": {"dwpose": None}}
            result = mod.summarize_rows([row], "tiktok")
            self.assertEqual(result["modalities"]["dwpose_2d_json"]["existing_nonempty"], 1)
            self.assertEqual(result["pose_json_shape"]["valid"], 1)
            self.assertEqual(result["source_groups"], 1)

    def test_hia_records_do_not_double_count_metadata_staging(self):
        mod = inventory()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"clip_id": "a", "evaluations": [{"main_pass": True, "strict_subset": True},
                                                       {"main_pass": False, "strict_subset": False}],
                   "frames": [{"frame_id": "a_0"}]}
            (root / "a.json").write_text(json.dumps(row))
            (root / ".metadata_staging").mkdir()
            (root / ".metadata_staging" / "a.json").write_text(json.dumps(row))
            result = mod.summarize_hia_records(root)
            self.assertEqual(result["videos"], 1)
            self.assertEqual(result["evaluated_frames"], 2)
            self.assertEqual(result["saved_frames"], 1)
            self.assertEqual(result["main_pass_evaluations"], 1)


if __name__ == "__main__":
    unittest.main()
