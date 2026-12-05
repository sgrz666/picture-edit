import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class PoseDataTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "dataset"
        self.output = Path(temporary.name) / "poses"
        self.split_manifest = self.root / "TikTok_v3/manifests/usable_frame_pool_split.jsonl"
        self.split_manifest.parent.mkdir(parents=True)
        self.rows = []

    def add_sequence(self, sequence, group, split, first_joint_x):
        poses = torch.zeros((len(first_joint_x), 63), dtype=torch.float64)
        poses[:, 0] = torch.tensor(first_joint_x, dtype=torch.float64)
        source = self.root / "TikTok_3d_assets_native" / sequence / "smplestx"
        source.mkdir(parents=True)
        torch.save({"body_pose": poses}, source / "params.pt")
        frame_map = source / "frame_map.json"
        frames = []
        for index in range(len(poses)):
            stem = f"{index + 1:04d}"
            frames.append({"index": index, "stem": stem})
            self.rows.append({
                "sequence_id": sequence,
                "stem": stem,
                "smplestx_index": index,
                "source_video_group": group,
                "split": split,
                "paths": {"smplestx_params": "/stale/source/params.pt"},
            })
        frame_map.write_text(json.dumps({"frames": frames}), encoding="utf-8")
        return frame_map

    def prepare(self):
        from pose_data import prepare_dataset

        with self.split_manifest.open("w", encoding="utf-8") as handle:
            for row in self.rows:
                handle.write(json.dumps(row) + "\n")
        return prepare_dataset(self.root, self.output)

    def test_prepares_principal_rotvecs_and_fingerprints_sources(self):
        frame_map = self.add_sequence("00001", "clip-a", "train", [3.5, float("nan"), 0.2])
        self.add_sequence("00002", "clip-b", "val", [0.1])
        self.add_sequence("00003", "clip-c", "test", [0.3])
        report = self.prepare()
        with np.load(self.output / "poses.npz", allow_pickle=False) as data:
            self.assertEqual(data["train"].shape, (2, 63))
            self.assertEqual(data["train"].dtype, np.float64)
            self.assertEqual(data["train_groups"].tolist(), ["clip-a", "clip-a"])
            self.assertEqual(data["val_groups"].tolist(), ["clip-b"])
            self.assertEqual(data["test_groups"].tolist(), ["clip-c"])
            np.testing.assert_allclose(data["train"][:, 0], [3.5 - 2 * np.pi, 0.2])
        self.assertEqual(report["splits"]["train"]["nonfinite_rows_rejected"], 1)
        self.assertEqual(report["splits"]["train"]["reparameterized_rows"], 1)
        self.assertEqual(report["split_manifest"]["sha256"], hashlib.sha256(self.split_manifest.read_bytes()).hexdigest())
        self.assertEqual(report["sources"]["00001"]["frame_map_sha256"], hashlib.sha256(frame_map.read_bytes()).hexdigest())
        self.assertEqual(report["archive"]["sha256"], hashlib.sha256((self.output / "poses.npz").read_bytes()).hexdigest())
        self.assertEqual(report, json.loads((self.output / "data_manifest.json").read_text(encoding="utf-8")))

    def test_rejects_repeated_manifest_frame(self):
        self.add_sequence("00001", "clip-a", "train", [0.2])
        self.rows.append(dict(self.rows[-1]))
        with self.assertRaisesRegex(ValueError, "Duplicate manifest frame"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_rejects_source_video_group_leakage(self):
        self.add_sequence("00001", "clip-a", "train", [0.2])
        self.add_sequence("00002", "clip-a", "val", [0.3])
        with self.assertRaisesRegex(ValueError, "group .* spans splits"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_rejects_sequence_leakage(self):
        self.add_sequence("00001", "clip-a", "train", [0.2, 0.3])
        self.rows[1].update(split="val", source_video_group="clip-b")
        with self.assertRaisesRegex(ValueError, "Sequence .* spans splits"):
            self.prepare()

    def test_rejects_inconsistent_mapping(self):
        self.add_sequence("00001", "clip-a", "train", [0.2, 0.3])
        self.add_sequence("00002", "clip-b", "val", [0.1])
        self.add_sequence("00003", "clip-c", "test", [0.4])
        self.rows[0]["smplestx_index"] = 1
        with self.assertRaisesRegex(ValueError, "Frame index mismatch"):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_removes_all_cross_split_exact_copies(self):
        self.add_sequence("00001", "clip-a", "train", [0.2, 0.7, 0.7, -0.0])
        self.add_sequence("00002", "clip-b", "val", [0.1, 0.2])
        self.add_sequence("00003", "clip-c", "test", [0.3, 0.0])
        report = self.prepare()
        self.assertEqual(report["exact_pose_duplicates"]["raw_cross_split_keys"], 2)
        self.assertEqual(report["splits"]["train"]["cross_split_exact_rows_rejected"], 2)
        self.assertEqual(report["splits"]["train"]["within_split_exact_duplicate_rows"], 1)
        with np.load(self.output / "poses.npz", allow_pickle=False) as data:
            np.testing.assert_allclose(data["train"][:, 0], [0.7, 0.7])
            np.testing.assert_allclose(data["val"][:, 0], [0.1])
            np.testing.assert_allclose(data["test"][:, 0], [0.3])

    def test_rejects_split_without_finite_pose_rows(self):
        self.add_sequence("00001", "clip-a", "train", [0.2])
        self.add_sequence("00002", "clip-b", "val", [float("inf")])
        self.add_sequence("00003", "clip-c", "test", [0.4])
        with self.assertRaisesRegex(ValueError, "val has no eligible pose rows"):
            self.prepare()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
