import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


def load_exporter():
    script = (Path(__file__).resolve().parents[1] / "experiments" /
              "hand-prior-lora-foundhand10m" / "scripts" / "prepare_foundhand.py")
    assert script.is_file(), "Expected the FoundHand L1 training data exporter"
    spec = importlib.util.spec_from_file_location("prepare_foundhand", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def input_frame(directory, name, color, wrist):
    rgb = directory / f"{name}.jpg"
    labels = directory / f"{name}.npz"
    sdpose = directory / f"{name}-sdpose.npz"
    Image.new("RGB", (512, 512), color).save(rgb)
    np.savez(labels, hand_mask=np.ones((512, 512), dtype=np.uint8))
    points = np.zeros((1, 134, 2), dtype=np.float32)
    scores = np.zeros((1, 134), dtype=np.float32)
    points[0, 92:102] = np.array(wrist) + np.arange(10)[:, None] * np.array([4, 2])
    scores[0, 92:102] = .9
    points[0, 102] = np.array(wrist) + [70, 60]
    scores[0, 102] = .29
    np.savez(sdpose, kp134=points, score134=scores, box_source=np.array("yolo11x"))
    return str(rgb), str(labels), str(sdpose)


@pytest.fixture
def paired_frames(tmp_path):
    a, a_label, a_pose = input_frame(tmp_path, "00001-0", "red", (80, 120))
    b, b_label, b_pose = input_frame(tmp_path, "00002-0", "blue", (280, 160))
    return {
        "pair_id": "HOI4D_train_sequence_00001-0__00002-0", "seq_id": "sequence",
        "dataset": "HOI4D", "split": "train", "a_jpg": a, "b_jpg": b,
        "a_npz": a_label, "b_npz": b_label, "a_sdpose_npz": a_pose, "b_sdpose_npz": b_pose,
        "a_sdpose_people": 1, "b_sdpose_people": 1,
    }


def test_keeps_a_rgb_as_source_b_sdpose_as_condition_and_b_rgb_as_target(paired_frames):
    exporter = load_exporter()
    packet = exporter.prepare_pair(paired_frames)
    a = Path(paired_frames["a_jpg"]).read_bytes()
    b = Path(paired_frames["b_jpg"]).read_bytes()
    assert packet["source"]["bytes"] == a
    assert packet["target"]["bytes"] == b
    assert packet["target_sha256"] == hashlib.sha256(b).hexdigest()
    assert packet["pose_sha256"] == hashlib.sha256(packet["pose"]["bytes"]).hexdigest()
    assert packet["hand_type"] == "left" and "left hand" in packet["caption"]
    left, right = json.loads(packet["pose_joints"])
    assert left[0] == [280.0, 160.0] and left[10] is None
    assert right == [None] * 21
    with Image.open(io.BytesIO(packet["pose"]["bytes"])) as pose:
        assert pose.size == (512, 512)
        assert pose.getpixel((280, 160)) != (0, 0, 0)
        assert pose.getpixel((80, 120)) == (0, 0, 0)


def test_rejects_cross_camera_even_with_matching_rgb_dimensions(paired_frames):
    exporter = load_exporter()
    b = Path(paired_frames["b_jpg"])
    paired_frames["b_jpg"] = str(b.with_name("00002-1.jpg"))
    with pytest.raises(ValueError, match="camera"):
        exporter.prepare_pair(paired_frames)


def test_rejects_sequence_or_rgb_shared_across_splits():
    exporter = load_exporter()
    train = [{"group": "HOI4D:sequence-a", "source_sha256": "a", "target_sha256": "b"}]
    validation = [{"group": "HOI4D:sequence-b", "source_sha256": "c", "target_sha256": "a"}]
    with pytest.raises(ValueError, match="RGB"):
        exporter.verify_disjoint({"train": train, "validation": validation})
    validation[0].update(group="HOI4D:sequence-a", target_sha256="d")
    with pytest.raises(ValueError, match="sequence"):
        exporter.verify_disjoint({"train": train, "validation": validation})
