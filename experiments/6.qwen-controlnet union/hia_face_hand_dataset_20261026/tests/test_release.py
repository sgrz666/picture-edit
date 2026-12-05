import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hia_release import pixel_similarity


def test_same_image_is_confirmed():
    image = np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    assert pixel_similarity(image, image)["confirmed"] is True


def test_small_encoding_noise_is_confirmed():
    image = np.random.default_rng(2).integers(10, 245, (128, 128, 3), dtype=np.uint8)
    changed = np.clip(image.astype(float) + np.random.default_rng(3).normal(0, 1, image.shape), 0, 255).astype(np.uint8)
    assert pixel_similarity(image, changed)["confirmed"] is True


def test_similar_background_different_subject_location_is_not_confirmed():
    left = np.full((128, 128, 3), 240, np.uint8)
    right = left.copy()
    left[20:110, 30:60] = [30, 80, 160]
    right[20:110, 70:100] = [30, 80, 160]
    assert pixel_similarity(left, right)["confirmed"] is False


def test_full_export_audit_checks_every_frame_candidate(monkeypatch):
    import hia_identity
    image = np.random.default_rng(4).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    monkeypatch.setattr(hia_identity, "_read_png", lambda path: image)
    frames = [{"clip_id": clip, "frame_id": f"{clip}_{i}", "frame_idx": i, "rgb_path": "unused.png"}
              for clip in ("a", "b") for i in range(4)]
    audit = hia_identity.near_duplicate_links(frames, max_per_clip=8, full_export_audit=True)
    assert audit["fingerprinted_frames"] == 8
    assert len(audit["neighbors"]) == 16
