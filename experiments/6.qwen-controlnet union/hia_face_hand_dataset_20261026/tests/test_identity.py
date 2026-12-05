"""身份链接是防泄漏的保守约束，不是身份真值标签。"""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "hia_identity.py"


@pytest.fixture(scope="module")
def identity():
    spec = importlib.util.spec_from_file_location("hia_identity", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def vector_frame(clip, name, vector):
    return {"clip_id": clip, "frame_id": name, "face_embedding": vector}


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)
    return str(path)


def test_identity_module_exists():
    assert MODULE_PATH.is_file(), "hia_identity.py 尚未实现"


@pytest.mark.parametrize("cosine, expected, strength", [
    (.4199, False, None), (.42, True, "conservative"),
    (.5499, True, "conservative"), (.55, True, "high"),
])
def test_cosine_link_and_high_boundaries(identity, cosine, expected, strength):
    frames = [vector_frame("A", "a", [1, 0]), vector_frame("B", "b", [cosine, np.sqrt(1 - cosine ** 2)])]
    result = identity.link_vectors(frames, block_size=1)
    assert bool(result["links"]) == expected
    if expected:
        assert result["links"] == [["A", "B"]]
        assert result["neighbors"][0]["strength"] == strength
        assert result["neighbors"][0]["cosine"] == pytest.approx(cosine)


def test_all_existing_face_views_find_link_lost_by_one_representative(identity):
    one_view = [vector_frame("A", "a-front", [1, 0]), vector_frame("B", "b", [0, 1])]
    assert identity.link_vectors(one_view)["links"] == []
    all_views = one_view + [vector_frame("A", "a-side", [0, 7])]
    result = identity.link_vectors(all_views, block_size=1)
    assert result["links"] == [["A", "B"]]
    assert result["neighbors"][0]["frame_a"] == "a-side"
    assert result["valid_embeddings"] == 3


def test_same_clip_never_self_links_and_pairs_are_deduplicated(identity):
    result = identity.link_vectors([
        vector_frame("A", "a1", [1, 0]), vector_frame("A", "a2", [1, 0]),
        vector_frame("B", "b1", [1, 0]), vector_frame("B", "b2", [1, 0]),
    ], block_size=2)
    assert result["links"] == [["A", "B"]]
    assert len(result["neighbors"]) == 1


def test_anchor_absent_from_selected_frames_can_be_returned_as_link(identity):
    result = identity.link_vectors([
        vector_frame("new_hia_clip", "selected", [1, 0]),
        vector_frame("000777", "champ-anchor", [1, 0]),
    ])
    assert result["links"] == [["000777", "new_hia_clip"]]


def test_bad_embedding_is_reported_and_never_becomes_zero_similarity(identity):
    result = identity.link_vectors([
        vector_frame("A", "a", [1, 0]), vector_frame("B", "b", [np.nan, 1]),
        vector_frame("C", "c", [0, 0]), vector_frame("D", "d", [1, 0, 0]),
    ])
    assert result["links"] == []
    assert len(result["errors"]) == 3
    json.dumps(result, allow_nan=False)


def test_fingerprint_is_64_bits_with_rgb_mean(identity):
    image = np.full((96, 64, 3), (10, 20, 30), dtype=np.uint8)
    fp = identity.image_fingerprint(image)
    assert len(fp["phash64"]) == 16
    int(fp["phash64"], 16)
    assert fp["rgb_mean"] == [30.0, 20.0, 10.0]


def test_near_duplicate_uses_original_png_and_color_guard(identity, tmp_path):
    yy, xx = np.mgrid[:160, :120]
    gray = (40 + (xx * 3 + yy * 2) % 150).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    frames = []
    for clip, value in [("A", image), ("B", image + 2), ("C", image + 40)]:
        path = write_image(tmp_path / clip / "native.png", value)
        frames.append({"clip_id": clip, "frame_id": clip, "rgb_path": path})
    result = identity.near_duplicate_links(frames)
    assert result["links"] == [["A", "B"]]
    assert result["neighbors"][0]["hamming"] <= 4
    assert result["neighbors"][0]["rgb_mean_distance"] <= 15
    assert result["neighbors"][0]["method"] == "phash64_rgb_mean"


def test_near_duplicate_caps_sampling_at_three_per_clip(identity, tmp_path):
    image = np.full((40, 40, 3), 90, dtype=np.uint8)
    path = write_image(tmp_path / "same.png", image)
    frames = [{"clip_id": clip, "frame_id": f"{clip}-{index:02d}", "rgb_path": path}
              for clip in ("A", "B") for index in range(10)]
    result = identity.near_duplicate_links(frames)
    assert result["sampled_frames"] == 6
    assert result["links"] == [["A", "B"]]


def test_missing_model_marks_anchor_audit_incomplete(identity, tmp_path, monkeypatch):
    monkeypatch.setattr(identity, "MODEL_ROOT", tmp_path / "no-models")
    result = identity.build_identity_audit([], champ_root=tmp_path)
    assert not result["audit_complete"]
    assert result["anchor_evidence"]["status"] == "models_missing"
    assert result["anchor_evidence"]["expected_clips"] == 10
    assert result["errors"]
    json.dumps(result, allow_nan=False)


def test_real_anchor_pipeline_keeps_five_successes_and_only_exact_one_face(identity, tmp_path, monkeypatch):
    class FakeScrfd:
        def detect(self, image, max_num=0):
            # 第一张图不满足 >=.7，不应获得 embedding。
            score = .6 if image[0, 0, 0] == 0 else .9
            return np.array([[0, 0, 20, 20, score]]), np.zeros((1, 5, 2))

    class FakeArc:
        def get_feat(self, aligned):
            return np.array([[1., 0.]])

    monkeypatch.setattr(identity, "_load_anchor_models", lambda threads: (FakeScrfd(), FakeArc(), lambda image, landmark: image))
    for clip in identity.CHAMP_ANCHORS:
        for index in range(8):
            write_image(tmp_path / "frames" / clip / "rgb" / f"{index:06d}.png", np.full((40, 40, 3), index, np.uint8))
    selected = vector_frame("unseen", "f", [1, 0])
    selected["rgb_path"] = write_image(tmp_path / "selected.png", np.full((40, 40, 3), 90, np.uint8))
    result = identity.build_identity_audit([selected], champ_root=tmp_path)
    evidence = result["anchor_evidence"]
    assert evidence["status"] == "complete"
    assert evidence["clips_with_embeddings"] == 10
    for clip in evidence["clips"]:
        assert clip["sampled_frames"] == 6
        assert clip["successful_embeddings"] == 5
        assert len({sample["frame_id"] for sample in clip["samples"]}) == 6
        assert clip["samples"][0]["reason"] == "face_not_exactly_one_above_threshold"
    assert ["000777", "unseen"] in result["links"]
    assert result["audit_complete"]
    assert not result["near_duplicate_evidence"]["errors"]


def test_all_anchors_without_usable_faces_are_explicit_coverage_limits(identity, tmp_path, monkeypatch):
    class NoFace:
        def detect(self, image, max_num=0):
            return np.empty((0, 5)), None

    monkeypatch.setattr(identity, "_load_anchor_models", lambda threads: (NoFace(), None, None))
    for clip in identity.CHAMP_ANCHORS:
        for index in range(8):
            write_image(tmp_path / "frames" / clip / "rgb" / f"{index:06d}.png", np.zeros((40, 40, 3), np.uint8))
    result = identity.build_identity_audit([], champ_root=tmp_path)
    assert not result["audit_complete"]
    assert result["anchor_evidence"]["status"] == "no_identity_coverage"
    assert result["anchor_evidence"]["clips_with_embeddings"] == 0
    assert result["operational_complete"]
    assert not result["identity_coverage_complete"]
    assert result["source_split_freeze_still_applicable"]
    assert result["errors"] == []
    assert len(result["coverage_limitations"]) == 10
    for clip in result["anchor_evidence"]["clips"]:
        assert clip["status"] == "identity_not_evaluable"
        assert clip["sampled_frames"] == clip["available_pngs"] == 8
        assert clip["all_frames_examined"]
        assert clip["technical_failure_frames"] == 0
        assert clip["samples"][0]["failure_kind"] == "identity_coverage"
        assert clip["samples"][0]["detected_faces"] == 0


def test_missing_embedding_uses_native_cached_five_landmarks_without_detect(identity, tmp_path, monkeypatch):
    class MustNotDetect:
        def detect(self, *args, **kwargs):
            pytest.fail("已有原生5点时不应再次SCRFD")

    class FakeArc:
        def get_feat(self, aligned):
            return np.array([[1., 0.]])

    seen = []

    def align(image, landmark):
        seen.append(landmark.tolist())
        return image

    monkeypatch.setattr(identity, "_load_anchor_models", lambda threads: (MustNotDetect(), FakeArc(), align))
    landmarks = [[10, 10], [30, 10], [20, 20], [13, 28], [27, 28]]
    path = write_image(tmp_path / "selected.png", np.full((40, 40, 3), 90, np.uint8))
    frame = {"clip_id": "A", "frame_id": "a", "rgb_path": path, "face_landmarks5": landmarks}
    result = identity.build_identity_audit([frame], champ_root=tmp_path)
    assert seen == [landmarks]
    assert "face_embedding" not in frame
    evidence = result["frame_embedding_evidence"]
    assert evidence["computed_embeddings"] == 1
    assert evidence["samples"][0]["method"] == "cached_native_landmarks5_arcface"


def test_frame_embedding_failure_blocks_complete_audit(identity, tmp_path, monkeypatch):
    monkeypatch.setattr(identity, "_load_anchor_models", lambda threads: (None, None, None))
    result = identity.build_identity_audit([{"clip_id": "A", "frame_id": "a", "rgb_path": str(tmp_path / "absent.png")}], champ_root=tmp_path)
    assert not result["audit_complete"]
    assert result["frame_embedding_evidence"]["failed_embeddings"] == 1
    assert result["frame_embedding_evidence"]["samples"][0]["reason"] == "png_not_found"


def test_model_runtime_failures_are_recorded_per_frame_instead_of_aborting(identity, tmp_path, monkeypatch):
    class InferenceFailure(Exception):
        pass

    class BrokenArc:
        def get_feat(self, image):
            raise InferenceFailure("CPU inference failed")

    class BrokenScrfd:
        def detect(self, image, max_num=0):
            raise InferenceFailure("SCRFD inference failed")

    monkeypatch.setattr(identity, "_load_anchor_models", lambda threads: (BrokenScrfd(), BrokenArc(), lambda image, landmark: image))
    path = write_image(tmp_path / "selected.png", np.full((40, 40, 3), 90, np.uint8))
    write_image(tmp_path / "frames" / "000000" / "rgb" / "0.png", np.full((40, 40, 3), 90, np.uint8))
    frame = {"clip_id": "A", "frame_id": "a", "rgb_path": path,
             "face_landmarks5": [[10, 10], [30, 10], [20, 20], [13, 28], [27, 28]]}
    result = identity.build_identity_audit([frame], champ_root=tmp_path)
    assert not result["audit_complete"]
    assert result["frame_embedding_evidence"]["failed_embeddings"] == 1
    assert result["frame_embedding_evidence"]["samples"][0]["reason"] == "CPU inference failed"
    assert result["anchor_evidence"]["clips"][0]["samples"][0]["reason"] == "SCRFD inference failed"
    assert result["anchor_evidence"]["clips"][0]["samples"][0]["failure_kind"] == "technical_error"
    assert not result["operational_complete"]


def test_progressive_anchor_search_finds_face_missed_by_initial_uniform_five(identity, tmp_path, monkeypatch):
    class HiddenFace:
        def detect(self, image, max_num=0):
            # 8 张图的第一轮均匀 5 张索引为 0/2/4/5/7；唯一可用脸在 1。
            score = .9 if image[0, 0, 0] == 1 else .6
            return np.array([[0, 0, 20, 20, score]]), np.zeros((1, 5, 2))

    class FakeArc:
        def get_feat(self, image):
            return np.array([[1., 0.]])

    monkeypatch.setattr(identity, "_load_anchor_models", lambda threads: (HiddenFace(), FakeArc(), lambda image, landmark: image))
    for clip in identity.CHAMP_ANCHORS:
        for index in range(8):
            write_image(tmp_path / "frames" / clip / "rgb" / f"{index:06d}.png", np.full((40, 40, 3), index, np.uint8))
    result = identity.build_identity_audit([], champ_root=tmp_path)
    assert result["audit_complete"]
    assert result["identity_coverage_complete"]
    for clip in result["anchor_evidence"]["clips"]:
        assert clip["sampled_frames"] == 8
        assert clip["successful_embeddings"] == 1
        assert clip["all_frames_examined"]
        assert len(clip["search_rounds"]) == 2
        assert any(sample["frame_id"].endswith(":000001") and sample["status"] == "ok" for sample in clip["samples"])


def test_progressive_anchor_search_stops_at_five_successes(identity, tmp_path, monkeypatch):
    class OneFace:
        def detect(self, image, max_num=0):
            return np.array([[0, 0, 20, 20, .9]]), np.zeros((1, 5, 2))

    class FakeArc:
        def get_feat(self, image):
            return np.array([[1., 0.]])

    monkeypatch.setattr(identity, "_load_anchor_models", lambda threads: (OneFace(), FakeArc(), lambda image, landmark: image))
    for clip in identity.CHAMP_ANCHORS:
        for index in range(20):
            write_image(tmp_path / "frames" / clip / "rgb" / f"{index:06d}.png", np.full((40, 40, 3), index, np.uint8))
    result = identity.build_identity_audit([], champ_root=tmp_path)
    assert result["audit_complete"]
    for clip in result["anchor_evidence"]["clips"]:
        assert clip["sampled_frames"] == clip["successful_embeddings"] == 5
        assert not clip["all_frames_examined"]
        assert len(clip["search_rounds"]) == 1
