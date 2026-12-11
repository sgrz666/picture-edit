from importlib.util import find_spec
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import sha256_bytes


_HW = (32, 64)
_LEFT_BOX = [3, 4, 20, 28]
_RIGHT_BOX = [39, 4, 56, 28]
_LEFT_POINTS = [(5, 5), (6, 9), (8, 23), (10, 13), (13, 19)]
_RIGHT_POINTS = [(x + 36, y) for x, y in _LEFT_POINTS]


def _person(box, joints):
    points = [[0, 0] for _ in range(134)]
    scores = [0.0] * 134
    for i, (x, y) in enumerate(joints):
        points[i], scores[i] = [x, y], 0.30
    return {"points": points, "scores": scores, "box_xyxy": box}


def _rectangle(box, hw=_HW):
    mask = np.zeros(hw, dtype=bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return mask


def test_pure_selector_matches_reversed_masks_to_distinct_sdpose_people():
    assert find_spec("src.pose_control.qwen21_semantic_rl.source_foreground") is not None
    from src.pose_control.qwen21_semantic_rl.source_foreground import _select_foreground

    poses = [_person(_LEFT_BOX, _LEFT_POINTS), _person(_RIGHT_BOX, _RIGHT_POINTS)]
    left, right = _rectangle(_LEFT_BOX), _rectangle(_RIGHT_BOX)
    mask, evidence = _select_foreground(poses, np.array([_RIGHT_BOX, _LEFT_BOX]), np.stack([right, left]), hw=_HW)

    assert mask.dtype == bool and np.array_equal(mask, left | right)
    assert evidence["status"] == "ok" and evidence["reason"] is None
    assert evidence["matched_person_count"] == evidence["detected_person_count"] == 2
    assert [actor["segmentation_index"] for actor in evidence["actors"]] == [1, 0]
    assert all(actor["joint_coverage"] == 1.0 for actor in evidence["actors"])
    assert evidence["foreground_sha256"] == sha256_bytes(mask.tobytes())
    assert evidence["foreground_pixels"] == int(mask.sum())


def test_body_joint_visibility_excludes_low_confidence_nonfinite_and_off_canvas():
    from src.pose_control.qwen21_semantic_rl.source_foreground import _select_foreground

    person = _person(_LEFT_BOX, _LEFT_POINTS + [(0, 0), (64, 6), (np.nan, 7), (5, 6)])
    person["scores"][5] = 0.29
    person["scores"][8] = np.nan
    mask, evidence = _select_foreground([person], np.array([_LEFT_BOX]), _rectangle(_LEFT_BOX)[None], hw=_HW)
    assert mask is not None
    assert evidence["actors"][0]["valid_joint_count"] == 5
    assert evidence["actors"][0]["joint_coverage"] == 1


@pytest.mark.parametrize(("quality_hits", "expected_ok"), [(6, False), (7, True)])
def test_joint_coverage_gate_is_independent_of_box_iou(quality_hits, expected_ok):
    from src.pose_control.qwen21_semantic_rl.source_foreground import _select_foreground

    joints = [(x, 10) for x in range(5, 15)]
    candidate = np.zeros(_HW, dtype=np.uint8)
    candidate[10, 5:5 + quality_hits] = 1
    mask, evidence = _select_foreground([_person(_LEFT_BOX, joints)], np.array([_LEFT_BOX]), candidate[None], hw=_HW)
    assert (mask is not None) is expected_ok
    assert evidence["reason"] == (None if expected_ok else "actor_joint_coverage_insufficient")
    assert evidence["actors"][0]["candidates"][0]["joint_coverage"] == quality_hits / len(joints)


def test_box_iou_gate_does_not_allow_unrelated_detection_with_large_mask():
    from src.pose_control.qwen21_semantic_rl.source_foreground import _select_foreground

    mask, evidence = _select_foreground([_person(_LEFT_BOX, _LEFT_POINTS)], np.array([_RIGHT_BOX]),
                                        np.ones((1, *_HW), bool), hw=_HW)
    assert mask is None
    assert evidence["reason"] == "actor_box_mismatch"
    assert evidence["matched_person_count"] == 0


def test_count_requires_exact_known_actors_and_no_partial_union():
    from src.pose_control.qwen21_semantic_rl.source_foreground import _select_foreground

    left, right = _person(_LEFT_BOX, _LEFT_POINTS), _person(_RIGHT_BOX, _RIGHT_POINTS)
    boxes = np.array([_LEFT_BOX, _RIGHT_BOX])
    full, empty = _rectangle(_LEFT_BOX), np.zeros(_HW, dtype=bool)
    mask, evidence = _select_foreground([left], boxes, np.stack([full, empty]), hw=_HW)
    assert mask is None and evidence["reason"] == "person_count_mismatch"

    mask, evidence = _select_foreground([left, right], boxes, np.stack([full, empty]), hw=_HW)
    assert mask is None and evidence["matched_person_count"] == 1
    assert evidence["foreground_sha256"] is None


def test_mask_canvas_and_range_are_checked_without_resizing():
    from src.pose_control.qwen21_semantic_rl.source_foreground import _select_foreground

    people = [_person(_LEFT_BOX, _LEFT_POINTS)]
    for candidate in (
        np.ones((1, 16, 32), dtype=bool),
        np.full((1, *_HW), np.nan),
        np.full((1, *_HW), 255, dtype=np.uint8),
    ):
        mask, evidence = _select_foreground(people, np.array([_LEFT_BOX]), candidate, hw=_HW)
        assert mask is None and evidence["reason"] == "person_mask_layout_invalid"


@pytest.fixture
def _fixture_model(monkeypatch, tmp_path):
    weights = tmp_path / "fixture.pt"
    payload = b"frozen fixture weights"
    weights.write_bytes(payload)
    checks = SimpleNamespace(loads=[], calls=[], classes=[0.0], hw=_HW, result_count=1, has_masks=True)

    class Model:
        task = "segment"

        def __init__(self, path, *, task, verbose):
            checks.loads.append((path, task, verbose))
            self.model = torch.nn.Linear(1, 1)
            checks.runtime = self

        def predict(self, image, **kwargs):
            checks.calls.append((image.copy(), kwargs, torch.is_inference_mode_enabled()))
            assert not self.model.training
            assert all(not parameter.requires_grad for parameter in self.model.parameters())
            return [
                SimpleNamespace(
                    orig_shape=checks.hw,
                    boxes=SimpleNamespace(xyxy=torch.tensor([_LEFT_BOX]), cls=torch.tensor(checks.classes)),
                    masks=SimpleNamespace(data=torch.from_numpy(_rectangle(_LEFT_BOX)[None]))
                    if checks.has_masks else None,
                )
            ] * checks.result_count

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Model, __version__="fixture-version"))
    return weights, sha256_bytes(payload), checks


def test_segmenter_verifies_weights_runs_person_only_bgr_inference_and_records_model(_fixture_model):
    from src.pose_control.qwen21_semantic_rl.source_foreground import PersonForegroundSegmenter

    weights, digest, checks = _fixture_model
    segmenter = PersonForegroundSegmenter(weights, digest, device="cpu")
    rgb = Image.new("RGB", (_HW[1], _HW[0]), (18, 43, 189))
    mask, evidence = segmenter.segment(rgb, [_person(_LEFT_BOX, _LEFT_POINTS)])
    assert checks.loads == [(str(weights.resolve()), "segment", False)]
    pixels, options, inference_mode = checks.calls[0]
    assert tuple(pixels[0, 0]) == (189, 43, 18) and inference_mode
    assert options["classes"] == [0] and options["retina_masks"] is True
    assert options["conf"] == 0.25 and options["iou"] == 0.65 and options["device"] == "cpu"
    assert evidence["status"] == "ok" and mask.shape == _HW
    assert evidence["model_sha256"] == digest
    assert evidence["model_revision"] == f"yolo11x-seg@{digest}"
    assert evidence["ultralytics_version"] == "fixture-version"
    assert evidence["image_rgb_sha256"] == sha256_bytes(rgb.tobytes())
    json.dumps(evidence, allow_nan=False)


def test_missing_or_wrong_model_file_cannot_invoke_ultralytics(_fixture_model, tmp_path):
    from src.pose_control.qwen21_semantic_rl.source_foreground import PersonForegroundSegmenter

    weights, digest, checks = _fixture_model
    with pytest.raises(FileNotFoundError):
        PersonForegroundSegmenter(tmp_path / "not-downloaded.pt", digest)
    with pytest.raises(ValueError, match="SHA256"):
        PersonForegroundSegmenter(weights, "0" * 64)
    assert not checks.loads


def test_selection_failures_are_reported_without_using_wrong_canvas_or_nonperson_masks(_fixture_model):
    from src.pose_control.qwen21_semantic_rl.source_foreground import PersonForegroundSegmenter

    weights, digest, checks = _fixture_model
    segmenter = PersonForegroundSegmenter(weights, digest)
    image = Image.new("RGB", (_HW[1], _HW[0]))
    mask, evidence = segmenter.segment(image, [])
    assert mask is None and evidence["reason"] == "sdpose_actor_count"
    assert not checks.calls
    people = [_person(_LEFT_BOX, _LEFT_POINTS)]
    checks.hw = (_HW[1], _HW[0])
    mask, evidence = segmenter.segment(image, people)
    assert mask is None and evidence["reason"] == "result_canvas_mismatch"
    checks.hw = _HW
    checks.classes = [16.0]
    mask, evidence = segmenter.segment(image, people)
    assert mask is None and evidence["reason"] == "non_person_segmentation"
    checks.classes = [0.0]
    checks.has_masks = False
    mask, evidence = segmenter.segment(image, people)
    assert mask is None and evidence["reason"] == "person_masks_missing"
