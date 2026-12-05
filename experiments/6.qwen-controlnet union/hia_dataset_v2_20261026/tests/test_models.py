"""V2 模型契约；本地仅使用数值 fixture，不加载任何模型。"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


MODULE = Path(__file__).resolve().parents[1] / "scripts" / "v2_models.py"


def load_models():
    assert MODULE.is_file(), "v2_models.py has not been implemented"
    spec = importlib.util.spec_from_file_location("v2_models_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_map134_matches_v1_body_foot_face_and_hand_layout_without_clipping_raw_scores():
    models = load_models()
    points = np.arange(266, dtype=float).reshape(133, 2)
    scores = np.arange(133, dtype=float) / 20
    candidate, confidence = models.map134(points, scores)
    assert candidate.shape == (134, 2)
    assert confidence.shape == (134,)
    np.testing.assert_equal(candidate[0], points[0])
    np.testing.assert_equal(candidate[1], (points[5] + points[6]) / 2)
    assert confidence[1] == 0
    np.testing.assert_equal(candidate[2], points[6])
    np.testing.assert_equal(candidate[10], points[16])
    np.testing.assert_equal(candidate[18:24], points[17:23])
    np.testing.assert_equal(candidate[24:92], points[23:91])
    np.testing.assert_equal(candidate[92:113], points[91:112])
    np.testing.assert_equal(candidate[113:134], points[112:133])
    np.testing.assert_equal(confidence[24:92], scores[23:91])
    assert confidence[-1] > 1


def test_map134_accepts_single_person_batch_and_derives_neck_from_both_shoulders():
    models = load_models()
    points = np.zeros((1, 133, 2), dtype=float)
    points[0, 5] = [-3, 10]
    points[0, 6] = [7, 20]
    scores = np.full((1, 133), .7)
    candidate, confidence = models.map134(points, scores)
    np.testing.assert_equal(candidate[1], [2, 15])
    assert candidate[5, 0] == -3
    assert confidence[1] == 1


@pytest.mark.parametrize("points,scores", [
    (np.zeros((134, 2)), np.ones(134)),
    (np.zeros((2, 133, 2)), np.ones((2, 133))),
    (np.zeros((133, 3)), np.ones(133)),
    (np.zeros((133, 2)), np.ones(132)),
    (np.full((133, 2), np.nan), np.ones(133)),
])
def test_map134_rejects_wrong_shape_or_nonfinite_output(points, scores):
    with pytest.raises(ValueError):
        load_models().map134(points, scores)


def test_primary_person_is_largest_and_all_detected_boxes_are_preserved():
    models = load_models()
    boxes = [[0, 0, 5, 5], [10, 10, 20, 20], [30, 0, 32, 5]]
    result = models.select_primary(boxes)
    assert result["n_persons"] == 3
    assert result["person_boxes"] == boxes
    assert result["primary_index"] == 1
    assert result["primary_box"] == boxes[1]
    assert result["primary_area_share"] == 100 / 135
    assert result["second_to_primary_ratio"] == .25


def test_primary_person_empty_and_single_cases():
    models = load_models()
    empty = models.select_primary([])
    assert empty["n_persons"] == 0
    assert empty["primary_index"] is empty["primary_box"] is None
    assert empty["detector_found"] is False
    assert empty["primary_area_share"] == empty["second_to_primary_ratio"] == 0
    one = models.select_primary([[0, 0, 10, 10]])
    assert one["primary_area_share"] == 1
    assert one["second_to_primary_ratio"] == 0


def test_face_selection_counts_only_primary_person_faces_and_uses_area_then_score():
    models = load_models()
    boxes = [[1, 1, 5, 5, .8], [2, 2, 8, 8, .7], [21, 21, 29, 29, .99]]
    landmarks = np.arange(30, dtype=float).reshape(3, 5, 2)
    result = models.select_face(boxes, landmarks, [0, 0, 10, 10])
    assert result["face_total_detections"] == 3
    assert result["face_candidate_count"] == 2
    assert result["face_unique"] is False
    assert result["face"]["bbox_xyxy"] == [2, 2, 8, 8]
    assert result["face"]["score"] == .7
    assert result["face"]["landmarks5"] == landmarks[1].tolist()


def test_face_threshold_is_point_six_and_empty_result_is_explicit():
    models = load_models()
    boxes = [[1, 1, 5, 5, .59]]
    result = models.select_face(boxes, np.zeros((1, 5, 2)), [0, 0, 10, 10])
    assert result["face"] is None
    assert result["face_candidate_count"] == 0
    assert result["face_unique"] is False


def test_cuda_options_limit_each_session_and_avoid_exhaustive_convolution_search():
    options = load_models().cuda_options(2)
    assert int(options["gpu_mem_limit"]) == 2 * 1024 ** 3
    assert options["cudnn_conv_algo_search"] == "HEURISTIC"
    assert str(options["cudnn_conv_use_max_workspace"]) == "0"


def test_cuda_provider_guard_rejects_silent_cpu_fallback_but_allows_explicit_cpu():
    models = load_models()
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDA.*CPU"):
        models.require_provider(session, "cuda", "pose")
    assert models.require_provider(session, "cpu", "pose") == ["CPUExecutionProvider"]


def fake_runner(models, boxes):
    runner = object.__new__(models.ModelRunner)
    runner.provider = "cpu"
    runner.person_session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    runner.pose_session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    runner.timings = {"init_sec": 0, "frames": 0, "total_infer_sec": 0}
    runner.inference_detector = lambda session, image: np.asarray(boxes, dtype=float)
    calls = []

    def pose(session, selected, image):
        calls.append(np.asarray(selected).tolist())
        return np.zeros((1, 133, 2)), np.full((1, 133), .8)

    runner.inference_pose = pose
    runner.face_detector = SimpleNamespace(
        detect=lambda image, max_num: (np.zeros((0, 5)), None),
        session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
    )
    return runner, calls


def test_infer_zero_people_does_not_run_pose_on_whole_image():
    models = load_models()
    runner, calls = fake_runner(models, [])
    result = runner.infer(np.zeros((100, 100, 3), dtype=np.uint8))
    assert result["n_persons"] == 0
    assert result["face"] is None
    assert result["primary_box"] is None
    assert result["detector_found"] is False
    assert calls == []
    assert len(result["candidate"]) == len(result["confidence"]) == 134
    assert runner.timings["frames"] == 1
    json.dumps(result, allow_nan=False)


def test_infer_runs_pose_only_for_largest_person_and_keeps_original_count():
    models = load_models()
    boxes = [[0, 0, 20, 20], [0, 0, 90, 90]]
    runner, calls = fake_runner(models, boxes)
    result = runner.infer(np.zeros((100, 100, 3), dtype=np.uint8))
    assert result["n_persons"] == 2
    assert result["primary_index"] == 1
    assert result["primary_image_area_share"] == .81
    assert result["person_boxes"] == boxes
    assert calls == [[boxes[1]]]
    assert result["confidence"][0] == .8
    assert result["confidence"][1] == 1
    assert result["timings"]["total_sec"] >= 0
    json.dumps(result, allow_nan=False)
