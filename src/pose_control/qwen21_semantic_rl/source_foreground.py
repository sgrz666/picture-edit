"""Frozen person segmentation bound to existing SDPose actors."""
from __future__ import annotations

from hashlib import file_digest
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image
import torch

from src.evaluation.sdpose import DEFAULT_SCORE_THRESHOLD
from src.pose_control.qwen21_full.native_rl.rewards import _assign, _iou

from .config import sha256_bytes
from .study_pose import _read_people


_MODEL = "yolo11x-seg"
_DETECT_CONFIDENCE = 0.25
_NMS_IOU = 0.65
_IMAGE_SIZE = 640
_MIN_ACTOR_IOU = 0.10
_MIN_JOINT_COVERAGE = 0.65


def _record(people_count: int, hw: tuple[int, int]) -> dict:
    return {
        "canvas_hw": list(hw), "expected_person_count": people_count, "detected_person_count": None,
        "matched_person_count": 0, "actors": [], "foreground_sha256": None, "foreground_pixels": None,
    }


def _unavailable(evidence: dict, reason: str) -> tuple[None, dict]:
    return None, {**evidence, "status": "unavailable", "reason": reason}


def _select_foreground(
    people: list[dict], boxes: np.ndarray, masks: np.ndarray, *, hw: tuple[int, int],
) -> tuple[np.ndarray | None, dict]:
    """Require a complete one-to-one assignment using box and observed-joint evidence."""
    evidence = _record(len(people), hw)
    if len(people) not in (1, 2):
        return _unavailable(evidence, "sdpose_actor_count")
    actors = _read_people(people, hw)
    height, width = hw
    if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.dtype.kind not in "iuf" or not np.isfinite(boxes).all():
        return _unavailable(evidence, "person_box_layout_invalid")
    evidence["detected_person_count"] = len(boxes)
    if len(boxes) != len(actors):
        return _unavailable(evidence, "person_count_mismatch")
    boxes = np.clip(boxes, 0, [width, height, width, height])
    if not (boxes[:, 2:] > boxes[:, :2]).all():
        return _unavailable(evidence, "person_box_layout_invalid")
    if (masks.shape != (len(boxes), height, width) or masks.dtype.kind not in "buif"
            or not np.isfinite(masks).all() or (masks < 0).any() or (masks > 1).any()):
        return _unavailable(evidence, "person_mask_layout_invalid")
    masks = masks > 0.5
    overlap = np.zeros((len(actors), len(boxes)))
    coverage = np.zeros_like(overlap)
    joint_counts = np.zeros(len(actors), dtype=int)
    covered_counts = np.zeros_like(overlap, dtype=int)
    for slot, actor in enumerate(actors):
        overlap[slot] = [_iou(actor.box, box) for box in boxes]
        points = actor.wholebody[actor.wholebody_valid]
        joint_counts[slot] = len(points)
        if len(points):
            # As in the existing SAM coverage check, sample at the nearest in-frame pixel.
            x, y = np.clip(np.rint(points).astype(int), 0, [width - 1, height - 1]).T
            covered_counts[slot] = masks[:, y, x].sum(axis=1)
            coverage[slot] = covered_counts[slot] / len(points)
    allowed = (overlap >= _MIN_ACTOR_IOU) & (coverage >= _MIN_JOINT_COVERAGE)
    assignment = _assign(np.where(allowed, overlap, -1.0), _MIN_ACTOR_IOU)
    evidence["matched_person_count"] = sum(index is not None for index in assignment)
    reasons = []
    for slot, index in enumerate(assignment):
        candidates = [
            {"segmentation_index": j, "box_iou": float(overlap[slot, j]),
             "joint_coverage": float(coverage[slot, j]), "covered_joint_count": int(covered_counts[slot, j])}
            for j in range(len(boxes))
        ]
        bound = {"sdpose_index": slot, "segmentation_index": index, "valid_joint_count": int(joint_counts[slot]),
                 "candidates": candidates}
        if index is not None:
            bound.update(candidates[index], status="ok", reason=None)
        else:
            if not joint_counts[slot]:
                reason = "sdpose_joints_unavailable"
            elif not (overlap[slot] >= _MIN_ACTOR_IOU).any():
                reason = "actor_box_mismatch"
            elif not allowed[slot].any():
                reason = "actor_joint_coverage_insufficient"
            else:
                reason = "actor_assignment_conflict"
            bound.update(status="unavailable", reason=reason, box_iou=None, joint_coverage=None, covered_joint_count=None)
            reasons.append(reason)
        evidence["actors"].append(bound)
    if reasons:
        return _unavailable(evidence, reasons[0])
    foreground = np.logical_or.reduce(masks[list(assignment)], axis=0)
    evidence.update(
        status="ok", reason=None, foreground_sha256=sha256_bytes(foreground.tobytes()),
        foreground_pixels=int(foreground.sum()),
    )
    return foreground, evidence


class PersonForegroundSegmenter:
    """Load a SHA-verified local YOLO11x-seg and produce native-canvas actor masks."""

    def __init__(self, model_path: Path, expected_sha256: str, *, device: str = "cpu"):
        if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
            raise ValueError("A pinned local segmentation model SHA256 is required")
        path = Path(model_path).resolve(strict=True)
        if not path.is_file() or path.suffix.lower() != ".pt":
            raise ValueError("Segmentation requires a local .pt checkpoint file")
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("Frozen foreground segmentation model SHA256 differs")
        import ultralytics

        self._model = ultralytics.YOLO(str(path), task="segment", verbose=False)
        if self._model.task != "segment":
            raise ValueError("The pinned checkpoint does not contain a person segmentation model")
        self._model.model.eval().requires_grad_(False)
        self._device = device
        self._identity = {
            "schema": "semantic_rl_source_foreground_v1",
            "model": _MODEL, "model_path": str(path), "model_sha256": digest,
            "model_revision": f"{_MODEL}@{digest}",
            "ultralytics_version": str(ultralytics.__version__), "opencv_version": str(cv2.__version__),
            "device": device, "imgsz": _IMAGE_SIZE, "class_id": 0,
            "detection_confidence": _DETECT_CONFIDENCE, "nms_iou": _NMS_IOU, "retina_masks": True,
            "pose_backend": "sdpose", "pose_slot_order": "geometry",
            "joint_confidence_threshold": DEFAULT_SCORE_THRESHOLD,
            "min_actor_box_iou": _MIN_ACTOR_IOU, "min_joint_coverage": _MIN_JOINT_COVERAGE,
        }

    @torch.inference_mode()
    def segment(self, image: Image.Image, people: list[dict]) -> tuple[np.ndarray | None, dict]:
        if not isinstance(image, Image.Image) or min(image.size) < 1:
            raise ValueError("Person segmentation requires a nonempty PIL image canvas")
        if not isinstance(people, list):
            raise ValueError("Person segmentation requires an SDPose people list")
        hw = image.height, image.width
        rgb = np.asarray(image.convert("RGB"))
        evidence = {
            **self._identity, **_record(len(people), hw), "image_rgb_sha256": sha256_bytes(rgb.tobytes()),
        }
        if len(people) not in (1, 2):
            return _unavailable(evidence, "sdpose_actor_count")
        results = self._model.predict(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), classes=[0], conf=_DETECT_CONFIDENCE, iou=_NMS_IOU,
            imgsz=_IMAGE_SIZE, retina_masks=True, device=self._device, save=False, verbose=False,
        )
        if len(results) != 1:
            return _unavailable(evidence, "unexpected_segmentation_result_count")
        result = results[0]
        if tuple(result.orig_shape) != hw:
            return _unavailable(evidence, "result_canvas_mismatch")
        if result.boxes is None:
            return _unavailable({**evidence, "detected_person_count": 0}, "person_count_mismatch")
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy()
        evidence["detected_person_count"] = len(boxes)
        if classes.shape != (len(boxes),) or not (classes == 0).all():
            return _unavailable(evidence, "non_person_segmentation")
        if len(boxes) != len(people):
            return _unavailable(evidence, "person_count_mismatch")
        if result.masks is None:
            return _unavailable(evidence, "person_masks_missing")
        masks = result.masks.data.detach().cpu().numpy()
        foreground, selected = _select_foreground(people, boxes, masks, hw=hw)
        return foreground, {**evidence, **selected}
