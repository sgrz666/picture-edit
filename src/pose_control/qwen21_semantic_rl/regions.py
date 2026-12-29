"""Project verified semantic regions onto Qwen-Image-2.1 target tokens."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

from .config import RegionConfigSpec
from .judge.schema import ANATOMY_ERRORS, RegionSpec, validate_box


_TOKEN_PX = 16
_NEGATIVE = (37, 81, 177)
_POSITIVE = (192, 62, 39)
_NEUTRAL = (232, 234, 238)
_Box = tuple[float, float, float, float]
RESERVATION_POLICIES = ("legacy", "pre_eligibility_union_v1")
PRE_ELIGIBILITY_RESERVATION_POLICY = "pre_eligibility_union_v1"
_LOCAL_RESERVATION_PARTS = ("left_hand", "right_hand", "face", "interaction")
_MAX_LOCAL_BOX_BODY_RATIO = 0.75
_MAX_LOCAL_BOX_CANVAS_RATIO = 0.75


@dataclass(frozen=True)
class SpatialCredit:
    region_ids: tuple[str, ...]
    scores: torch.Tensor
    masks: torch.Tensor
    reasons: dict[str, str]
    # Soft [R, H, W] region support on the RGB canvas before token pooling.
    pixels: np.ndarray | None = None
    # Independent pre-eligibility candidate geometry reservation [R, T] in {0, 1}.
    # Restricts joint global loss only; never activates local loss, weights, or penalties.
    reserved_masks: torch.Tensor | None = None
    reservation_states: dict[str, str] | None = None


def _token_grid(hw: tuple[int, int]) -> tuple[int, int]:
    if len(hw) != 2 or any(type(side) is not int or side <= 0 or side % _TOKEN_PX for side in hw):
        raise ValueError("RGB canvas dimensions must be positive multiples of 16 pixels")
    return hw[0] // _TOKEN_PX, hw[1] // _TOKEN_PX


def _validate_config(cfg: RegionConfigSpec) -> None:
    ranges = {
        "min_confidence": (0, 1),
        "bbox_iou_threshold": (0, 1),
        "bbox_prior_expand": (1, math.inf),
        "dilate": (0, math.inf),
        "soft_sigma_px": (0, math.inf),
    }
    for name, (low, high) in ranges.items():
        value = getattr(cfg, name)
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"Invalid spatial configuration value for {name}")


def _expand(box: _Box, scale: float) -> _Box:
    x1, y1, x2, y2 = box
    dx = (x2 - x1) * (scale - 1) * 0.5
    dy = (y2 - y1) * (scale - 1) * 0.5
    return max(0, x1 - dx), max(0, y1 - dy), min(1000, x2 + dx), min(1000, y2 + dy)


def _intersection(a: _Box, b: _Box) -> _Box | None:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def _area(box: _Box | None) -> float:
    return 0.0 if box is None else (box[2] - box[0]) * (box[3] - box[1])


def _iou(a: _Box, b: _Box) -> float:
    intersection = _area(_intersection(a, b))
    return intersection / (_area(a) + _area(b) - intersection)


def _within_center(box: _Box, bounds: _Box) -> bool:
    x, y = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
    return bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]


def _pixel_window(box: _Box, hw: tuple[int, int]) -> tuple[int, int, int, int]:
    height, width = hw
    return (
        math.floor(box[0] / 1000 * width), math.floor(box[1] / 1000 * height),
        math.ceil(box[2] / 1000 * width), math.ceil(box[3] / 1000 * height),
    )


def _add_box_mask(pixels: np.ndarray, box: _Box, bounds: _Box, cfg: RegionConfigSpec) -> None:
    # A 15% expansion per side gives the credit context around a tight region.
    # Both its core and its three-sigma halo are clipped to the expanded SDPose prior.
    expanded = _intersection(_expand(box, 1 + 2 * cfg.dilate), bounds)
    if expanded is None:
        raise ValueError("Spatial region must overlap its prior")
    x1, y1, x2, y2 = _pixel_window(expanded, pixels.shape)
    if cfg.soft_sigma_px == 0:
        pixels[y1:y2, x1:x2] = 1
        return
    bx1, by1, bx2, by2 = _pixel_window(bounds, pixels.shape)
    x, y = np.arange(bx1, bx2), np.arange(by1, by2)
    dx = np.maximum(np.maximum(x1 - x, x - (x2 - 1)), 0)
    dy = np.maximum(np.maximum(y1 - y, y - (y2 - 1)), 0)
    squared_radius = dx[None, :] ** 2 + dy[:, None] ** 2
    sigma = cfg.soft_sigma_px
    # Keep a unit-valued rectangle and soften only its exterior.
    radius = np.sqrt(squared_radius) / sigma
    pixels[by1:by2, bx1:bx2] = np.exp(-0.5 * radius ** 2) * (radius <= 3.0)


def _background_mask(support: np.ndarray | None, hw: tuple[int, int]) -> np.ndarray | None:
    if support is None:
        return None
    if (not isinstance(support, np.ndarray) or support.shape != hw or support.dtype.kind not in "buif"
            or not np.isfinite(support).all() or (support < 0).any() or (support > 1).any()):
        raise ValueError("Source A background support must be a finite [H,W] array in [0,1]")
    return support if support.any() else None


def _normalized_score(row: dict, *, missing: bool) -> float:
    score = row["score"]
    if type(score) is not int or not 0 <= score <= 4:
        raise ValueError("Spatial credit requires a validated integer score in [0,4]")
    if missing:
        if score > 1 or row.get("error_type") != "missing_abnormal":
            raise ValueError("Missing abnormal requires a severe validated score")
        return score / 4
    value = row.get("score_value")
    if value is None:
        return score / 4
    if type(value) not in (int, float) or not 0 <= value <= 4:
        raise ValueError("A grounded judge score must be finite in [0,4]")
    return value / 4


def body_defect_region(ref, box, errors, *, pixels, cfg):
    """A clean example is a reference score only. Penalize the localized defect, never its whole person."""
    if not ANATOMY_ERRORS.intersection(errors):
        if (set(errors) - {"none"} or not ref.get("matched") or not ref.get("detectable")
                or ref.get("bbox_1000") is None):
            return math.nan, "anatomy_unassessable"
        return 1.0, "anatomy_control"
    prior = ref.get("bbox_1000")
    if not ref.get("matched") or not ref.get("detectable") or prior is None or box is None:
        return math.nan, "defect_unlocalized"
    validate_box(box)
    validate_box(prior)
    # A large person box is not evidence for where a defect occurred.
    if _area(box) >= 0.75 * _area(prior) or not _intersection(box, _expand(prior, cfg.bbox_prior_expand)):
        return math.nan, "defect_box_unverified"
    _add_box_mask(pixels, box, _expand(box, cfg.bbox_prior_expand), cfg)
    return 0.0, "localized_body_defect"


def _visibility_state(spec, ref, row, cfg):
    """Keep detection coverage separate from anatomical evidence."""
    if not spec.expected_visible or spec.bbox is None:
        return "target_unavailable"
    if row is None:
        return "judge_region_missing"
    if row["visibility"] == "occluded_normal":
        return "occluded_normal"
    if row["confidence"] < cfg.min_confidence:
        return "low_confidence"
    if row["visibility"] == "missing_abnormal" or row.get("error_type") == "missing_hand":
        return "missing_abnormal"
    if not row["evaluable"]:
        return "unassessable_" + row["visibility"]
    if not (ref.get("matched") and ref.get("detectable") and ref.get("bbox_1000") is not None):
        return "detector_miss"
    return "detected"


def review_visibility(group_dir: Path, labels: Path) -> dict:
    """Validate an independent review against the immutable rollout canvas. Never relabel a training batch."""
    import json
    from collections import Counter
    from .config import sha256_bytes, sha256_json
    from .output_image import rollout_canvas_asset

    pending = json.loads((group_dir / "visibility_review.json").read_bytes())["pending"]
    credit = json.loads((group_dir / "credit.json").read_bytes())
    if credit["visibility_review_sha256"] != sha256_json(pending):
        raise ValueError("Changed review queue")
    expected = {(item["candidate"], item["region"]): item for item in pending}
    payload = labels.read_bytes()
    answers = json.loads(payload)
    counts = Counter()
    for row in answers:
        key = row["candidate"], row["region"]
        item = expected.pop(key, None)
        if (not item or row["image_sha256"] != item["image_sha256"] or not key[0].isdigit()
                or row["decision"] not in ("visible", "occluded_normal", "missing_abnormal", "insufficient_evidence")
                or not isinstance(row["evidence"], str) or not row["evidence"].strip()):
            raise ValueError("Unbound or invalid independent visibility review")
        folder = group_dir / key[0]
        record = json.loads((folder / "rollout.json").read_bytes())
        asset = rollout_canvas_asset(record)
        if (asset["sha256"] != row["image_sha256"] or record["policy_version"] != credit["policy_version"]
                or sha256_bytes((folder / asset["path"]).read_bytes()) != asset["sha256"]):
            raise ValueError("Changed review input")
        counts[row["decision"]] += 1
    if expected:
        raise ValueError("Incomplete independent review")
    return dict(group_id=credit["group_id"], policy_version=credit["policy_version"],
                labels_sha256=sha256_bytes(payload), counts=dict(counts), reviews=answers)


def _fill_region(
    spec: RegionSpec, ref: dict, row: dict | None, *, cfg: RegionConfigSpec,
    pixels: np.ndarray, background: np.ndarray | None,
    person_body_ref: dict | None = None,
) -> tuple[float, str]:
    if not spec.expected_visible:
        return math.nan, "target_unavailable"
    if row is None:
        return math.nan, "judge_region_missing"
    visibility = row["visibility"]
    clean_imputed = False
    if cfg.credit_protocol != "legacy":
        if row.get("bbox_imputed_from_anchor") and visibility != "missing_abnormal":
            clean_body = spec.body_part == "body" and cfg.credit_protocol == "localized_body" and row["error_type"] == "none"
            clean_roi = (
                spec.body_part in ("left_hand", "right_hand", "face", "interaction")
                and row["evaluable"] is True
                and visibility in ("visible", "partial")
                and row["error_type"] == "none"
                and row["score"] is not None
                and row["score"] >= 3
                and row["confidence"] >= cfg.min_confidence
            )
            if clean_roi:
                clean_imputed = True
            elif not clean_body:
                return math.nan, "judge_box_missing"
        if cfg.visibility_policy == "review" and spec.body_part in ("left_hand", "right_hand", "face"):
            state = _visibility_state(spec, ref, row, cfg)
            if state == "missing_abnormal":
                _add_box_mask(pixels, spec.bbox, _expand(spec.bbox, cfg.bbox_prior_expand), cfg)
                return 0.0, state
            if state != "detected":
                return math.nan, state
        if visibility == "occluded_normal":
            return math.nan, "occluded_normal"
        if spec.body_part == "background":
            return math.nan, "source_background_global_only"
        if spec.body_part == "body" and cfg.credit_protocol != "localized_body":
            return math.nan, "anatomy_gate_only"
        if row["confidence"] < cfg.min_confidence:
            return math.nan, "low_confidence"
        detected = ref.get("matched") and ref.get("detectable") and ref.get("bbox_1000") is not None
        if spec.body_part == "interaction" and (not detected or not row["evaluable"]):
            return math.nan, "no_contact_evidence"
        if spec.body_part in ("left_hand", "right_hand", "face") and spec.bbox is not None:
            if visibility == "missing_abnormal" or not detected or not row["evaluable"]:
                reason = ("missing_abnormal" if visibility == "missing_abnormal" else
                          "detector_miss" if not detected else "unassessable_" + visibility)
                box = ref["bbox_1000"] if detected and not row["evaluable"] else spec.bbox
                validate_box(box)
                _add_box_mask(pixels, box, _expand(box, cfg.bbox_prior_expand), cfg)
                return 0.0, reason
        if spec.body_part == "body" and row["evaluable"]:
            if row["error_type"] == "none" and row["score"] <= 1:
                return math.nan, "anatomy_unassessable"
            body_errors = [row["error_type"]]
            group_error = row.get("group_error_type")
            if group_error in ANATOMY_ERRORS and group_error not in body_errors:
                body_errors.append(group_error)
            body_box = None if row.get("bbox_imputed_from_anchor") else row["bbox"]
            return body_defect_region(ref, body_box, body_errors, pixels=pixels, cfg=cfg)
    if row["evaluable"] is not True or visibility not in ("visible", "partial", "missing_abnormal"):
        return math.nan, visibility
    if not cfg.min_confidence <= row["confidence"] <= 1:
        return math.nan, "low_confidence"
    missing = visibility == "missing_abnormal"
    score = _normalized_score(row, missing=missing)
    if spec.body_part == "background":
        if background is None:
            return math.nan, "source_a_support_unavailable"
        pixels[:] = background
        return score, "source_a_support"
    if missing:
        if spec.bbox is None:
            return math.nan, "target_prior_missing"
        _add_box_mask(pixels, spec.bbox, _expand(spec.bbox, cfg.bbox_prior_expand), cfg)
        return score, "missing_abnormal"

    prior = ref.get("bbox_1000")
    if prior is None or ref.get("detectable") is False:
        return math.nan, "candidate_prior_missing"
    validate_box(prior)
    bounds = _expand(prior, cfg.bbox_prior_expand)
    if clean_imputed:
        # Clean defect-free region with null judge bbox: bind strictly to candidate's own SDPose ROI.
        _add_box_mask(pixels, prior, bounds, cfg)
        return score, "candidate_prior_clean"
    judge = row["bbox"]
    validate_box(judge)
    if _iou(judge, prior) < cfg.bbox_iou_threshold and not _within_center(judge, bounds):
        # An extra hand by definition may appear outside the normal hand prior (e.g. on a thigh),
        # so allow a tight localized extra_hand box verified inside the same person's body prior.
        body_prior = (person_body_ref or {}).get("bbox_1000")
        if (
            cfg.credit_protocol != "legacy"
            and spec.body_part in ("left_hand", "right_hand")
            and row["error_type"] == "extra_hand"
            and not row.get("bbox_imputed_from_anchor")
            and row["score"] is not None
            and row["score"] <= 1
            and person_body_ref
            and person_body_ref.get("matched")
            and person_body_ref.get("detectable")
            and body_prior is not None
        ):
            validate_box(body_prior)
            body_bounds = _expand(body_prior, cfg.bbox_prior_expand)
            extra_box = _intersection(judge, body_bounds)
            if extra_box is not None and _area(judge) < 0.25 * _area(body_prior):
                _add_box_mask(pixels, extra_box, body_bounds, cfg)
                return score, "extra_hand_within_person"
        return math.nan, "bbox_outside_prior"
    box = _intersection(judge, bounds)
    if box is None:
        return math.nan, "bbox_outside_prior"
    _add_box_mask(pixels, box, bounds, cfg)
    return score, "candidate_geometry"


def severe_protection_tokens(
    anchors: tuple[RegionSpec, ...],
    references: dict,
    critique: dict | None,
    *,
    hw: tuple[int, int],
    cfg: RegionConfigSpec,
) -> torch.Tensor:
    """Return a [T] bool mask of localized severe-defect tokens shielded from positive credit.

    Works even in `separated` mode where `body` regions have zero regional mask (`anatomy_gate_only`),
    ensuring positive global advantage cannot reinforce amputated limbs or extra arms/hands without
    introducing uncalibrated negative body cost.
    """
    from .judge.strict import SEVERE

    grid = _token_grid(hw)
    num_tokens = math.prod(grid)
    if critique is None or not anchors:
        return torch.zeros(num_tokens, dtype=torch.bool, device="cpu")
    judged = {row["region_id"]: row for row in critique.get("regions", [])}
    pixels = np.zeros(hw, dtype=np.float32)
    any_marked = False
    for spec in anchors:
        row = judged.get(spec.region_id)
        if row is None or row.get("bbox") is None or row.get("bbox_imputed_from_anchor"):
            continue
        if row.get("confidence", 0.0) < cfg.min_confidence:
            continue
        is_severe = (
            row.get("error_type") in SEVERE
            or row.get("error_type") in ANATOMY_ERRORS
            or row.get("group_error_type") in ANATOMY_ERRORS
            or row.get("visibility") == "missing_abnormal"
            or (row.get("score") is not None and row["score"] <= 1)
        )
        if not is_severe:
            continue
        box = row["bbox"]
        validate_box(box)
        if spec.body_part == "body":
            ref = references.get(spec.region_id, {})
            prior = ref.get("bbox_1000")
            if not (ref.get("matched") and ref.get("detectable") and prior is not None):
                continue
            validate_box(prior)
            bounds = _expand(prior, cfg.bbox_prior_expand)
            # Never shield an entire person box; require a tight localized defect box.
            if _area(box) >= 0.75 * _area(prior) or _intersection(box, bounds) is None:
                continue
            clipped = _intersection(box, bounds)
            assert clipped is not None
            _add_box_mask(pixels, clipped, bounds, cfg)
            any_marked = True
        elif spec.body_part in ("left_hand", "right_hand", "face", "interaction"):
            ref = references.get(spec.region_id, {})
            prior = ref.get("bbox_1000")
            body_ref = references.get(f"{spec.person_id}:body", {})
            body_prior = body_ref.get("bbox_1000")
            target_bounds = None
            if prior is not None and ref.get("detectable") is not False:
                validate_box(prior)
                cand_bounds = _expand(prior, cfg.bbox_prior_expand)
                if _iou(box, prior) >= cfg.bbox_iou_threshold or _within_center(box, cand_bounds):
                    target_bounds = cand_bounds
            if (
                target_bounds is None
                and body_prior is not None
                and body_ref.get("matched")
                and body_ref.get("detectable")
            ):
                validate_box(body_prior)
                body_bounds = _expand(body_prior, cfg.bbox_prior_expand)
                if _area(box) < 0.25 * _area(body_prior) and _intersection(box, body_bounds) is not None:
                    target_bounds = body_bounds
            if target_bounds is not None:
                clipped = _intersection(box, target_bounds)
                if clipped is not None:
                    _add_box_mask(pixels, clipped, target_bounds, cfg)
                    any_marked = True
    if not any_marked:
        return torch.zeros(num_tokens, dtype=torch.bool, device="cpu")
    pooled = F.avg_pool2d(torch.from_numpy(pixels)[None, None], _TOKEN_PX).flatten()
    return pooled > 0


def _is_reliable_local_candidate_box(
    spec: RegionSpec,
    ref: dict,
    *,
    person_body_ref: dict | None,
    cfg: RegionConfigSpec,
) -> tuple[bool, _Box | None, str]:
    """Validate that a matched candidate ROI box is finite, plausible, and not an oversized person/canvas box."""
    if not (ref.get("matched") and ref.get("detectable") and ref.get("bbox_1000") is not None):
        return False, None, "candidate_missing"
    raw_box = ref["bbox_1000"]
    try:
        validate_box(raw_box)
    except ValueError:
        return False, None, "unreliable_box"
    box = tuple(float(v) for v in raw_box)
    box_area = _area(box)
    if box_area <= 0.0 or box_area >= _MAX_LOCAL_BOX_CANVAS_RATIO * 1_000_000.0:
        return False, None, "unreliable_box"
    if spec.body_part in ("left_hand", "right_hand", "face") and person_body_ref:
        body_prior = person_body_ref.get("bbox_1000")
        if person_body_ref.get("matched") and person_body_ref.get("detectable") and body_prior is not None:
            validate_box(body_prior)
            body_box = tuple(float(v) for v in body_prior)
            body_area = _area(body_box)
            # Never let an oversized box mask out an entire person; allow outstretched arms/hands
            # reaching across to the partner (e.g., shoulder wrap) as long as the ROI itself is tight.
            if body_area > 0.0 and box_area >= _MAX_LOCAL_BOX_BODY_RATIO * body_area:
                return False, None, "unreliable_box"
    return True, box, "reliable"


def build_candidate_reservation_masks(
    anchors: tuple[RegionSpec, ...],
    references: dict,
    critique: dict | None,
    *,
    hw: tuple[int, int],
    cfg: RegionConfigSpec,
    fill_reasons: dict[str, str] | None = None,
) -> tuple[torch.Tensor, dict[str, str]]:
    """Build pre-eligibility candidate geometry reservation masks [R, T] independent of local scoring.

    - Never creates local scores, local weights, or negative local penalties.
    - Never uses oversized/unreliable boxes to mask out an entire person or canvas.
    - Never fabricates candidate geometry when a candidate detection is missing (only honors
      existing target-prior rules for confirmed `missing_abnormal`).
    """
    grid = _token_grid(hw)
    _validate_config(cfg)
    if not anchors:
        return torch.zeros((0, math.prod(grid)), dtype=torch.float32, device="cpu"), {}
    judged = {}
    if critique is not None:
        judged = {row["region_id"]: row for row in critique.get("regions", [])}
    res_pixels = np.zeros((len(anchors), *hw), dtype=np.float32)
    states: dict[str, str] = {}
    for i, spec in enumerate(anchors):
        rid = spec.region_id
        if spec.body_part not in _LOCAL_RESERVATION_PARTS:
            states[rid] = "not_local_reservation_scope"
            continue
        if not spec.expected_visible:
            states[rid] = "target_unavailable"
            continue
        ref = references.get(rid, {})
        body_ref = references.get(f"{spec.person_id}:body") if spec.body_part != "interaction" else None
        fill_reason = (fill_reasons or {}).get(rid)
        row = judged.get(rid)
        ok, cand_box, box_status = _is_reliable_local_candidate_box(
            spec, ref, person_body_ref=body_ref, cfg=cfg,
        )
        if ok and cand_box is not None:
            _add_box_mask(res_pixels[i], cand_box, _expand(cand_box, cfg.bbox_prior_expand), cfg)
            if fill_reason in ("candidate_geometry", "candidate_prior_clean", "extra_hand_within_person"):
                states[rid] = "reserved_candidate_geometry"
            elif fill_reason == "bbox_outside_prior":
                states[rid] = "reserved_bbox_outside_prior"
            elif fill_reason == "occluded_normal" or (row is not None and row.get("visibility") == "occluded_normal"):
                states[rid] = "reserved_occluded_normal"
            elif fill_reason == "low_confidence" or (
                row is not None and row.get("confidence") is not None and row["confidence"] < cfg.min_confidence
            ):
                states[rid] = "reserved_low_confidence"
            elif fill_reason == "no_contact_evidence":
                states[rid] = "reserved_no_contact_evidence"
            else:
                states[rid] = "reserved_unassessable"
            continue
        if box_status == "unreliable_box":
            states[rid] = "unreserved_unreliable_box"
            continue
        # Candidate geometry missing: obey existing target-side missing_abnormal rule only; do not invent boxes.
        is_missing_abnormal = fill_reason == "missing_abnormal" or (
            row is not None
            and (row.get("visibility") == "missing_abnormal" or row.get("error_type") == "missing_hand")
            and (row.get("confidence") is None or row["confidence"] >= cfg.min_confidence)
        )
        if is_missing_abnormal and spec.bbox is not None and spec.body_part in ("left_hand", "right_hand", "face"):
            validate_box(spec.bbox)
            _add_box_mask(res_pixels[i], spec.bbox, _expand(spec.bbox, cfg.bbox_prior_expand), cfg)
            states[rid] = "reserved_missing_abnormal_target_prior"
        elif fill_reason == "occluded_normal" or (row is not None and row.get("visibility") == "occluded_normal"):
            states[rid] = "unreserved_occluded_normal_no_candidate_box"
        else:
            states[rid] = "unreserved_detector_miss"
    pooled = F.avg_pool2d(torch.from_numpy(res_pixels)[:, None], _TOKEN_PX).flatten(1)
    return (pooled > 0).to(dtype=torch.float32), states


def build_spatial_credit(
    anchors: tuple[RegionSpec, ...], references: dict, critique: dict | None, *,
    hw: tuple[int, int], cfg: RegionConfigSpec, background_support: np.ndarray | None = None,
) -> SpatialCredit:
    """Map locked ROI scores and Source A support to CPU masks on the target token grid.

    Under review, detector misses and uncertain evidence have no anatomical gradient.
    Visible and partial boxes must agree with the independently matched candidate ROI.
    Intersect them with the expanded candidate ROI before rasterization. Abnormally
    missing regions use the locked target ROI and the discrete severe score.
    """
    grid = _token_grid(hw)
    _validate_config(cfg)
    if cfg.reservation_policy not in RESERVATION_POLICIES:
        raise ValueError(f"Unknown reservation_policy: {cfg.reservation_policy!r}")
    region_ids = tuple(spec.region_id for spec in anchors)
    if len(set(region_ids)) != len(region_ids):
        raise ValueError("Duplicate spatial anchor IDs")
    background = _background_mask(background_support, hw)
    judged = {}
    if critique is not None:
        judged = {row["region_id"]: row for row in critique["regions"]}
        if len(judged) != len(critique["regions"]):
            raise ValueError("Duplicate critique region IDs")
    pixels = np.zeros((len(anchors), *hw), dtype=np.float32)
    scores = torch.full((len(anchors),), math.nan, dtype=torch.float32, device="cpu")
    reasons = {}
    for i, spec in enumerate(anchors):
        if critique is None:
            reasons[spec.region_id] = "judge_unavailable"
            continue
        scores[i], reasons[spec.region_id] = _fill_region(
            spec, references.get(spec.region_id, {}), judged.get(spec.region_id),
            cfg=cfg, pixels=pixels[i], background=background,
            person_body_ref=references.get(f"{spec.person_id}:body"),
        )
    if anchors:
        masks = F.avg_pool2d(torch.from_numpy(pixels)[:, None], _TOKEN_PX).flatten(1)
        masks = masks / masks.sum(0).clamp_min(1)
    else:
        masks = torch.zeros((0, math.prod(grid)), dtype=torch.float32, device="cpu")
    reserved_masks = None
    reservation_states = None
    if cfg.reservation_policy == PRE_ELIGIBILITY_RESERVATION_POLICY:
        reserved_masks, reservation_states = build_candidate_reservation_masks(
            anchors, references, critique, hw=hw, cfg=cfg, fill_reasons=reasons,
        )
    if cfg.credit_protocol == "localized_body":
        ids = tuple(r + "_defect" if s.body_part == "body" else r for r, s in zip(region_ids, anchors, strict=True))
        reasons = dict(zip(ids, (reasons[r] for r in region_ids), strict=True))
        if reservation_states is not None:
            reservation_states = dict(zip(ids, (reservation_states[r] for r in region_ids), strict=True))
        region_ids = ids
    return SpatialCredit(region_ids, scores, masks, reasons, pixels, reserved_masks, reservation_states)


_REGION_COLORS = (
    (230, 57, 70), (29, 53, 87), (42, 157, 143), (231, 111, 81), (106, 76, 147), (0, 121, 140),
    (188, 71, 73), (58, 125, 68), (255, 176, 0), (120, 81, 45), (0, 0, 0),
)


def render_region_masks(
    image: Image.Image, credit: SpatialCredit, *, references: dict, critique: dict | None, path: Path,
    token_masks: torch.Tensor | None = None,
) -> Path:
    """Save one candidate's DeepSeek boxes, RGB masks and latent token masks side by side.

    Solid boxes are DeepSeek's localization and thin white boxes the SDPose candidate prior.
    The token panel shows, per latent token, the region with the largest mask weight.
    ``token_masks`` defaults to the credit's own masks; pass the eligibility-gated masks to
    render what training actually uses.
    """
    if credit.pixels is None:
        raise ValueError("Rendering region masks needs the pixel masks from build_spatial_credit")
    width, height = image.size
    count = len(credit.region_ids)
    if not count or count > len(_REGION_COLORS) or credit.pixels.shape != (count, height, width):
        raise ValueError("Region masks do not match the candidate canvas and palette")
    colors = np.asarray(_REGION_COLORS[:count], dtype=np.float32)

    judged = {} if critique is None else {row["region_id"]: row for row in critique["regions"]}
    boxes = Image.new("RGB", image.size)
    boxes.paste(image)
    draw = ImageDraw.Draw(boxes)

    def rectangle(bounds, color, line_width):
        draw.rectangle(tuple(value * size / 1000 for value, size in zip(bounds, (width, height, width, height))),
                       outline=color, width=line_width)

    for index, region_id in enumerate(credit.region_ids):
        prior = (references.get(region_id.removesuffix("_defect")) or {}).get("bbox_1000")
        if prior is not None and region_id != "scene:background":
            rectangle(prior, (255, 255, 255), 1)
    overlay = np.asarray(image, dtype=np.float32).copy()
    for index, region_id in enumerate(credit.region_ids):
        weight = credit.pixels[index][..., None]
        overlay = overlay * (1 - 0.6 * weight) + colors[index] * (0.6 * weight)
        row = judged.get(region_id.removesuffix("_defect"))
        if row is not None and row.get("bbox") is not None:
            rectangle(row["bbox"], tuple(int(c) for c in colors[index]), 3)
    tokens = (credit.masks if token_masks is None else token_masks).reshape(
        count, height // _TOKEN_PX, width // _TOKEN_PX,
    )
    total = tokens.sum(dim=0)
    owner = tokens.argmax(dim=0)
    strength = (tokens.max(dim=0).values / total.clamp_min(1e-6)).clamp(0, 1)
    token_rgb = np.where(
        (total > 0)[..., None], colors[owner.numpy()] * (0.25 + 0.75 * strength.numpy()[..., None]), 245.0,
    )

    panels = [boxes, Image.fromarray(np.rint(overlay).astype(np.uint8)),
              Image.fromarray(token_rgb.astype(np.uint8)).resize(image.size, Image.Resampling.NEAREST)]
    legend = ImageDraw.Draw(panels[2])
    for index, region_id in enumerate(credit.region_ids):
        legend.text((4, 4 + 12 * index), region_id, fill=tuple(int(c) for c in colors[index]))
    board = Image.new("RGB", (3 * width + 8, height), "#eef1f4")
    for column, panel in enumerate(panels):
        board.paste(panel, (column * (width + 4), 0))
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        board.save(stream, format="PNG")
    return path


def _preview_overlay(
    image: Image.Image, values: np.ndarray, preview_wh: tuple[int, int], *, scale: float,
) -> Image.Image:
    rgb = np.asarray(image.resize(preview_wh, Image.Resampling.LANCZOS), dtype=np.float32)
    strengths = values / scale if scale else values
    heat = Image.fromarray(strengths.astype(np.float32)).resize(preview_wh, Image.Resampling.NEAREST)
    signed = np.asarray(heat)[..., None]
    alpha = np.abs(signed) * 0.78
    colors = np.where(signed < 0, _NEGATIVE, _POSITIVE)
    blended = np.rint(rgb * (1 - alpha) + colors * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def _legend(panel: Image.Image, draw: ImageDraw.ImageDraw, y: int, *, scale: float, font) -> None:
    width = min(320, panel.width - 32)
    x = (panel.width - width) // 2
    if scale == 0:
        draw.text((panel.width // 2, y), "All token advantages are zero", fill="#303944", font=font, anchor="mt")
        return
    half = width // 2
    colors = np.concatenate((
        np.linspace(_NEGATIVE, _NEUTRAL, half, endpoint=False),
        np.linspace(_NEUTRAL, _POSITIVE, width - half),
    )).astype(np.uint8)
    bar = Image.fromarray(np.repeat(colors[None, :, :], 10, axis=0))
    panel.paste(bar, (x, y))
    draw.text((x, y + 14), f"-{scale:.3g}", fill="#303944", font=font, anchor="lt")
    draw.text((panel.width // 2, y + 14), "0", fill="#303944", font=font, anchor="mt")
    draw.text((x + width, y + 14), f"+{scale:.3g}", fill="#303944", font=font, anchor="rt")


def render_advantage_heatmap(
    images: Sequence[Image.Image], token_advantages: torch.Tensor, path: Path,
) -> Path:
    """Save one signed overlay per candidate with a common group scale."""
    if not images or any(not isinstance(image, Image.Image) or image.mode != "RGB" for image in images):
        raise ValueError("Advantage heatmap requires RGB candidate images")
    width, height = images[0].size
    grid = _token_grid((height, width))
    if any(image.size != (width, height) for image in images):
        raise ValueError("Advantage heatmap requires matching RGB candidate canvases")
    if not torch.is_tensor(token_advantages) or token_advantages.shape != (len(images), math.prod(grid)):
        raise ValueError("Advantages must match the candidate and row-major token dimensions")
    if token_advantages.is_complex():
        raise ValueError("Token advantages must be real")
    values = token_advantages.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(values).all():
        raise ValueError("Token advantages must be finite")
    values = values.reshape(len(images), *grid).numpy()
    scale = float(np.abs(values).max())
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)

    ratio = min(1.0, 384 / max(width, height))
    preview_wh = max(1, round(width * ratio)), max(1, round(height * ratio))
    tile_w, tile_h = max(184, preview_wh[0]) + 12, preview_wh[1] + 48
    cols = min(4, len(images))
    rows = math.ceil(len(images) / cols)
    margin, gap, top = 14, 10, 38
    height = top + rows * tile_h + (rows - 1) * gap + 45
    width = 2 * margin + cols * tile_w + (cols - 1) * gap
    panel = Image.new("RGB", (width, height), "#eef1f4")
    draw = ImageDraw.Draw(panel)
    title_font = ImageFont.load_default(size=18)
    label_font = ImageFont.load_default(size=13)
    draw.text((margin, 10), "Token advantage", fill="#202a33", font=title_font, anchor="lt")
    for i, (image, advantage) in enumerate(zip(images, values, strict=True)):
        row, col = divmod(i, cols)
        x, y = margin + col * (tile_w + gap), top + row * (tile_h + gap)
        draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), fill="white")
        label = f"min {advantage.min():+.2g}   max {advantage.max():+.2g}"
        draw.text((x + 6, y + 6), f"Candidate {i + 1}", fill="#202a33", font=label_font, anchor="lt")
        draw.text((x + 6, y + 21), label, fill="#303944", font=label_font, anchor="lt")
        panel.paste(_preview_overlay(image, advantage, preview_wh, scale=scale),
                    (x + (tile_w - preview_wh[0]) // 2, y + 41))
    _legend(panel, draw, height - 34, scale=scale, font=label_font)
    output = BytesIO()
    panel.save(output, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(output.getbuffer())
    return path
