from importlib.util import find_spec

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec


_BOX = (250, 500, 500, 1000)
_CFG = RegionConfigSpec(dilate=0, soft_sigma_px=0, bbox_prior_expand=1)


def _anchor(part="left_hand", person="p1", *, box=_BOX, expected=True):
    return RegionSpec(f"{person}:{part}", person, part, expected, box)


def _row(spec, **overrides):
    return {
        "region_id": spec.region_id, "person_id": spec.person_id, "body_part": spec.body_part,
        "bbox": spec.bbox, "score": 4, "evaluable": True, "confidence": 0.9,
        "visibility": "visible", "error_type": "none", **overrides,
    }


def _references(*specs):
    return {spec.region_id: {"bbox_1000": spec.bbox, "detectable": True, "matched": True} for spec in specs}


def test_pools_non_square_rgb_canvas_in_row_major_order():
    assert find_spec("src.pose_control.qwen21_semantic_rl.regions") is not None
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    spec = _anchor()
    result = build_spatial_credit((spec,), _references(spec), {"regions": [_row(spec, score_value=2.5)]},
                                  hw=(32, 64), cfg=_CFG)
    assert result.region_ids == (spec.region_id,)
    assert result.scores.device.type == result.masks.device.type == "cpu"
    assert result.scores.tolist() == [0.625]
    assert result.masks.tolist() == [[0, 0, 0, 0, 0, 1, 0, 0]]


def test_overlaps_are_normalized_without_boosting_uncovered_tokens():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    left, right = _anchor(), _anchor("right_hand", "p2")
    result = build_spatial_credit((left, right), _references(left, right), {"regions": [_row(right), _row(left)]},
                                  hw=(32, 64), cfg=_CFG)
    assert result.region_ids == (left.region_id, right.region_id)
    assert result.masks[:, 5].tolist() == [0.5, 0.5]
    assert result.masks.sum(0).tolist() == [0, 0, 0, 0, 0, 1, 0, 0]


def test_missing_abnormal_uses_target_anchor_but_normal_occlusion_abstains():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    missing, occluded = _anchor(), _anchor("right_hand")
    critique = {"regions": [
        _row(missing, visibility="missing_abnormal", error_type="missing_abnormal", bbox=None,
             score=1, score_value=2.0),
        _row(occluded, visibility="occluded_normal", error_type="normal_occlusion", score=None, evaluable=False),
    ]}
    references = {missing.region_id: {"bbox_1000": (0, 0, 250, 500)}}
    result = build_spatial_credit((missing, occluded), references, critique, hw=(32, 64), cfg=_CFG)
    assert result.scores[0].item() == 0.25
    assert torch.isnan(result.scores[1])
    assert result.masks[0].tolist() == [0, 0, 0, 0, 0, 1, 0, 0]
    assert not result.masks[1].any()
    assert result.reasons[missing.region_id] == "missing_abnormal"
    assert result.reasons[occluded.region_id] == "occluded_normal"


def test_visible_judge_box_can_use_expanded_prior_center_gate():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    spec = _anchor(box=(250, 250, 500, 500))
    cfg = RegionConfigSpec(dilate=0, soft_sigma_px=0, bbox_prior_expand=2)
    critique = {"regions": [_row(spec, bbox=(500, 250, 625, 500), visibility="partial")]}
    result = build_spatial_credit((spec,), _references(spec), critique, hw=(64, 64), cfg=cfg)
    assert result.scores.tolist() == [1]
    assert result.masks.nonzero().tolist() == [[0, 6]]
    assert result.masks[0, 6].item() == 0.5


def test_iou_gate_clips_large_judge_box_to_validated_geometry():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    spec = _anchor(box=(0, 0, 250, 250))
    critique = {"regions": [_row(spec, bbox=(0, 0, 750, 500))]}
    result = build_spatial_credit((spec,), _references(spec), critique, hw=(64, 64), cfg=_CFG)
    assert result.scores.tolist() == [1]
    assert result.masks.nonzero().tolist() == [[0, 0]]
    assert result.masks[0, 0].item() == 1


def test_visible_regions_require_agreement_with_candidate_geometry():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    spec = _anchor()
    critique = {"regions": [_row(spec)]}
    predicted = {spec.region_id: {"bbox_1000": (0, 0, 250, 500)}}
    mismatch = build_spatial_credit((spec,), predicted, critique, hw=(32, 64), cfg=_CFG)
    undetected = build_spatial_credit((spec,), {}, critique, hw=(32, 64), cfg=_CFG)
    assert torch.isnan(mismatch.scores[0])
    assert not mismatch.masks.any()
    assert mismatch.reasons[spec.region_id] == "bbox_outside_prior"
    assert torch.isnan(undetected.scores[0])
    assert not undetected.masks.any()
    assert undetected.reasons[spec.region_id] == "candidate_prior_missing"


def test_judge_failure_low_confidence_and_unexpected_target_yield_no_credit():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    confident, uncertain, unexpected = _anchor(), _anchor("face"), _anchor("body", expected=False)
    anchors = (confident, uncertain, unexpected)
    critique = {"regions": [_row(confident, confidence=0.5), _row(uncertain, confidence=0.49), _row(unexpected)]}
    result = build_spatial_credit(anchors, _references(*anchors), critique, hw=(32, 64), cfg=_CFG)
    assert result.scores[0].item() == 1
    assert torch.isnan(result.scores[1:]).all()
    assert not result.masks[1:].any()
    assert result.reasons[uncertain.region_id] == "low_confidence"
    assert result.reasons[unexpected.region_id] == "target_unavailable"

    missing = build_spatial_credit(anchors, _references(*anchors), None, hw=(32, 64), cfg=_CFG)
    assert torch.isnan(missing.scores).all()
    assert not missing.masks.any()


@pytest.mark.parametrize(("dilation", "sigma"), [(0.15, 0), (0, 8)])
def test_spatial_edge_remains_bounded_by_sdpose_prior(dilation, sigma):
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    spec = _anchor(box=(0, 0, 750, 750))
    cfg = RegionConfigSpec(dilate=dilation, soft_sigma_px=sigma, bbox_prior_expand=1)
    critique = {"regions": [_row(spec, bbox=(250, 250, 500, 500))]}
    result = build_spatial_credit((spec,), _references(spec), critique, hw=(64, 64), cfg=cfg)
    grid = result.masks.view(4, 4)
    assert grid[1, 1] == 1
    assert 0 < grid[1, 2] < 1
    assert not grid[-1].any()
    assert not grid[:, -1].any()


def test_background_credit_uses_only_source_a_support_without_soft_edges():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    spec = _anchor("background", "scene", box=(0, 0, 1000, 1000))
    critique = {"regions": [_row(spec, score=2)]}
    valid = np.zeros((32, 64), dtype=bool)
    valid[:16, :8] = True
    present = build_spatial_credit((spec,), {}, critique, hw=valid.shape, cfg=RegionConfigSpec(),
                                   background_support=valid)
    absent = build_spatial_credit((spec,), {}, critique, hw=valid.shape, cfg=RegionConfigSpec())
    assert present.scores.tolist() == [0.5]
    assert present.masks.tolist() == [[0.5, 0, 0, 0, 0, 0, 0, 0]]
    assert torch.isnan(absent.scores[0])
    assert not absent.masks.any()


def test_rejects_boundary_contract_violations():
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    spec = _anchor()
    critique = {"regions": [_row(spec)]}
    with pytest.raises(ValueError, match="16"):
        build_spatial_credit((spec,), {}, critique, hw=(31, 64), cfg=_CFG)
    with pytest.raises(ValueError, match="support"):
        build_spatial_credit((spec,), {}, critique, hw=(32, 64), cfg=_CFG,
                             background_support=np.ones((64, 32)))
    with pytest.raises(ValueError, match="support"):
        build_spatial_credit((spec,), {}, critique, hw=(32, 64), cfg=_CFG,
                             background_support=np.full((32, 64), np.nan))
    with pytest.raises(ValueError, match="BBox"):
        build_spatial_credit((spec,), {spec.region_id: {"bbox_1000": (-1, 0, 100, 100)}},
                             critique, hw=(32, 64), cfg=_CFG)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        build_spatial_credit((spec, spec), {}, critique, hw=(32, 64), cfg=_CFG)


def test_heatmap_writes_signed_rgb_panels_and_will_not_overwrite(tmp_path):
    from src.pose_control.qwen21_semantic_rl.regions import render_advantage_heatmap

    images = [Image.new("RGB", (64, 32), color) for color in ("white", "silver")]
    advantages = torch.tensor([[-2, 2, 0, 0, 0, 0, 0, 0], [0] * 8])
    path = tmp_path / "diagnostics" / "advantage.png"
    assert render_advantage_heatmap(images, advantages, path) == path
    original = path.read_bytes()
    with Image.open(path) as result:
        assert result.mode == "RGB" and result.format == "PNG"
        colors = np.asarray(result, dtype=float)
        assert (colors[..., 0] - colors[..., 2] > 80).sum() >= 16 * 16
        assert (colors[..., 2] - colors[..., 0] > 80).sum() >= 16 * 16
    with pytest.raises(FileExistsError):
        render_advantage_heatmap(images, torch.zeros_like(advantages), path)
    assert path.read_bytes() == original


def test_heatmap_rejects_nonrgb_misaligned_or_nonfinite_inputs(tmp_path):
    from src.pose_control.qwen21_semantic_rl.regions import render_advantage_heatmap

    path = tmp_path / "advantage.png"
    image = Image.new("RGB", (64, 32))
    with pytest.raises(ValueError, match="RGB"):
        render_advantage_heatmap([image.convert("L")], torch.zeros(1, 8), path)
    with pytest.raises(ValueError, match="RGB"):
        render_advantage_heatmap([image, Image.new("RGB", (32, 64))], torch.zeros(2, 8), path)
    with pytest.raises(ValueError, match="token"):
        render_advantage_heatmap([image], torch.zeros(1, 9), path)
    with pytest.raises(ValueError, match="finite"):
        render_advantage_heatmap([image], torch.full((1, 8), float("nan")), path)
    assert not path.exists()
