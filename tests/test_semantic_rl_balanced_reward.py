"""CPU-only contracts for the preservation and fixed-category reward ablations."""

from pathlib import Path
from dataclasses import replace
import json
from types import SimpleNamespace
import pytest
import torch
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.category_credit import category_weights, coverage, activate_cost
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss
from src.pose_control.qwen21_semantic_rl.spatial_rl import SpatialBatch, has_policy_signal
from src.pose_control.qwen21_semantic_rl.judge.schema import (
    validate_critique,
    hand_value,
    HAND_WEIGHTS,
    RegionSpec,
)
from src.pose_control.qwen21_semantic_rl.judge.prompts import HAND_VERSION
from src.pose_control.qwen21_semantic_rl.advantage import regional_advantages
from tests.test_semantic_rl_judge import _critique, _asset, FixtureBackend

ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    "p1:left_hand",
    "p1:right_hand",
    "p2:right_hand",
    "p1:face",
    "p2:face",
    "p1_p2:interaction",
    "p1:body_defect",
    "p2:body_defect",
)


def options(*more, profile="spatialflow", reward="balanced"):
    from scripts.train.train_semantic_feedback_rl import _spatial_options, build_parser

    cfg = load_config(ROOT / "configs/semantic_feedback_rl.yaml")
    cfg.lora.init_from, cfg.lora.init_sha256 = "fixture", "a" * 64
    args = build_parser().parse_args(
        [
            "spatial-rl",
            "--manifest",
            "m",
            "--group-id",
            "g",
            "--output",
            "out",
            "--profile",
            profile,
            "--reward-profile",
            reward,
            *more,
        ]
    )
    _spatial_options(cfg, args)
    return cfg


def test_ablation_flags_and_signature(tmp_path):
    baseline = load_config(ROOT / "configs/semantic_feedback_rl.yaml")
    cfg = options("--hand-attributes", "--reviewed-updates", "--pose-oks-target", ".94")
    assert cfg.rl.global_weights == dict(
        pose=0.2, identity=0.4, preserve_clothing=0.2, background=0.15, person_count=0.05
    )
    assert cfg.rl.pose_oks_target == 0.94 and cfg.rl.spatialflow_beta == 0
    assert cfg.rl.post_update_samples == 8 and cfg.rl.masked_min_valid == 4 and cfg.rl.require_visibility_review
    assert cfg.rl.severe_mix == "preserve_negative" and cfg.rl.trust_limits is None
    assert cfg.judge.hand_attributes and cfg.signature() != baseline.signature()
    assert baseline.rl.global_weights["pose"] == 0.36 and baseline.rl.category_weights is None
    assert "hand_attributes" not in baseline.to_dict()["judge"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    assert load_config(path).signature() == cfg.signature()
    assert options(reward="preservation").rl.category_weights is None
    for extra in [
        ("--pose-oks-target", "0"),
        ("--area-beta", "1.1"),
        ("--reviewed-updates", "--post-update-samples", "4"),
    ]:
        with pytest.raises(ValueError):
            options(*extra)


def test_categories_keep_budgets_with_unequal_areas_and_missing_person():
    areas = torch.tensor([[1, 4, 8, 9, 16, 20, 0, 0], [0, 0, 2, 16, 0, 0, 0, 0]], dtype=torch.float)
    cfg = options().rl
    weights = category_weights(areas, NAMES, cfg)
    torch.testing.assert_close(
        weights, torch.tensor([[0.1, 0.1, 0.2, 0.1, 0.1, 0.25, 0, 0], [0, 0, 0.4, 0.2, 0, 0, 0, 0]])
    )
    summary = coverage(NAMES, areas.masked_fill(areas == 0, torch.nan), areas[..., None], cfg)
    assert summary["unused_weight"] == pytest.approx([0.15, 0.4])
    assert summary["categories"]["interaction"]["active_candidates"] == 1
    weak = category_weights(areas, NAMES, replace(cfg, spatialflow_beta=0.25))
    assert (weak[0, 1] / weak[0, 0]).item() == pytest.approx((4.01 / 1.01) ** 0.25)
    assert weak[0, :3].sum() == pytest.approx(0.4)


def test_fixed_budget_has_correct_gradient_and_no_area_dominance():
    cfg = options().rl
    masks = torch.tensor([[[1, 0, 0, 0, 0], [0, 1, 1, 1, 1]]], dtype=torch.float)
    logits = torch.zeros(1, 5, requires_grad=True)
    info = {}
    r, _ = spatial_policy_loss(
        logits,
        logits.detach(),
        masks,
        torch.ones(1, 2),
        torch.zeros(1),
        cfg=cfg,
        region_ids=("p1:left_hand", "p1:face"),
        diagnostics=info,
    )
    (grad,) = torch.autograd.grad(r, logits)
    assert grad[0, 0] == pytest.approx(-0.2) and grad[0, 1:].sum() == pytest.approx(-0.1)
    assert info["region_losses"].sum() == pytest.approx(r.item())


def test_anatomy_cost_even_with_all_eight_defective_and_no_variance():
    from src.pose_control.qwen21_semantic_rl.calibration import validate_body_calibration

    cfg = options(profile="spatialflow-body")
    with pytest.raises(ValueError, match="calibration"):
        validate_body_calibration(cfg)
    names = NAMES[-2:]
    masks = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]] * 8)
    scores = torch.tensor([[0.0, 1.0]] * 8)
    credits = [
        SimpleNamespace(masks=m, scores=s, reasons=dict(zip(names, ("localized_body_defect", "anatomy_control"))))
        for m, s in zip(masks, scores)
    ]
    advantage, stats = regional_advantages(scores)
    assert not advantage.any() and not any(stats["active_regions"])
    activate_cost(names, credits, advantage, stats, cfg)
    assert stats["active_regions"] == [True, False]
    bad = advantage < 0
    batch = SpatialBatch(
        None, [], masks, advantage, torch.zeros(8), region_ids=names, severe_regions=bad, severe_tokens=bad
    )
    assert has_policy_signal([batch], cfg.rl, 0)
    x = torch.zeros(8, 2, requires_grad=True)
    info = {}
    r, g = spatial_policy_loss(
        x,
        x.detach(),
        masks,
        advantage,
        torch.ones(8) * 2,
        cfg=cfg.rl,
        severe_regions=bad,
        region_ids=names,
        diagnostics=info,
    )
    (grad,) = torch.autograd.grad(r + g, x)
    assert info["anatomy_cost"].tolist() == pytest.approx([0.075] * 8)
    assert (grad[:, 0] > 0).all() and (grad[:, 1] < 0).all()
    with pytest.raises(ValueError, match="Uncalibrated"):
        activate_cost(names, credits, advantage, stats, options())
    with pytest.raises(ValueError, match="confirmed"):
        spatial_policy_loss(x, x.detach(), masks, advantage, torch.zeros(8), cfg=cfg.rl, region_ids=names)


def critique(score):
    data = _critique()
    row = data["regions"][0]
    row["error_type"] = "none"
    row["hand_attributes"] = {k: dict(score=2, evidence="observed") for k in HAND_WEIGHTS}
    row["hand_attributes"]["topology"]["score"] = score
    return data


def test_hand_protocol_disambiguates_tied_severity_and_binds_evidence(tmp_path):
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
    from src.pose_control.qwen21_semantic_rl.judge.rubric import generate_rubric
    from src.pose_control.qwen21_semantic_rl.judge.critique import critique_image
    from src.pose_control.qwen21_semantic_rl.gates import _validated_regions

    cfg = options("--hand-attributes")
    cfg.judge.cache_root = str(tmp_path)
    cfg.judge.rpm = 10000
    backend = FixtureBackend([json.dumps(critique(i)) for i in (0, 4)])
    client = JudgeClient(cfg.judge, backend)
    source, pose, image = [_asset(tmp_path, role) for role in ("source", "pose", "generated")]
    spec = RegionSpec("p1.left_hand", "p1", "left_hand", True, (125, 250, 625, 750))
    lock = generate_rubric(client, source, pose, "fixture", (spec,), dynamic=False, prompt_version=HAND_VERSION)
    results = [critique_image(client, lock, image, source=source, pose=pose, repeat_index=i) for i in range(2)]
    rows = [_validated_regions(r.data)[spec.region_id] for r in results]
    assert [r["score"] for r in rows] == [2, 2]
    assert [r["score_value"] for r in rows] == pytest.approx([1.4, 2.6])
    assert all(r["score_source"] == "hand_attributes" for r in rows)
    assert "hand_attributes" in backend.calls[0]["schema"]["properties"]["regions"]["items"]["required"]
    scores = torch.tensor([[r["score_value"] / 4] for r in rows] * 4)
    assert regional_advantages(scores)[0].abs().min() > 0
    results[0].data["regions"][0]["score_value"] = 4.0
    with pytest.raises(ValueError, match="Unbound"):
        _validated_regions(results[0].data)


def test_hand_unknown_does_not_redistribute_or_override_severity():
    data = critique(4)
    row = data["regions"][0]
    row["hand_attributes"]["topology"] = None
    assert hand_value(row) == 2
    row["error_type"] = "fused_fingers"
    assert hand_value(row) == 1
    row["hand_attributes"]["shape"]["evidence"] = ""
    with pytest.raises(ValueError):
        validate_critique(data, hand_attributes=True)
    with pytest.raises(ValueError):
        validate_critique(critique(4))


def test_offline_agreement_counts_missing_separately(monkeypatch):
    monkeypatch.syspath_prepend(
        str(ROOT / "experiments/xiaohongshu-dual-single-sample-closed-loop-rollout/scripts")
    )
    from compare_hydrogen_modes import agreement

    result = agreement([(1, 1), (2, 1), (None, 3), (2, None)])
    assert result["paired"] == 2 and result["exact"] == 0.5 and result["mae"] == 0.5
    assert result["severe_disagreement"] == result["group_missing"] == result["single_missing"] == 1
