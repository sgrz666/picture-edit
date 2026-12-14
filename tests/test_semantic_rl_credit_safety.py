"""Synthetic CPU regressions for eligibility, gradient signs, interventions and prompt fidelity."""

from dataclasses import replace
import math
import pytest
import torch
from src.pose_control.qwen21_semantic_rl.config import RLConfigSpec, RegionConfigSpec, sha256_json
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss
from src.pose_control.qwen21_semantic_rl.spatial_rl import SpatialBatch, has_policy_signal
from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit
from src.pose_control.qwen21_semantic_rl.prompt_exploration import bank, captioner
from src.pose_control.qwen21_semantic_rl.sampler import intervention_step
from tests.test_semantic_rl_prompt_exploration import example, compile_example, MODE, settings
from tests.test_semantic_rl_regions import _anchor, _row, _references


def credit(global_adv, local, *, paper=True, localized=True, overlap=False):
    cfg = RLConfigSpec(
        region_objective="spatialflow_paper" if paper else "region_proxy",
        spatialflow_warmup_steps=0,
        localize_rewards=localized,
    )
    x = torch.zeros(1, 3, requires_grad=True)
    masks = torch.tensor([[[1.0, 0.0, 0.0], [0.5 if overlap else 0.0, 1.0, 0.0]]])
    info = {}
    r, g = spatial_policy_loss(
        x,
        torch.zeros_like(x),
        masks,
        torch.tensor([[local, 1.0]]),
        torch.tensor([global_adv]),
        cfg=cfg,
        diagnostics=info,
        severe_regions=torch.tensor([[True, False]]),
    )
    return info, torch.autograd.grad(r, x, retain_graph=True)[0][0], torch.autograd.grad(g, x)[0][0]


@pytest.mark.parametrize("localized", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_global_positive_cannot_revive_defect_even_through_overlap(localized, overlap):
    info, r, g = credit(1.6, -0.5, localized=localized, overlap=overlap)
    assert info["mixed_advantages"][0, 0] == 0 and info["post_mix_suppressed"][0, 0]
    assert r[0] == g[0] == 0
    assert r[1] < 0 and g[1] < 0
    assert bool(r[2] == 0) == localized
    _, r, g = credit(-1.6, -0.5, localized=localized, overlap=overlap)
    assert r[0] > 0 and g[0] > 0


@pytest.mark.parametrize("paper", [True, False])
def test_inactive_severe_tokens_still_excluded_from_positive_global(paper):
    _, r, g = credit(1.6, 1.0, paper=paper, overlap=True)
    assert r[0] == g[0] == 0
    batch = SpatialBatch(
        None,
        [],
        torch.zeros(1, 1, 3),
        torch.zeros(1, 1),
        torch.ones(1),
        severe_tokens=torch.ones(1, 3, dtype=torch.bool),
    )
    assert not has_policy_signal([batch], RLConfigSpec(), 0)
    batch.global_advantage.neg_()
    assert has_policy_signal([batch], RLConfigSpec(), 0)


@pytest.mark.parametrize(
    "detected,vis,reason,expected",
    [
        (True, "visible", "candidate_geometry", 1.0),
        (False, "visible", "detector_miss", None),
        (False, "missing_abnormal", "missing_abnormal", 0.0),
        (False, "occluded_normal", "occluded_normal", None),
        (True, "low_resolution", "unassessable_low_resolution", None),
        (False, "not_visible", "unassessable_not_visible", None),
    ],
)
def test_visibility_is_not_anatomy(detected, vis, reason, expected):
    spec = _anchor()
    refs = _references(spec)
    refs[spec.region_id]["detectable"] = detected
    row = _row(spec, visibility=vis, evaluable=vis in ("visible", "missing_abnormal"))
    result = build_spatial_credit(
        (spec,), refs, {"regions": [row]}, hw=(64, 64), cfg=RegionConfigSpec(credit_protocol="separated")
    )
    assert result.reasons[spec.region_id] == reason
    if expected is None:
        assert result.scores.isnan().all() and not result.masks.any()
    else:
        assert result.scores.item() == expected and result.masks.any()


def test_offline_review_is_separate_from_signed_zero_protocol():
    from src.pose_control.qwen21_semantic_rl.strict_spatial import strict_group_credit

    spec = _anchor()
    candidates = [dict(reference_regions=_references(spec)) for _ in range(5)]
    candidates[0]["reference_regions"][spec.region_id]["matched"] = False
    results = [
        dict(regions={"p1_left_hand": dict(raw_error=e, score=s, raw_score=s)})
        for e, s in [
            ("none", 3),
            ("low_resolution", None),
            ("missing_hand", 1),
            ("occluded_normal", None),
            ("none", 4),
        ]
    ]
    g = strict_group_credit(
        [spec], candidates, results, hw=(64, 64), cfg=RegionConfigSpec(credit_protocol="separated")
    )
    assert g.stats["valid_counts"] == [2]
    assert g.scores[2, 0] == 0 and g.scores[[0, 1, 3]].isnan().all()


def test_spatial_and_global_gdpo_differ_only_in_ratio_location():
    from scripts.train.train_semantic_feedback_rl import build_parser, _spatial_options

    def profile(name):
        args = build_parser().parse_args(
            [
                "spatial-rl",
                "--manifest",
                "m",
                "--group-id",
                "g",
                "--output",
                "o",
                "--profile",
                name,
                "--sde-window",
                "late",
                "--post-update-samples",
                "4",
            ]
        )
        cfg = settings()
        cfg.rl.steps = 10
        cfg.lora.init_from, cfg.lora.init_sha256 = "p", "b" * 64
        _spatial_options(cfg, args)
        return cfg.rl

    a, b = profile("global-gdpo"), profile("spatialflow")
    assert not a.localize_rewards and replace(a, localize_rewards=True) == b
    assert a.sde_steps == [7, 8, 9] and a.post_update_samples == 4


@pytest.mark.parametrize(
    "window,expected", [("early", [1, 2, 3]), ("middle", [4, 5, 6]), ("late", [7, 8, 9]), ("spread", [2, 5, 8])]
)
def test_equal_transition_budget(window, expected):
    sigmas = [(10 - i) / 10 for i in range(11)]
    assert [intervention_step(window, sigmas, i) for i in range(6)] == [(i,) for i in expected * 2]
    sigmas[9] = 0
    assert [intervention_step("late", sigmas, i) for i in range(3)] == [(7,), (8,), (7,)]
    with pytest.raises(ValueError):
        intervention_step(window, [0.0] * 11, 0)


def test_policy_audit_measures_old_to_new_distribution_and_signed_roi_delta():
    from src.pose_control.qwen21_semantic_rl.policy_audit import measure_shift

    rec = measure_shift(
        torch.tensor([[0.0, math.log(2.0), math.log(0.5)]]),
        torch.zeros(1, 3),
        torch.ones(1, 3, 2),
        torch.zeros(1, 3, 2),
        0.25,
        torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ["hand", "face"],
        0.1,
    )
    assert rec["kl"] == 2 and rec["token_clip_fraction"] == pytest.approx(2 / 3)
    assert rec["sequence_ratio"] == pytest.approx(1.0)
    assert rec["regions"]["hand"]["ratio"] == pytest.approx(2)
    assert rec["regions"]["face"]["mean_log_prob_delta"] < 0


def test_immutable_task_and_inference_evidence_are_bound(tmp_path):
    import json
    from src.pose_control.qwen21_semantic_rl.config import sha256_bytes
    g = example()
    g["prompt"] += " Keep the ring on the left hand."
    assert all(g["prompt"] in v["text"] for v in compile_example(g)["prompts"].values())
    g["immutable_constraints"] = ["Keep the ring on the left hand."]
    row = dict(
        person="p1",
        part="left_hand",
        relation="partly_occludes",
        other="p2",
        other_part="right_hand",
        confidence=0.95,
        evidence="visibility",
    )
    record = compile_example(g)["record"]
    record["description"]["occlusion_relations"] = [row]
    assert "partly occludes" not in bank.compile_bank(g, MODE, record)["prompts"]["P3"]["text"]
    fact = dict(row)
    fact["kind"] = fact.pop("evidence")
    fact["available_at_inference"]=True
    (tmp_path/"evidence").mkdir()
    def asset(filename,content):
        (tmp_path/filename).write_bytes(content)
        return dict(path=filename,sha256=sha256_bytes(content))
    receipt=dict(schema="action-evidence-v1",source_sha256=g["source"]["sha256"],pose_sha256=g["pose"]["sha256"],
                 producer=asset("producer",b"fixture"),inputs=[asset("visibility",b"mask")],facts=[fact])
    digest=sha256_json(receipt)
    asset(f"evidence/{digest}.json",json.dumps(receipt,sort_keys=True,separators=(",",":")).encode())
    g["action_evidence"] = [dict(fact, source_sha256=digest)]
    record["request_sha256"] = sha256_json(captioner.request(g, MODE))
    compiled = bank.compile_bank(g, MODE, record,root=tmp_path)
    assert "partly occludes" in compiled["prompts"]["P3"]["text"]
    assert all(g["immutable_constraints"][0] in v["text"] for v in compiled["prompts"].values())
    for value in (dict(source_sha256="c" * 64), dict(available_at_inference=False), dict(extra_rgb="target.png")):
        with pytest.raises(ValueError):
            captioner.request(dict(g, action_evidence=[dict(g["action_evidence"][0], **value)]), MODE)
    with pytest.raises(ValueError):
        captioner.request(dict(g, immutable_constraints=["Invent a new scene"]), MODE)
    with pytest.raises(ValueError):
        bank.validate(compiled, dict(g, immutable_constraints=[g["prompt"]]), MODE, root=tmp_path)
    (tmp_path/"visibility").write_bytes(b"changed")
    with pytest.raises(ValueError,match="Changed evidence"):
        bank.validate(compiled,g,MODE,root=tmp_path)
