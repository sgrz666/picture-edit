"""CPU-only contracts: no model, CLI worker, real-data scoring, or training run."""

import csv
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import (
    RLConfigSpec,
    RegionConfigSpec,
    SemanticRLConfig,
    load_config,
    sha256_bytes,
)
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss, spatialflow_alpha
from src.pose_control.qwen21_semantic_rl.strict_spatial import strict_group_credit


ROOT = Path(__file__).resolve().parents[1]


def test_profiles_distinguish_global_proxy_paper_and_calibrated_body():
    from scripts.train.train_semantic_feedback_rl import build_parser, _spatial_options
    from src.pose_control.qwen21_semantic_rl.calibration import validate_body_calibration

    for name in ("global", "region-proxy", "spatialflow", "spatialflow-body"):
        cfg = load_config(ROOT / "configs/semantic_feedback_rl.yaml")
        args = build_parser().parse_args(
            ["spatial-rl", "--manifest", "fixture", "--group-id", "g", "--output", "fixture", "--profile", name]
        )
        with pytest.raises(ValueError, match="pinned"):
            _spatial_options(cfg, args)
        cfg.lora.init_from, cfg.lora.init_sha256 = "fixture", "a" * 64
        _spatial_options(cfg, args)
        assert (cfg.rl.lambda_region == 0) == (name == "global")
        assert (cfg.rl.region_objective == "spatialflow_paper") == name.startswith("spatialflow")
        assert cfg.rl.groups_per_update == 4 and cfg.rl.replay_epochs == 1
        assert not cfg.rl.global_weights.get("overall") and spatialflow_alpha(cfg.rl, 0) == 0.5
        if name.endswith("body"):
            with pytest.raises(ValueError, match="pinned human"):
                validate_body_calibration(cfg)


@pytest.mark.parametrize("objective", ["region_proxy", "spatialflow_paper"])
def test_actual_region_contributions_reconstruct_loss_including_overlap(objective):
    cfg = RLConfigSpec(region_objective=objective, spatialflow_warmup_steps=0)
    x = torch.tensor([[0.1, -0.2, 0.2], [0.0, 0.0, 0.0]], requires_grad=True)
    masks = torch.tensor([[[1.0, 0.5, 0.0], [0.0, 0.5, 0.25]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    results, live = {}, {}
    loss, _ = spatial_policy_loss(
        x,
        torch.zeros_like(x),
        masks,
        torch.tensor([[2.0, -1.0], [1.0, 3.0]]),
        torch.tensor([-0.5, 1.0]),
        cfg=cfg,
        diagnostics=results,
        live_terms=live,
    )
    assert results["region_losses"].sum(1).mean().item() == pytest.approx(loss.item())
    assert not torch.allclose(results["region_losses"], results["raw_region_losses"])
    assert results["region_losses"][1].eq(0).all() and not results["region_losses"].requires_grad
    assert live["contributions"].requires_grad
    assert results["alpha"] == (None if objective == "region_proxy" else 0.5)


def test_gradient_cosine_reports_opposition_and_zero_without_mutating_grad():
    from src.pose_control.qwen21_semantic_rl.gradient_audit import GradientAudit

    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    p.grad = torch.ones_like(p)
    audit = GradientAudit([p])
    audit.add("hand", p.sum())
    audit.add("face", p.sum() * 0)
    audit.add("global", -p.sum())
    report = audit.report()
    assert report["cosines"]["hand vs global"] == pytest.approx(-1)
    assert report["cosines"]["hand vs face"] is None
    assert torch.equal(p.grad, torch.ones_like(p))


def test_failed_judge_blocks_before_replay_even_with_geometry_rewards():
    from src.pose_control.qwen21_semantic_rl.spatial_rl import judge_block_reason

    ok = SimpleNamespace(status="ok", data={"regions": []})
    bad = SimpleNamespace(status="invalid", data=None)
    assert judge_block_reason([bad, bad], "skip_region") == "judge_unusable"
    assert judge_block_reason([bad, ok], "skip_region") is None
    assert judge_block_reason([bad, ok], "skip_group") == "judge_group_incomplete"
    assert judge_block_reason([ok, ok], "skip_group") is None


def test_global_and_regional_signals_can_survive_independently():
    from src.pose_control.qwen21_semantic_rl.spatial_rl import has_policy_signal

    batch = SimpleNamespace(
        global_advantage=torch.tensor([-1.0, 1.0]), advantages=torch.zeros(2, 1), masks=torch.zeros(2, 1, 2)
    )
    cfg = RLConfigSpec(region_objective="spatialflow_paper", spatialflow_warmup_steps=10)
    assert has_policy_signal([batch], cfg, 0)
    batch.global_advantage.zero_()
    assert not has_policy_signal([batch], cfg, 0)
    batch.masks.fill_(1)
    batch.advantages[:, 0] = torch.tensor([-1.0, 1.0])
    assert not has_policy_signal([batch], cfg, 0)
    assert has_policy_signal([batch], cfg, 1)
    assert not has_policy_signal([batch], replace(cfg, lambda_region=0.0), 1)


def test_strict_occlusion_abstains_without_losing_fixed_eligible_missing_penalties():
    anchor = RegionSpec("p1:left_hand", "p1", "left_hand", True, (100, 200, 400, 500))
    refs = [
        {"reference_regions": {anchor.region_id: dict(matched=True, detectable=i != 1, bbox_1000=anchor.bbox)}}
        for i in range(5)
    ]
    items = [(None, "occluded_normal"), (3, "none"), (1, "missing_hand"), (None, "low_resolution"), (4, "none")]
    judgments = [dict(regions={"p1_left_hand": dict(raw_score=s, score=s, raw_error=e)}) for s, e in items]
    g = strict_group_credit([anchor], refs, judgments, hw=(64, 64), cfg=RegionConfigSpec())
    assert g.scores[0].isnan() and not g.masks[0].any()
    assert [row[0] for row in g.reasons] == [
        "occluded_normal",
        "detector_miss",
        "missing_abnormal",
        "unassessable_low_resolution",
        "detected",
    ]
    assert g.stats["valid_counts"] == [4] and g.scores[1:4].eq(0).all()
    assert g.advantages[-1] > 0


def test_online_body_credit_uses_only_verified_defect_and_is_disabled_by_default():
    from src.pose_control.qwen21_semantic_rl.rewards import reward_channels

    spec = RegionSpec("p1:body", "p1", "body", True, (50, 50, 900, 950))
    ref = {spec.region_id: dict(matched=True, detectable=True, bbox_1000=spec.bbox)}
    row = dict(
        region_id=spec.region_id,
        body_part="body",
        score=4,
        confidence=0.9,
        visibility="visible",
        evaluable=True,
        error_type="extra_arm",
        bbox=[510, 330, 660, 490],
    )
    data = dict(regions=[row], overall=1)

    def build(mode):
        return build_spatial_credit([spec], ref, data, hw=(128, 128), cfg=RegionConfigSpec(credit_protocol=mode))

    separated = build("separated")
    assert not separated.masks.any() and separated.scores.isnan().all()
    body = build("localized_body")
    assert body.region_ids == ("p1:body_defect",)
    assert 0 < int((body.masks > 0).sum()) < 32 and body.scores.item() == 0
    report = reward_channels({"judge_face": 0.85, "judge_hand": 0.75, "pose": 0.99}, data, min_confidence=0.5)
    assert report["anatomy_gate"] == "reject" and report["face"] == 0.85 and report["hand"] == 0.75
    row["bbox"] = spec.bbox
    assert not build("localized_body").masks.any()
    row["error_type"] = "none"
    healthy = build("localized_body")
    assert healthy.scores.item() == 1 and not healthy.masks.any()
    row["score"] = 1
    assert build("localized_body").scores.isnan().all()
    assert reward_channels({}, data, min_confidence=0.5)["anatomy_gate"] == "review"
    row.update(error_type="missing_abnormal", visibility="missing_abnormal")
    assert build("localized_body").scores.isnan().all()


def test_candidate_crops_use_only_detected_matches_and_preserve_legacy_inputs():
    from src.pose_control.qwen21_semantic_rl.judge.critique import matched_crops
    from src.pose_control.qwen21_semantic_rl.judge.prompts import ANATOMY_VERSION, PROMPT_VERSION

    row = dict(matched=True, detectable=True, bbox_1000=(100, 200, 400, 450))
    refs = {"hand": row, "unmatched": dict(row, matched=False), "missing": dict(row, detectable=False)}
    assert matched_crops(SimpleNamespace(prompt_version=PROMPT_VERSION), refs) is None
    assert matched_crops(SimpleNamespace(prompt_version=ANATOMY_VERSION), refs) == {"hand": row["bbox_1000"]}


def test_distillation_never_enables_itself_and_unstable_teacher_is_not_a_smoke_request():
    from src.pose_control.qwen21_semantic_rl.single_sample import _distillation_enabled

    cfg = SemanticRLConfig()
    assert not _distillation_enabled(cfg, True)
    cfg.enable_velocity_distillation = True
    assert not _distillation_enabled(cfg, False)
    assert not _distillation_enabled(cfg, "false")
    assert _distillation_enabled(cfg, True)
    cfg.distill.mode = "on_policy"
    assert not _distillation_enabled(cfg, True)
    with pytest.raises(ValueError, match="boolean"):
        load_config(overrides={"enable_velocity_distillation": "false"})


def test_approved_corpus_combines_verified_unique_pairs(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction_data import (
        collect_corrector_data,
        load_correction_data,
        write_correction_data,
    )
    from tests.test_semantic_rl_correction_data import _row

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    row = _row(tmp_path)
    write_correction_data(a, [row])
    write_correction_data(b, [dict(row, case_id="another-case")])
    out = tmp_path / "pool.jsonl"
    assert collect_corrector_data([a, b], out)["rows"] == 1
    assert load_correction_data(out)[0]["source_case_id"] == row["case_id"]


def test_blind_calibration_checks_evidence_and_abstention(tmp_path):
    from src.pose_control.qwen21_semantic_rl.calibration import (
        calibrate,
        validate_body_calibration,
        judge_signature,
    )
    from src.pose_control.qwen21_semantic_rl.judge.prompts import ANATOMY_VERSION

    key, predictions = {}, []
    csv_path = tmp_path / "ratings.csv"
    with csv_path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["blind_id", "region_id", "person_id", "body_part", "visibility", "score", "body_error", "defect_bbox"]
        )
        for i in range(2):
            code = f"case-{i}"
            folder = tmp_path / "blind" / code
            folder.mkdir(parents=True)
            data = code.encode()
            for role in ("source", "pose", "candidate"):
                (folder / (role + ".png")).write_bytes(data)
            key[code] = dict(
                group_id="g",
                candidate_id=code,
                candidate_sha256=sha256_bytes(data),
                source_sha256=sha256_bytes(data),
                pose_sha256=sha256_bytes(data),
                regions={"r": ["p1", "body"]},
            )
            label = "extra_arm" if i else "none"
            score = 1 if i else 4
            w.writerow([code, "r", "p1", "body", "visible", score, label, "[100,100,300,300]" if i else ""])
            item = dict(
                person_id="p1",
                body_part="body",
                region_id="r",
                score=score,
                visibility="visible",
                confidence=0.9,
                evaluable=True,
                error_type=label,
                bbox=[100, 100, 300, 300],
            )
            predictions.append(
                dict(
                    group_id="g",
                    candidate_id=code,
                    repeat_index=0,
                    result=dict(status="ok", rubric_sha="x", data=dict(regions=[item])),
                )
            )
    files = {
        "blind_key.json": json.dumps(key),
        "judgments.jsonl": "\n".join(map(json.dumps, predictions)),
        "rubrics.jsonl": json.dumps(dict(group_id="g", result=dict(sha256="x"))),
    }
    for name, value in files.items():
        (tmp_path / name).write_bytes(value.encode())
    cfg = SemanticRLConfig()
    cfg.judge.model_revision = "fixture"
    meta = dict(
        gate={"passed": True},
        failure=None,
        mock=False,
        missing_rows=0,
        prompt_version=ANATOMY_VERSION,
        model=cfg.judge.model,
        backend=cfg.judge.backend,
        model_revision="fixture",
        manifest_sha256="a" * 64,
        min_confidence=0.5,
        request_settings={"mode": 3},
        judge_signature=judge_signature(cfg),
        evidence_sha256={k: sha256_bytes(v.encode()) for k, v in files.items()},
    )
    (tmp_path / "study.json").write_text(json.dumps(meta))
    assert not calibrate(tmp_path, csv_path)["approved"]
    report = calibrate(tmp_path, csv_path, dict(min_per_class=1, precision=0.8, recall=0.8, mean_iou=0.5))
    assert report["approved"] and report["parts"]["body"]["kappa"] == 1
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    cfg.region = replace(
        cfg.region,
        credit_protocol="localized_body",
        calibration_path=str(path),
        calibration_sha256=sha256_bytes(path.read_bytes()),
    )
    validate_body_calibration(cfg)
    train = tmp_path / "train.json"
    train.write_text(
        json.dumps(dict(manifest_sha256="b" * 64, groups=[{"source": {"sha256": sha256_bytes(data)}}]))
    )
    with pytest.raises(ValueError, match="Calibration data"):
        validate_body_calibration(cfg, [train])
    cfg.judge.model_revision = "other"
    with pytest.raises(ValueError, match="not approved"):
        validate_body_calibration(cfg)
    (tmp_path / "judgments.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Changed study"):
        calibrate(tmp_path, csv_path)


def test_localized_body_group_control_supplies_variance_but_never_a_whole_person_mask():
    anchor = RegionSpec("p1:body", "p1", "body", True, (0, 0, 900, 900))
    candidates = [
        {"reference_regions": {anchor.region_id: dict(matched=True, detectable=True, bbox_1000=anchor.bbox)}}
    ] * 4

    def judgment(errors, box):
        return dict(regions={"p1_body": dict(score=1 if errors else 4, errors=errors)}, boxes={"p1_body": box})

    rows = [judgment(["extra_leg"], (600, 500, 900, 600))] + [judgment([], anchor.bbox)] * 3
    g = strict_group_credit(
        [anchor], candidates, rows, hw=(128, 128), cfg=RegionConfigSpec(credit_protocol="localized_body")
    )
    assert g.names == ["p1:body_defect"] and g.stats["active_regions"] == [True]
    assert g.masks[0].any() and not g.masks[1:].any() and g.advantages[0, 0] < 0
    assert not g.advantages[1:].any()


def test_new_judge_schema_does_not_mutate_legacy_and_rejects_wrong_part():
    from src.pose_control.qwen21_semantic_rl.judge.schema import critique_schema, validate_critique
    from tests.test_semantic_rl_judge import _critique

    def errors(new):
        return critique_schema(new)["properties"]["regions"]["items"]["properties"]["error_type"]["enum"]

    assert "extra_leg" in errors(True) and "extra_leg" not in errors(False)
    record = _critique()
    record["regions"][0]["error_type"] = "extra_leg"
    with pytest.raises(ValueError, match="body region"):
        validate_critique(record)


def test_holdout_rejects_shared_note_or_asset(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import single_sample

    def load(path, cfg):
        return (
            {"provenance": {"note_id": path[0]}, "manifest_sha256": "validated"},
            {"group_id": path, "source": {"sha256": path[1]}},
            None,
        )

    monkeypatch.setattr(single_sample, "load_condition", load)
    assert single_sample._holdout_hash("ab", "cd", None) == "validated"
    for arg in ("cb", "ad", "ab"):
        with pytest.raises(ValueError, match="overlaps"):
            single_sample._holdout_hash("ab", arg, None)


def test_legacy_config_signature_keeps_original_shape():
    cfg = SemanticRLConfig()
    data = cfg.to_dict()
    assert "credit_protocol" not in data["region"] and "gradient_diagnostics" not in data["rl"]
    assert load_config(overrides=data).signature() == cfg.signature()


def test_actual_transition_audit_does_not_change_backward(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import spatial_rl
    from src.pose_control.qwen21_semantic_rl.gradient_audit import GradientAudit

    p = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
    row = SimpleNamespace(step_index=1, old_log_prob_tokens=p.detach().reshape(1, 2))
    rollout = SimpleNamespace(replay=[row], seed=42, noise_level=0.7)
    batch = spatial_rl.SpatialBatch(
        SimpleNamespace(prompt_embeds=torch.zeros(1)),
        [rollout],
        torch.tensor([[[1.0, 0.0]]]),
        torch.ones(1, 1),
        torch.tensor([-1.0]),
        region_ids=("p1:left_hand",),
        reward_probes={"pose": torch.tensor([1.0])},
    )
    monkeypatch.setattr(spatial_rl, "replay_transition", lambda *a, **kw: (p.reshape(1, 2), p, 1.0))
    cfg = SemanticRLConfig()
    cfg.rl.gradient_diagnostics = True
    diagnostics = []
    (terms,) = list(
        spatial_rl.iter_spatial_transition_losses(
            None, [batch], cfg=cfg, rollout_policy="p", update_index=5, first_epoch=True, diagnostics=diagnostics
        )
    )
    audit = GradientAudit([p])
    audit.transition(terms, batch, cfg.rl, 1)
    assert p.grad is None
    assert audit.report()["cosines"]["regional/hand vs global"] < 0
    assert audit.report()["cosines"]["global vs isolated/pose"] == pytest.approx(-1)
    assert diagnostics[0]["region_loss"] == pytest.approx(sum(diagnostics[0]["region_losses"]))
    terms.region.backward()
    assert p.grad.tolist() == [-1.0, 0.0]


def test_review_queue_requires_explicit_external_worker(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(ROOT / "experiments/xiaohongshu-dual-single-sample-closed-loop-rollout/scripts")
    )
    from agy_queue import worker
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    queue = FileJobQueue(tmp_path / "queue.sqlite3")
    token = queue.enqueue("judge", {"task": "not-a-review"})
    with pytest.raises(ValueError, match="external"):
        worker(queue, "fixture")
    assert queue.get(token)["status"] == "pending"


def test_cli_review_verifies_bound_inputs_ranking_and_receipt(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(ROOT / "experiments/xiaohongshu-dual-single-sample-closed-loop-rollout/scripts")
    )
    import agy_queue as review
    from agy_group import IDS
    from src.pose_control.qwen21_semantic_rl.config import sha256_json
    from src.pose_control.qwen21_semantic_rl.judge.strict import PARTS

    files = {f"{n}.png": bytes([n]) for n in range(18)}
    schema = review.group_schema()
    manifest = dict(
        schema=sha256_json(schema), inputs="fixture", files={n: sha256_bytes(data) for n, data in files.items()}
    )
    review.write(tmp_path / "schema.json", schema)
    review.write(tmp_path / "manifest.json", manifest)
    folder = tmp_path / "hydrogen"
    folder.mkdir()
    model = review.MODELS["hydrogen"]
    receipt = dict(
        requested=model,
        init=dict(model=model),
        code=0,
        status="SUCCESS",
        num_turns=1,
        effort="high",
        unchanged=True,
        session_sha="a" * 64,
        calls={"0": dict(tool="view_file", state="DONE", files=list(files))},
    )
    review.write(folder / "metrics.json", receipt)
    candidate = {}
    for stage, parts in PARTS.items():
        candidate[stage] = {}
        for name in parts:
            row = dict(score=4, error="none", evidence="fixture")
            if stage != "preserve":
                row["bbox"] = [200, 300, 400, 500]
            if stage == "structure":
                row.update(legs=2, arms=2)
            candidate[stage][name] = row
    candidate["structure"].update(orphan_legs=0, orphan_arms=0)
    candidate["preserve"]["overall"] = 4
    ranking = list(IDS.values())
    response = dict(candidates=[dict(candidate, id=key) for key in ranking], ranking=ranking)
    review.write(folder / "response.json", response)
    binding = sha256_json(manifest)
    assert review.verify(tmp_path, "hydrogen", files, binding)["count"] == 8
    with pytest.raises(ValueError, match="Unbound"):
        review.verify(tmp_path, "hydrogen", {**files, "0.png": b"changed"}, binding)
    with pytest.raises(ValueError, match="ranking"):
        review.decode(dict(response, ranking=ranking[1:]))
    with pytest.raises(ValueError, match="unverified files"):
        review.check_session(dict(receipt, calls={}), files, "hydrogen")
