"""Offline regressions for the 1351 score conflict and frozen 1344 scoring."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
import torch
from src.pose_control.qwen21_semantic_rl.config import load_config,sha256_json
from src.pose_control.qwen21_semantic_rl.judge.group_reward import (
    build_group_workspace,validate_tool_events,validate_group_response,GroupRewardJudge)
from src.pose_control.qwen21_semantic_rl.judge.group_reward.comparison import compare_signals
from src.pose_control.qwen21_semantic_rl.judge.group_reward.repair import score_issues,apply_patch
from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
from src.pose_control.qwen21_semantic_rl.spatial_rl import check_group_training,scoring_client
from tests.test_semantic_rl_group_reward import (
    _dual_anchors,_make_asset,_matched_for_anchors,_make_valid_group_response,_make_cli_events)


def config():
    return load_config(Path(__file__).resolve().parents[1]/"configs/semantic_feedback_rl_group_reward.yaml")


@pytest.fixture
def ws(tmp_path):
    anchors=_dual_anchors()
    return build_group_workspace(tmp_path/"group",group_id="fixture",original_prompt="Hold hands",
        source=_make_asset(tmp_path,"source",(60,10,25)),pose=_make_asset(tmp_path,"pose",(70,110,80)),
        candidate_assets=[_make_asset(tmp_path,f"asset{i}",(15+i,50,120)) for i in range(8)],
        anchors=anchors,matched_references=[_matched_for_anchors(anchors)]*8,hw=(320,256),
        policy_version="frozen",person_count=2,order_mode="original",freeze_files=False,
        allow_roi_recheck=True,max_roi_reads=1)


def test_rollout_only_does_not_bypass_training_gate():
    cfg=config()
    with pytest.raises(ValueError,match="parent"):
        check_group_training(cfg)
    cfg.lora.init_from,cfg.lora.init_sha256="test","a"*64
    with pytest.raises(ValueError,match="trust limits"):
        check_group_training(cfg)
    cfg.rl.trust_limits={"max_kl":.01,"lr_factor":.5}
    cfg.validate()
    check_group_training(cfg)
    cfg.judge.model="gemini-4-hydrogen-xhigh"
    with pytest.raises(ValueError,match="matching group"):
        cfg.validate()
    cfg.judge.model_revision=cfg.judge.model+"@agy-1.5.30"
    cfg.judge.reasoning_effort="xhigh"
    cfg.validate()
    assert scoring_client(cfg).backend.revision==cfg.judge.model_revision


def test_roi_budget_counts_duplicate_reads(ws):
    required=ws.manifest["required_files"]
    optional=ws.manifest["optional_files"]
    def validate(extra):
        events=_make_cli_events(ws.judge_workspace,ws.manifest,{},files_to_read=required+extra)
        return validate_tool_events(events,expected_model="gemini-4-hydrogen-xhigh",expected_effort="xhigh",
            workspace_root=ws.judge_workspace,manifest=ws.manifest,max_roi_reads=1)
    assert len(validate(optional[:1]).optional_files_read)==1
    with pytest.raises(BackendError,match="duplicate"):
        validate(optional[:1]*2)
    with pytest.raises(BackendError,match="budget"):
        validate(optional[:2])


def test_no_ranking_of_unassessable_interaction(ws):
    data=_make_valid_group_response(ws.manifest)
    next(r for r in data["candidates"][0]["regions"] if r["body_part"]=="interaction").update(
        evaluable=False,visibility="insufficient_evidence",score=None,score_distribution=None,error_type="unassessable")
    with pytest.raises(ValueError,match="unevaluable"):
        validate_group_response(data,ws.manifest)


def test_patch_only_invalid_numbers_preserves_evidence_and_total_usage(ws,tmp_path):
    cfg=config().judge
    cfg.cache_root=str(tmp_path/"cache")
    cfg.group_reward.allow_roi_recheck=True
    cfg.group_reward.max_roi_reads=1
    original=_make_valid_group_response(ws.manifest)
    candidate=original["candidates"][2]
    body=next(r for r in candidate["regions"] if r["region_id"]=="p1:body")
    body.update(severity="severe",error_type="extra_leg",score=2,score_distribution={"0":0,"1":20,"2":80,"3":0,"4":0})
    candidate["anatomy_diagnosis"]["severe_anatomy_defect"]=True
    issues=score_issues(original)
    assert set(issues)=={"C03.p1:body","C03.overall"}
    patch={"patch":{k:dict(score=1,distribution={"0":25,"1":75,"2":0,"3":0,"4":0}) for k in issues}}
    tampered=deepcopy(patch)
    tampered["patch"]["C03.p1:body"]["evidence"]="other"
    with pytest.raises(ValueError):
        apply_patch(original,issues,tampered)
    class Runner:
        cli_version="fixture"
        def resolve_executable(self):return "agy","a"*64
        def run_once(self,workspace,**kwargs):
            events=_make_cli_events(ws.judge_workspace,ws.manifest,original,model=cfg.model,effort=cfg.reasoning_effort)
            return events,0,20.,ws.judge_workspace
        def numeric_patch(self,errors):
            assert errors==issues
            return SimpleNamespace(usage={"total_tokens":200},duration_seconds=1.,raw_result_payload=patch,session_sha256="b"*64)
    judge=GroupRewardJudge(cfg,runner=Runner())
    result=judge.evaluate_group(ws)
    assert result.status=="ok" and result.attempts==1 and result.usage["total_tokens"]==54200
    assert result.validated_response==apply_patch(original,issues,patch)
    assert result.raw_response==original and body["score"]==2
    assert result.validated_response["candidates"][2]["regions"][3]["bbox"]==body["bbox"]
    assert (ws.judge_results/"repair_attempt_01.json").exists()
    assert json.loads((ws.judge_results/"response_attempt_01.json").read_bytes())==original


def test_threshold_sensitivity_is_offline_and_not_a_rank_override():
    integer=torch.tensor([[1.],[.75]]+[[1.]]*6)
    expected=torch.tensor([[.9125],[.7875],[.9125],[.9125],[.9125],[.8875],[.8875],[.9125]])
    comp=compare_signals(integer,expected,integer,None,["p2:face"],min_valid=4,floors=[.05,.03])
    assert comp["0.05"]["E1_group_integer"]["active_regions"]==1
    assert comp["0.05"]["E2_group_expected"]["active_regions"]==0
    assert comp["0.05"]["E4_expected_plus_rank_0.2"]["active_regions"]==0
    assert comp["0.03"]["E2_group_expected"]["nonzero_adv_entries"]==8
    assert sha256_json(comp)


def test_group_config_has_no_uncalibrated_kl_threshold():
    cfg = config()
    assert cfg.rl.trust_limits is None
    assert cfg.region.credit_protocol == "separated"


def test_score_rollout_hash_binding_and_heatmap_rebuild(tmp_path):
    from PIL import Image
    from src.pose_control.qwen21_semantic_rl.conditioning import condition_digest
    from src.pose_control.qwen21_semantic_rl.config import sha256_bytes
    from src.pose_control.qwen21_semantic_rl.score_rollout import verify_rollout
    from src.pose_control.qwen21_semantic_rl.spatial_rl import render_saved_advantage

    cfg = config()
    cfg.rl.group_size = 2
    cfg.judge.group_size = 2
    cfg.rl.steps = 2
    cfg.lora.init_from = "parent.safetensors"
    cfg.lora.init_sha256 = "a" * 64
    cfg.enable_spatial_rl = False
    cfg.train_lora = False

    hw = [64, 64]
    valid_rect = [0, 0, 48, 64]
    src_sha, pose_sha = "1" * 64, "2" * 64
    group = {
        "group_id": "g-test",
        "hw": hw,
        "prompt": "Hold hands",
        "target_people": [{}],
        "source": {"sha256": src_sha, "upload_class": "synthetic_qwen_t2i"},
        "pose": {"sha256": pose_sha},
    }
    refs = [
        {"role": "source", "sha256": src_sha, "token_hw": [4, 4]},
        {"role": "pose", "sha256": pose_sha, "token_hw": [4, 4]},
    ]
    cond_sha = condition_digest(
        "Hold hands", cfg.base_manifest_sha256, hw, [(r["role"], r["sha256"], r["token_hw"]) for r in refs], "bf16"
    )
    cond = {
        "prompt": "Hold hands",
        "base_manifest_sha256": cfg.base_manifest_sha256,
        "target_hw": hw,
        "references": refs,
        "dtype": "bf16",
        "condition_sha256": cond_sha,
    }
    lora = {"init_sha256": cfg.lora.init_sha256}
    policy = sha256_json({"base_manifest_sha256": cfg.base_manifest_sha256, "dtype": "bf16", "lora": lora})

    roll_dir = tmp_path / "rollout"
    roll_dir.mkdir()
    entries = []
    for i in range(2):
        cdir = roll_dir / f"{i:04d}"
        cdir.mkdir()
        canvas = Image.new("RGB", (64, 64), (40 + i * 30, 80, 120))
        exported = canvas.crop(valid_rect)
        canvas.save(cdir / "image.canvas.png")
        exported.save(cdir / "image.png")
        (cdir / "trajectory.pt").write_bytes(b"traj-" + str(i).encode())
        c_sha = sha256_bytes((cdir / "image.canvas.png").read_bytes())
        e_sha = sha256_bytes((cdir / "image.png").read_bytes())
        t_sha = sha256_bytes((cdir / "trajectory.pt").read_bytes())
        rec = {
            "condition": cond,
            "policy_version": policy,
            "seed": cfg.seed + i,
            "initial_noise_sha256": f"{i}" * 64,
            "output_hw": [64, 48],
            "valid_rect": valid_rect,
            "image": {"path": "image.png", "sha256": e_sha},
            "canvas_image": {"path": "image.canvas.png", "sha256": c_sha},
            "trajectory": {"path": "trajectory.pt", "sha256": t_sha},
            "schedule": {"sde_steps": [1], "timesteps": [900, 450]},
            "replay_steps": 1,
            "noise_level": cfg.rl.noise_level,
        }
        (cdir / "rollout.json").write_text(json.dumps(rec), encoding="utf-8")
        entries.append({"record": f"{i:04d}/rollout.json", "seed": cfg.seed + i, "image_sha256": e_sha})

    run_doc = {
        "schema": "semantic_rl_group_v1",
        "group_size": 2,
        "output_hw": [64, 48],
        "target_canvas": {"canvas_hw": hw, "valid_rect": valid_rect},
        "base_manifest_sha256": cfg.base_manifest_sha256,
        "policy_version": policy,
        "lora": lora,
        "condition": cond,
        "sde_steps": [1],
        "max_first_replay_abs_ratio_minus_one": 0.0,
        "rollouts": entries,
    }
    (roll_dir / "run.json").write_text(json.dumps(run_doc), encoding="utf-8")

    frozen = verify_rollout(roll_dir, group, cfg)
    assert frozen.policy == policy and len(frozen.assets) == 2

    # Tampering trajectory.pt must fail verify_rollout immediately.
    traj_path = roll_dir / "0000" / "trajectory.pt"
    orig_traj = traj_path.read_bytes()
    traj_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_rollout(roll_dir, group, cfg)
    traj_path.write_bytes(orig_traj)

    # Heatmap reconstruction from saved score-rollout group artifacts.
    group_dir = tmp_path / "group"
    group_dir.mkdir()
    for i in range(2):
        frozen.copy_candidate(i, group_dir)
    scores = torch.tensor([[0.25], [0.90]], dtype=torch.float32)
    masks = torch.ones((2, 1, 16), dtype=torch.float32)
    rank_rewards = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    fusion_severe = torch.tensor([[False], [False]], dtype=torch.bool)
    torch.save(
        {"scores": scores, "masks": masks, "rank_rewards": rank_rewards, "fusion_severe": fusion_severe},
        group_dir / "credit.pt",
    )
    credit_doc = {
        "schema": "semantic_rl_credit_v1",
        "config_signature": cfg.signature(),
        "condition_sha256": cond_sha,
        "policy_version": policy,
        "credit_sha256": sha256_bytes((group_dir / "credit.pt").read_bytes()),
        "region_statistics": {"suppressed": [[False], [False]]},
        "candidates": [{"candidate": "0000"}, {"candidate": "0001"}],
    }
    (group_dir / "credit.json").write_text(json.dumps(credit_doc), encoding="utf-8")
    cfg.region.min_valid = 2
    (group_dir / "credit.json").write_text(
        json.dumps({**credit_doc, "config_signature": cfg.signature()}), encoding="utf-8"
    )
    out_png = tmp_path / "rebuilt_adv.png"
    stats = render_saved_advantage(group_dir, out_png, cfg)
    assert out_png.is_file() and stats["active_regions"] == [True]

    # Tampered credit.pt must be rejected by render_saved_advantage.
    (group_dir / "credit.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA256"):
        render_saved_advantage(group_dir, tmp_path / "rebuilt_adv2.png", cfg)


def test_group_training_trust_gate_rejects_and_rolls_back_lora(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import spatial_rl as srl
    from src.pose_control.qwen21_semantic_rl.config import RLConfigSpec

    cfg = config()
    cfg.rl = RLConfigSpec(
        group_size=2,
        groups_per_update=1,
        post_update_samples=2,
        replay_epochs=1,
        trust_limits={"max_kl": 0.01, "lr_factor": 0.5},
        lambda_region=1.0,
        lambda_global=0.5,
        beta_kl=0.0,
        gradient_diagnostics=False,
    )
    weight = torch.nn.Parameter(torch.tensor([1.0, -0.5], dtype=torch.float32))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    row0 = SimpleNamespace(step_index=0, old_log_prob_tokens=torch.zeros(1, 4), idx=0)
    row1 = SimpleNamespace(step_index=0, old_log_prob_tokens=torch.zeros(1, 4), idx=1)
    rollouts = [
        SimpleNamespace(seed=42, noise_level=0.7, replay=[row0]),
        SimpleNamespace(seed=43, noise_level=0.7, replay=[row1]),
    ]
    cond = SimpleNamespace(prompt_embeds=torch.zeros(1, 1))
    batch = srl.SpatialBatch(
        condition=cond,
        rollouts=rollouts,
        masks=torch.ones(2, 1, 4),
        advantages=torch.tensor([[-1.0], [1.0]]),
        global_advantage=torch.tensor([-1.0, 1.0]),
        region_ids=("p1:left_hand",),
        audit_means={(0, 0): (torch.zeros(1, 4, 2), 1.0), (1, 0): (torch.zeros(1, 4, 2), 1.0)},
    )

    def fake_replay(_transformer, _cond, row_arg, _policy, *, noise_level):
        scale = 1.0 if row_arg.idx == 0 else -0.5
        logp = (weight[row_arg.idx] - scale) * torch.ones(1, 4)
        mean = weight.view(1, 1, 2).expand(1, 4, 2)
        return logp, mean, 1.0

    monkeypatch.setattr(srl, "replay_transition", fake_replay)

    def _audit_report(kl_val):
        return {
            "records": [
                {
                    "kl": kl_val,
                    "token_ratio_min": 1.0,
                    "token_ratio_max": 1.0,
                    "sequence_ratio": 1.0,
                    "token_clip_fraction": 0.0,
                    "regions": {"p1:left_hand": {"ratio": 1.0}},
                }
            ]
        }

    # Reject when post-update KL exceeds trust_limits.
    monkeypatch.setattr(srl, "post_update_audit", lambda *_a, **_kw: _audit_report(0.05))
    before = weight.detach().clone()
    log_reject = srl.update_spatial_policy(
        None, optimizer, [batch], cfg=cfg, active=[weight], rollout_policy="p", update_index=0, first_epoch=True
    )
    assert log_reject["accepted"] is False
    assert log_reject["rejected_by"] == ["kl"]
    assert torch.equal(weight.detach(), before)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)

    # Accept when post-update KL is within trust_limits.
    monkeypatch.setattr(srl, "post_update_audit", lambda *_a, **_kw: _audit_report(0.002))
    log_accept = srl.update_spatial_policy(
        None, optimizer, [batch], cfg=cfg, active=[weight], rollout_policy="p", update_index=0, first_epoch=True
    )
    assert log_accept["accepted"] is True
    assert not torch.equal(weight.detach(), before)


def test_group_reward_localized_body_linkage():
    from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    body_spec = RegionSpec("p2:body", "p2", "body", True, (450, 450, 920, 940))
    hand_spec = RegionSpec("p1:right_hand", "p1", "right_hand", True, (180, 330, 245, 395))
    refs = {
        "p2:body": {"matched": True, "detectable": True, "bbox_1000": [450, 450, 920, 940]},
        "p1:right_hand": {"matched": True, "detectable": True, "bbox_1000": [180, 330, 245, 395]},
    }
    cfg = RegionConfigSpec(credit_protocol="localized_body")

    # Clean group body with null bbox (imputed from anchor) becomes anatomy_control with zero mask;
    # clean defect-free hand (score>=3, error_type=none) binds to candidate's own detected SDPose prior;
    # defective hand with imputed bbox still strictly returns judge_box_missing.
    clean_critique = {
        "regions": [
            {
                "region_id": "p2:body",
                "body_part": "body",
                "score": 4,
                "confidence": 0.95,
                "visibility": "visible",
                "evaluable": True,
                "error_type": "none",
                "bbox": [450, 450, 920, 940],
                "bbox_imputed_from_anchor": True,
            },
            {
                "region_id": "p1:right_hand",
                "body_part": "right_hand",
                "score": 4,
                "confidence": 0.95,
                "visibility": "visible",
                "evaluable": True,
                "error_type": "none",
                "bbox": [180, 330, 245, 395],
                "bbox_imputed_from_anchor": True,
            },
        ]
    }
    clean_credit = build_spatial_credit((body_spec, hand_spec), refs, clean_critique, hw=(128, 128), cfg=cfg)
    assert clean_credit.region_ids == ("p2:body_defect", "p1:right_hand")
    assert clean_credit.reasons["p2:body_defect"] == "anatomy_control"
    assert clean_credit.scores[0].item() == 1.0 and not clean_credit.masks[0].any()
    assert clean_credit.reasons["p1:right_hand"] == "candidate_prior_clean"
    assert clean_credit.scores[1].item() == 1.0 and clean_credit.masks[1].any()

    # Defective hand with imputed bbox MUST still be rejected as judge_box_missing.
    missing_defect_box = {
        "regions": [
            {
                "region_id": "p1:right_hand",
                "body_part": "right_hand",
                "score": 2,
                "confidence": 0.9,
                "visibility": "visible",
                "evaluable": True,
                "error_type": "fused_fingers",
                "bbox": [180, 330, 245, 395],
                "bbox_imputed_from_anchor": True,
            },
        ]
    }
    miss_credit = build_spatial_credit((hand_spec,), refs, missing_defect_box, hw=(128, 128), cfg=cfg)
    assert miss_credit.reasons["p1:right_hand"] == "judge_box_missing" and miss_credit.scores[0].isnan()

    # Defective body preserving group_error_type="missing_leg" under missing_abnormal localizes cleanly.
    defect_critique = {
        "regions": [
            {
                "region_id": "p2:body",
                "body_part": "body",
                "score": 0,
                "confidence": 0.95,
                "visibility": "missing_abnormal",
                "evaluable": True,
                "error_type": "missing_abnormal",
                "group_error_type": "missing_leg",
                "bbox": [610, 580, 795, 665],
                "bbox_imputed_from_anchor": False,
            },
        ]
    }
    defect_credit = build_spatial_credit((body_spec,), refs, defect_critique, hw=(128, 128), cfg=cfg)
    assert defect_credit.reasons["p2:body_defect"] == "localized_body_defect"
    assert defect_credit.scores[0].item() == 0.0 and defect_credit.masks[0].any()


def test_independent_group_calibration_workflow_and_legacy_rejection(ws, tmp_path):
    import csv
    from dataclasses import replace
    from src.pose_control.qwen21_semantic_rl.calibration import (
        GROUP_SCHEMA,
        SCHEMA,
        calibrate_group,
        validate_body_calibration,
    )
    from src.pose_control.qwen21_semantic_rl.config import sha256_bytes

    cfg = config()
    cfg.region = replace(cfg.region, credit_protocol="localized_body")
    # 1. Missing calibration in group_workspace mode is rejected.
    with pytest.raises(ValueError, match="independent group calibration"):
        validate_body_calibration(cfg)

    # 2. Legacy per-candidate calibration report is STILL strictly rejected in group_workspace mode.
    legacy_path = tmp_path / "legacy_cal.json"
    legacy_path.write_text(json.dumps({"schema": SCHEMA, "approved": True}), encoding="utf-8")
    cfg.region = replace(
        cfg.region,
        calibration_path=str(legacy_path),
        calibration_sha256=sha256_bytes(legacy_path.read_bytes()),
    )
    with pytest.raises(ValueError, match="per-candidate approval cannot transfer"):
        validate_body_calibration(cfg)

    # 3. Build a verified frozen group directory + complete human ratings CSV.
    resp = _make_valid_group_response(ws.manifest)
    # Mark C01 p1:body with a real localized extra_arm defect, others clean.
    c1_body = next(r for r in resp["candidates"][0]["regions"] if r["region_id"] == "p1:body")
    c1_body.update(error_type="extra_arm", severity="severe", score=1, bbox=[200, 300, 320, 420])
    (ws.judge_results / "response_validated.json").write_text(json.dumps(resp), encoding="utf-8")
    metrics = {
        "status": "ok",
        "group_id": ws.group_id,
        "model": cfg.judge.model,
        "reasoning_effort": cfg.judge.reasoning_effort,
        "cli_version": "agy-1.5.30",
        "protocol_version": cfg.judge.group_reward.protocol,
        "required_files_read_count": len(ws.manifest["required_files"]),
        "required_files_expected_count": len(ws.manifest["required_files"]),
        "validation_warnings": [],
        "ranking_conflicts": [],
    }
    (ws.judge_results / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    csv_path = tmp_path / "group_ratings.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_id", "candidate_id", "region_id", "person_id", "body_part", "visibility", "score", "body_error", "defect_bbox"])
        for c in resp["candidates"]:
            for r in c["regions"]:
                is_pos = c["candidate_id"] == "C01" and r["region_id"] == "p1:body"
                w.writerow([
                    ws.group_id,
                    c["candidate_id"],
                    r["region_id"],
                    r["person_id"],
                    r["body_part"],
                    "visible",
                    "1" if is_pos else "4",
                    "extra_arm" if is_pos else ("none" if r["body_part"] == "body" else ""),
                    json.dumps([200, 300, 320, 420]) if is_pos else "",
                ])

    # Match ROI config between workspace and cfg before calibrating.
    cfg.judge.group_reward.allow_roi_recheck = True
    cfg.judge.group_reward.max_roi_reads = 1
    # Unthresholded calibration cannot be approved.
    unapproved = calibrate_group([ws.group_dir], csv_path, limits=None, cfg=cfg)
    assert unapproved["schema"] == GROUP_SCHEMA and unapproved["approved"] is False

    approved = calibrate_group(
        [ws.group_dir],
        csv_path,
        limits={"min_per_class": 1, "precision": 0.8, "recall": 0.8, "mean_iou": 0.5},
        cfg=cfg,
        manifest_sha256s=["c" * 64],
    )
    assert approved["approved"] is True
    assert approved["anatomy"]["precision"] == 1.0 and approved["anatomy"]["recall"] == 1.0
    cal_path = tmp_path / "group_cal.json"
    cal_path.write_text(json.dumps(approved), encoding="utf-8")
    cfg.region = replace(
        cfg.region,
        calibration_path=str(cal_path),
        calibration_sha256=sha256_bytes(cal_path.read_bytes()),
    )
    validate_body_calibration(cfg)

    # Overlapping training manifest asset must be rejected.
    train_manifest = tmp_path / "train_manifest.json"
    train_manifest.write_text(
        json.dumps({"manifest_sha256": "d" * 64, "groups": [{"source": {"sha256": approved["asset_hashes"][0]}}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Calibration data cannot be used"):
        validate_body_calibration(cfg, [train_manifest])

    # Changing group ROI setting invalidates judge signature.
    cfg.judge.group_reward.max_roi_reads = 0
    with pytest.raises(ValueError, match="not approved"):
        validate_body_calibration(cfg)


def test_offline_localized_body_cost_simulation_and_tamper_rejection(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import sha256_bytes
    from src.pose_control.qwen21_semantic_rl.judge.group_reward import BODY_COST_SIM_SCHEMA, simulate_localized_body_cost

    gdir = tmp_path / "group"
    (gdir / "judge_results").mkdir(parents=True)
    (gdir / "private").mkdir(parents=True)
    policy = "p" * 64
    # 2 candidates, 2 regions (p1:left_hand, p2:body), 128x128 -> 8x8=64 tokens
    masks = torch.zeros((2, 2, 64), dtype=torch.float32)
    scores = torch.tensor([[float("nan"), float("nan")], [float("nan"), float("nan")]], dtype=torch.float32)
    torch.save({"scores": scores, "masks": masks}, gdir / "credit.pt")
    pt_sha = sha256_bytes((gdir / "credit.pt").read_bytes())

    ref_body = {"matched": True, "detectable": True, "bbox_1000": [400, 400, 900, 950]}
    credit = {
        "group_id": "sim-group",
        "policy_version": policy,
        "hw": [128, 128],
        "region_ids": ["p1:left_hand", "p2:body"],
        "region_statistics": {"active_regions": [False, False]},
        "advantage": [[0.0, 0.0], [0.0, 0.0]],
        "credit_sha256": pt_sha,
        "candidates": [
            {
                "candidate": "0000",
                "candidate_id": "0000",
                "region_eligibility": {"p1:left_hand": "judge_box_missing", "p2:body": "anatomy_gate_only"},
                "reference_regions": {"p2:body": ref_body},
                "critique": {
                    "data": {
                        "regions": [
                            {
                                "region_id": "p2:body",
                                "body_part": "body",
                                "score": 1,
                                "evaluable": True,
                                "visibility": "visible",
                                "error_type": "extra_arm",
                                "bbox": [600, 580, 720, 680],
                                "bbox_imputed_from_anchor": False,
                            }
                        ]
                    }
                },
            },
            {
                "candidate": "0001",
                "candidate_id": "0001",
                "region_eligibility": {"p1:left_hand": "judge_box_missing", "p2:body": "anatomy_gate_only"},
                "reference_regions": {"p2:body": ref_body},
                "critique": {
                    "data": {
                        "regions": [
                            {
                                "region_id": "p2:body",
                                "body_part": "body",
                                "score": 0,
                                "evaluable": True,
                                "visibility": "missing_abnormal",
                                "error_type": "missing_abnormal",
                                "bbox": [620, 600, 760, 700],
                                "bbox_imputed_from_anchor": False,
                            }
                        ]
                    }
                },
            },
        ],
    }
    (gdir / "credit.json").write_text(json.dumps(credit), encoding="utf-8")
    (gdir / "judge_results" / "metrics.json").write_text(
        json.dumps({"status": "ok", "group_id": "sim-group", "policy_version": policy}), encoding="utf-8"
    )
    (gdir / "private" / "candidate_mapping.json").write_text(
        json.dumps(
            {
                "policy_version": policy,
                "mapping": {
                    "C01": {"true_index": 0, "seed": 42},
                    "C02": {"true_index": 1, "seed": 43},
                },
            }
        ),
        encoding="utf-8",
    )

    strict_rep = simulate_localized_body_cost(gdir, global_advantages=[1.2, 0.8], include_missing_abnormal_body=False)
    assert strict_rep["schema"] == BODY_COST_SIM_SCHEMA and strict_rep["offline_simulation_only"] is True
    assert strict_rep["requires_independent_group_calibration"] is True
    c0, c1 = strict_rep["candidates"]
    # Candidate 0 (extra_arm) flips from positive-global reinforcement to localized penalty.
    assert c0["seed"] == 42 and c0["baseline_separated_grad"]["defect_reinforcing_tokens"] > 0
    assert c0["simulated_localized_body_grad"]["defect_reinforcing_tokens"] == 0
    assert c0["simulated_localized_body_grad"]["defect_grad_sum"] > 0
    # Candidate 1 (generic missing_abnormal) is unassessable in strict mode, localized in diagnostic mode.
    assert c1["body_regions"][0]["reason"] == "anatomy_unassessable"

    diag_rep = simulate_localized_body_cost(gdir, global_advantages=[1.2, 0.8], include_missing_abnormal_body=True)
    assert diag_rep["candidates"][1]["body_regions"][0]["reason"] == "localized_body_defect"
    assert diag_rep["candidates"][1]["simulated_localized_body_grad"]["defect_reinforcing_tokens"] == 0
    assert diag_rep["candidates"][1]["simulated_localized_body_grad"]["defect_grad_sum"] > 0

    # Tampering credit.pt must fail audit.
    (gdir / "credit.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        simulate_localized_body_cost(gdir)


def test_gradient_directions_for_missing_roi_unevaluable_and_severe_anomaly():
    from src.pose_control.qwen21_semantic_rl.config import RLConfigSpec
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    cfg = RLConfigSpec(
        region_objective="spatialflow_paper",
        lambda_region=1.0,
        lambda_global=0.5,
        spatialflow_alpha_max=0.5,
        spatialflow_warmup_steps=0,
        severe_mix="preserve_negative",
    )
    # 2 candidates x 3 regions (0: missing ROI -> zero mask, 1: unevaluable -> zero mask, 2: severe defect) x 4 tokens
    masks = torch.tensor(
        [
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]],
        ],
        dtype=torch.float32,
    )
    advantages = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    # Candidate 0 has severe anomaly on region 2 tokens [0, 1] YET strong positive global_adv=+2.0.
    global_adv = torch.tensor([2.0, -1.0], dtype=torch.float32)
    severe_regions = torch.tensor([[False, False, True], [False, False, False]], dtype=torch.bool)
    severe_tokens = torch.tensor([[True, True, False, False], [False, False, False, False]], dtype=torch.bool)

    # 1. Missing ROI & unevaluable regions alone (with zero global_adv) produce exact zero gradient.
    delta0 = torch.zeros((2, 4), dtype=torch.float32, requires_grad=True)
    r0, g0 = spatial_policy_loss(
        delta0,
        delta0.detach(),
        masks[:, :2, :],
        torch.tensor([[1.5, -1.5], [-1.5, 1.5]]),
        torch.zeros(2),
        cfg=cfg,
    )
    (grad0,) = torch.autograd.grad(r0 + g0, delta0)
    assert torch.equal(grad0, torch.zeros_like(grad0))

    # 2. Severe anomaly tokens [0, 1] on candidate 0 receive strictly POSITIVE d(loss)/d(logp) (penalized),
    #    NEVER negative reinforcement, despite global_adv=+2.0, while unprotected tokens [2, 3] receive negative grad.
    delta = torch.zeros((2, 4), dtype=torch.float32, requires_grad=True)
    r_loss, g_loss = spatial_policy_loss(
        delta,
        delta.detach(),
        masks,
        advantages,
        global_adv,
        cfg=cfg,
        severe_regions=severe_regions,
        severe_tokens=severe_tokens,
    )
    (grad,) = torch.autograd.grad(cfg.lambda_region * r_loss + cfg.lambda_global * g_loss, delta)
    assert (grad[0, :2] > 0).all(), f"Severe defect tokens must be penalized (grad>0), got {grad[0, :2]}"
    assert (grad[0, 2:] < 0).all(), f"Clean unprotected tokens with global_adv>0 must be reinforced (grad<0), got {grad[0, 2:]}"

    # 3. Even if severe region has zero regional advantage (e.g. variance-gated) AND global_adv=+2.0,
    #    protected severe tokens receive EXACT 0.0 gradient (never reinforced).
    delta2 = torch.zeros((2, 4), dtype=torch.float32, requires_grad=True)
    r2, g2 = spatial_policy_loss(
        delta2,
        delta2.detach(),
        masks,
        torch.zeros_like(advantages),
        global_adv,
        cfg=cfg,
        severe_regions=severe_regions,
        severe_tokens=severe_tokens,
    )
    (grad2,) = torch.autograd.grad(cfg.lambda_region * r2 + cfg.lambda_global * g2, delta2)
    assert torch.equal(grad2[0, :2], torch.zeros(2))
    assert (grad2[0, 2:] < 0).all()


def test_extra_hand_within_person_and_severe_protection_tokens_shield_positive_global(ws, tmp_path):
    from src.pose_control.qwen21_semantic_rl.calibration import export_group_calibration_template
    from src.pose_control.qwen21_semantic_rl.config import RLConfigSpec, RegionConfigSpec
    from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit, severe_protection_tokens
    from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss

    p2_lh = RegionSpec("p2:left_hand", "p2", "left_hand", True, (455, 670, 510, 710))
    p2_body = RegionSpec("p2:body", "p2", "body", True, (455, 460, 920, 940))
    refs = {
        "p2:left_hand": {"matched": True, "detectable": True, "bbox_1000": [460, 670, 505, 705]},
        "p2:body": {"matched": True, "detectable": True, "bbox_1000": [460, 460, 920, 940]},
    }
    cfg = RegionConfigSpec(credit_protocol="separated")
    # Extra 3rd hand on raised thigh (far from normal clasped hand prior, inside p2:body prior)
    # plus amputated leg box on p2:body (anatomy_gate_only in separated mode).
    critique = {
        "regions": [
            {
                "region_id": "p2:left_hand",
                "body_part": "left_hand",
                "score": 1,
                "score_value": 0.85,
                "confidence": 0.92,
                "visibility": "visible",
                "evaluable": True,
                "error_type": "extra_hand",
                "bbox": [625, 595, 678, 638],
                "bbox_imputed_from_anchor": False,
            },
            {
                "region_id": "p2:body",
                "body_part": "body",
                "score": 0,
                "confidence": 0.95,
                "visibility": "missing_abnormal",
                "evaluable": True,
                "error_type": "missing_abnormal",
                "bbox": [615, 565, 755, 650],
                "bbox_imputed_from_anchor": False,
            },
        ]
    }
    credit = build_spatial_credit((p2_lh, p2_body), refs, critique, hw=(128, 128), cfg=cfg)
    assert credit.reasons["p2:left_hand"] == "extra_hand_within_person"
    assert credit.scores[0].item() == pytest.approx(0.85 / 4.0)
    assert credit.masks[0].any()
    assert credit.reasons["p2:body"] == "anatomy_gate_only" and not credit.masks[1].any()

    # Even though p2:body has zero regional mask in separated mode, severe_protection_tokens shields
    # its localized amputated-leg tokens so positive global_adv=+1.25 CANNOT reinforce them.
    prot = severe_protection_tokens((p2_lh, p2_body), refs, critique, hw=(128, 128), cfg=cfg)
    assert prot.any()
    delta = torch.zeros((1, prot.numel()), dtype=torch.float32, requires_grad=True)
    r_loss, g_loss = spatial_policy_loss(
        delta,
        delta.detach(),
        credit.masks.unsqueeze(0),
        torch.tensor([[-1.5, 0.0]]),
        torch.tensor([1.25]),
        cfg=RLConfigSpec(severe_mix="preserve_negative"),
        severe_regions=torch.tensor([[True, False]]),
        severe_tokens=prot.unsqueeze(0),
        region_ids=("p2:left_hand", "p2:body"),
    )
    (grad,) = torch.autograd.grad(r_loss + 0.5 * g_loss, delta)
    # Protected severe defect tokens NEVER receive reinforcing negative grad (< 0).
    assert (grad[0, prot] >= 0).all()
    assert (grad[0, ~prot] < 0).all()

    # Verify blind human calibration CSV template export works on verified group workspace.
    (ws.judge_results / "metrics.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "group_id": ws.group_id,
                "required_files_read_count": len(ws.manifest["required_files"]),
                "required_files_expected_count": len(ws.manifest["required_files"]),
            }
        ),
        encoding="utf-8",
    )
    csv_out = tmp_path / "blind_template.csv"
    summary = export_group_calibration_template([ws.group_dir], csv_out)
    assert csv_out.is_file() and summary["rows"] == 8 * len(ws.manifest["applicable_regions"])


def test_judge_overall_global_weight_and_independent_gemini_calibration(tmp_path):
    from dataclasses import replace
    from src.pose_control.qwen21_semantic_rl.advantage import global_advantages
    from src.pose_control.qwen21_semantic_rl.calibration import (
        GROUP_GEMINI_SCHEMA,
        calibrate_group_with_gemini,
        validate_body_calibration,
    )
    from src.pose_control.qwen21_semantic_rl.config import SemanticRLConfig, sha256_bytes
    from src.pose_control.qwen21_semantic_rl.rewards import judge_reward_dimensions

    # 1. `judge_overall` is allowed in group_workspace separated mode, forbidden in per_candidate separated mode.
    gcfg = config()
    gcfg.validate()
    assert gcfg.rl.global_weights["judge_overall"] == 0.50

    legacy_sep = SemanticRLConfig()
    legacy_sep.region.credit_protocol = "separated"
    legacy_sep.rl.global_weights = {"judge_overall": 0.5, "pose": 0.5}
    with pytest.raises(ValueError, match="Separated rewards exclude"):
        legacy_sep.validate()

    # Continuous expected overall_score_value flows into judge_overall and aligns global_advantages.
    j_good = judge_reward_dimensions({"overall": 3, "overall_score_value": 3.2, "preservation": {}, "regions": []})
    j_bad = judge_reward_dimensions({"overall": 0, "overall_score_value": 0.2, "preservation": {}, "regions": []})
    assert j_good["judge_overall"] == pytest.approx(0.8) and j_bad["judge_overall"] == pytest.approx(0.05)
    g_vals, _ = global_advantages(
        [
            [
                {"judge_overall": 0.80, "identity": 0.68, "pose": 0.98, "preserve_clothing": 1.0, "background": 0.59, "person_count": 1.0},
                {"judge_overall": 0.05, "identity": 0.72, "pose": 0.96, "preserve_clothing": 1.0, "background": 0.62, "person_count": 1.0},
            ]
        ],
        gcfg.rl.global_weights,
        mode="gdpo-guarded",
    )
    assert g_vals[0, 0].item() > 0 and g_vals[0, 1].item() < 0

    # 2. Independent Gemini adjudicator calibration (disjoint session_sha256, different anonymous ID order).
    anchors = _dual_anchors()
    src = _make_asset(tmp_path, "src", (60, 10, 25))
    pose = _make_asset(tmp_path, "pose", (70, 110, 80))
    assets = [_make_asset(tmp_path, f"cand{i}", (15 + i * 10, 50, 120)) for i in range(8)]
    ws_target = build_group_workspace(
        tmp_path / "target_grp", group_id="cal-g1", original_prompt="Hold hands",
        source=src, pose=pose, candidate_assets=assets, anchors=anchors,
        matched_references=[_matched_for_anchors(anchors)] * 8, hw=(320, 256),
        policy_version="p1", person_count=2, order_mode="original", freeze_files=False,
        allow_roi_recheck=False, max_roi_reads=0,
    )
    ws_adj = build_group_workspace(
        tmp_path / "adj_grp", group_id="cal-g1", original_prompt="Hold hands",
        source=src, pose=pose, candidate_assets=assets, anchors=anchors,
        matched_references=[_matched_for_anchors(anchors)] * 8, hw=(320, 256),
        policy_version="p1", person_count=2, order_mode="reversed", freeze_files=False,
        allow_roi_recheck=True, max_roi_reads=4,
    )

    def _write_eval(ws_obj, *, model, effort, session_sha, defect_true_idx):
        resp = _make_valid_group_response(ws_obj.manifest)
        cid_for_idx = next(cid for cid, e in ws_obj.candidate_mapping.items() if e["true_index"] == defect_true_idx)
        cand = next(c for c in resp["candidates"] if c["candidate_id"] == cid_for_idx)
        body = next(r for r in cand["regions"] if r["region_id"] == "p1:body")
        body.update(error_type="extra_arm", severity="severe", score=1, bbox=[200, 300, 320, 420])
        (ws_obj.judge_results / "response_validated.json").write_text(json.dumps(resp), encoding="utf-8")
        (ws_obj.judge_results / "metrics.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "group_id": ws_obj.group_id,
                    "model": model,
                    "reasoning_effort": effort,
                    "cli_version": "agy-1.5.30",
                    "protocol_version": gcfg.judge.group_reward.protocol,
                    "session_sha256": session_sha,
                    "required_files_read_count": len(ws_obj.manifest["required_files"]),
                    "required_files_expected_count": len(ws_obj.manifest["required_files"]),
                    "validation_warnings": [],
                    "ranking_conflicts": [],
                }
            ),
            encoding="utf-8",
        )

    _write_eval(ws_target, model=gcfg.judge.model, effort=gcfg.judge.reasoning_effort, session_sha="1" * 64, defect_true_idx=0)
    _write_eval(ws_adj, model="gemini-4-hydrogen-xhigh", effort="xhigh", session_sha="1" * 64, defect_true_idx=0)
    # Same session_sha256 must be rejected (no self-rubber-stamping).
    with pytest.raises(ValueError, match="self-grading"):
        calibrate_group_with_gemini([ws_target.group_dir], [ws_adj.group_dir], cfg=gcfg)

    # Disjoint adjudicator session succeeds even with reversed anonymous IDs.
    _write_eval(ws_adj, model="gemini-4-hydrogen-xhigh", effort="xhigh", session_sha="2" * 64, defect_true_idx=0)
    rep = calibrate_group_with_gemini(
        [ws_target.group_dir],
        [ws_adj.group_dir],
        limits={"min_per_class": 1, "precision": 0.8, "recall": 0.8, "mean_iou": 0.5},
        cfg=gcfg,
        manifest_sha256s=["e" * 64],
    )
    assert rep["schema"] == GROUP_GEMINI_SCHEMA and rep["approved"] is True
    assert rep["calibration_authority"] == "gemini_adjudicator"
    assert rep["anatomy"]["precision"] == 1.0 and rep["anatomy"]["recall"] == 1.0

    cal_path = tmp_path / "gemini_cal.json"
    cal_path.write_text(json.dumps(rep), encoding="utf-8")
    gcfg.region = replace(
        gcfg.region,
        credit_protocol="localized_body",
        calibration_authority="gemini_adjudicator",
        calibration_path=str(cal_path),
        calibration_sha256=sha256_bytes(cal_path.read_bytes()),
    )
    validate_body_calibration(gcfg)

    # Human-only authority still rejects Gemini-adjudicated calibration reports.
    gcfg.region = replace(gcfg.region, calibration_authority="human")
    with pytest.raises(ValueError, match="independent group calibration"):
        validate_body_calibration(gcfg)
