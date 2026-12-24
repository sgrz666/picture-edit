"""Unit and regression tests for V3 Pure Visual Quality Scoring, Finger Separation, and Whole-Image Disqualification."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
V3_SCRIPTS = ROOT / "experiments" / "双人纯视觉质量评分与指缝奖励V3离线实验-20261224" / "scripts"
if str(V3_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(V3_SCRIPTS))

import v3_protocol as proto
import prepare_v3_dataset as prep
import run_v3_experiment as runner
import evaluate_v3_benchmark as ev
import build_v3_html_report as html_builder


def _make_hand(
    rid: str,
    *,
    variant: str,
    score: int | None = 4,
    evaluable: bool = True,
    fs_evaluable: bool = True,
    fs_score: int | None = 4,
    severe: bool = False,
    error_type: str = "none",
    severity: str = "none",
    visibility: str = "visible",
    attr_scores: dict[str, int] | None = None,
) -> dict:
    attrs_in = attr_scores or {"topology": score if score is not None else 3, "wrist": 4, "shape": 4, "texture": 4}
    dist = None
    if evaluable and score is not None:
        dist = {str(k): (100 if k == score else 0) for k in range(5)}
    obs = {
        "visible_fingers_desc": "四根长指轮廓清晰",
        "extended_long_finger_count": 4 if evaluable else None,
        "thumb_position": "自然侧位",
        "curled_and_occlusion": "无异常遮挡",
        "finger_palm_connection": "自然连续",
        "wrist_forearm_connection": "连贯自然",
    }
    diag = {
        "extra_or_missing_finger": False if evaluable else None,
        "fused_or_merged": True if error_type == "fused_fingers" else (False if evaluable else None),
        "abnormal_bending": False if evaluable else None,
        "wrist_disconnect": False if evaluable else None,
        "palm_deformity": False if evaluable else None,
        "severe_defect": severe,
        "error_type": error_type,
        "severity": severity,
    }
    attrs: dict = {
        k: ({"score": v, "confidence": 0.9, "evidence": "清晰"} if evaluable else None)
        for k, v in attrs_in.items()
    }
    if variant in ("C", "D"):
        obs["finger_separation_desc"] = "相邻手指轮廓分明，间隙符合透视关系。"
        diag["narrow_or_adhered_gap"] = (fs_evaluable and fs_score is not None and fs_score <= 2) if evaluable else None
        attrs["finger_separation"] = {
            "evaluable": bool(evaluable and fs_evaluable),
            "score": (fs_score if (evaluable and fs_evaluable) else None),
            "confidence": 0.88,
            "evidence": "指缝清晰独立" if (evaluable and fs_evaluable) else "遮挡/握拳无法判断",
        }
    return {
        "region_id": rid,
        "observation": obs,
        "diagnosis": diag,
        "evaluable": evaluable,
        "visibility": visibility,
        "score": score if evaluable else None,
        "score_distribution": dist,
        "confidence": 0.9,
        "attributes": attrs,
        "evidence": "手部结构正常" if not severe else "确认局部严重缺陷",
    }


def _make_face(rid: str, *, score: int = 4, severe: bool = False, attr_scores: dict[str, int] | None = None) -> dict:
    attrs_in = attr_scores or {"identity": score, "structure": score, "detail": score}
    dist = {str(k): (100 if k == score else 0) for k in range(5)}
    return {
        "region_id": rid,
        "observation": {
            "identity_comparison": "五官与源脸一致",
            "features_structure": "对称自然",
            "sharpness_clarity": "边缘清晰",
            "skin_texture": "皮肤纹理自然",
            "local_anomalies": "无异常" if not severe else "五官重影",
        },
        "diagnosis": {
            "severe_defect": severe,
            "error_type": "double_features" if severe else "none",
            "severity": "severe" if severe else "none",
        },
        "evaluable": True,
        "visibility": "visible",
        "score": score,
        "score_distribution": dist,
        "confidence": 0.92,
        "attributes": {k: {"score": v, "confidence": 0.9, "evidence": "ok"} for k, v in attrs_in.items()},
        "evidence": "人脸自然" if not severe else "双影畸形",
    }


def _make_stage1_response(
    *,
    variant: str = "D",
    anon_task_id: str = "Task_001",
    candidate_id: str = "C01",
    faces: list[dict] | None = None,
    hands: list[dict] | None = None,
    interaction_score: int | None = None,
    overall_score: int | None = 4,
    overall_decision: str = "keep",
    severe_review: dict | None = None,
    severe_review_items: list[dict] | None = None,
) -> dict:
    inter_ev = interaction_score is not None
    inter = {
        "region_id": "p1_p2:interaction",
        "evaluable": inter_ev,
        "visibility": "visible" if inter_ev else "insufficient_evidence",
        "contact_observation": "可见自然接触" if inter_ev else "无明确接触证据",
        "severe_defect": False,
        "error_type": "none",
        "severity": "none",
        "score": interaction_score,
        "score_distribution": ({str(k): (100 if k == interaction_score else 0) for k in range(5)} if inter_ev else None),
        "confidence": 0.85 if inter_ev else 0.3,
        "contact_score": ({"score": interaction_score, "confidence": 0.85, "evidence": "自然接触"} if inter_ev else None),
        "evidence": "交互自然" if inter_ev else "不可评估",
    }
    resp = {
        "schema_version": proto.schema_version_for_variant(variant),
        "task_id": anon_task_id,
        "candidate_id": candidate_id,
        "faces": faces or [_make_face("p1:face"), _make_face("p2:face")],
        "hands": hands or [_make_hand(r, variant=variant) for r in proto.HAND_REGIONS],
        "interaction": inter,
    }
    if variant == "D":
        is_elim = overall_decision == "eliminate"
        resp["overall_naturalness"] = {
            "evaluable": overall_score is not None,
            "score": overall_score,
            "decision": overall_decision,
            "severe_whole_body_defect": is_elim,
            "error_types": ["extra_limb"] if is_elim else (["unassessable"] if overall_score is None else ["none"]),
            "confidence": 0.9 if overall_score is not None else 0.25,
            "evidence": "确认多余手臂" if is_elim else ("无法可靠判断" if overall_score is None else "整图自然"),
        }
        if severe_review is None:
            if is_elim:
                severe_review = {
                    "status": "confirmed",
                    "region": "whole_body",
                    "error_type": "extra_limb",
                    "evidence": "P1 右肩后侧多出一条独立手臂。",
                }
            else:
                severe_review = {
                    "status": "not_required",
                    "region": "none",
                    "error_type": "none",
                    "evidence": "未发现疑似严重错误。",
                }
        resp["severe_review"] = severe_review
        resp["severe_review_items"] = (
            severe_review_items if severe_review_items is not None
            else ([] if severe_review["status"] == "not_required" else [severe_review])
        )
    else:
        resp["body_diagnosis"] = {
            "person_count_correct": True,
            "lower_body_observation": "下半身结构正常",
            "severe_anatomy_defect": False,
            "summary": "整体结构自然",
            "overall_score": overall_score,
            "overall_distribution": ({str(k): (100 if k == overall_score else 0) for k in range(5)} if overall_score is not None else None),
        }
    return resp


# ---------------------------------------------------------------------------
# 1. Zero-Leakage & Prompt / Schema Tests (Task 1 & Task 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["B", "C", "D"])
@pytest.mark.parametrize("model_family", ["gemini", "glimmer"])
def test_zero_leakage_stage1_all_variants_and_models(variant: str, model_family: str):
    staged = [(f"/tmp/v3/ws/{k}.png", desc) for k, desc in proto.IMAGE_SLOTS_V3]
    assert len(staged) == 12
    schema = proto.build_stage1_schema(variant=variant, anon_task_id="Task_001", candidate_id="C04")
    prompt = proto.build_stage1_prompt(
        variant=variant,
        anon_task_id="Task_001",
        candidate_id="C04",
        person_mapping=[["p1", "p1"], ["p2", "p2"]],
        image_descriptions=staged,
        include_schema_text=(model_family == "glimmer"),
        schema_obj=schema if model_family == "glimmer" else None,
        use_read_file=(model_family == "gemini"),
    )
    forb = proto.extract_prompt_forbidden_fragments(
        original_task_id="T1_double_v_1345",
        original_prompt="画面左侧人物和右侧人物同时举起双手比出双指V字手势，面向镜头微笑",
        gesture_tags=["双指V", "举手对称"],
    )
    ok, violations = proto.audit_payload_leakage(
        stage="stage1",
        anon_task_id="Task_001",
        prompt_text=prompt,
        schema_obj=schema,
        image_items=staged,
        extra_forbidden_tokens=forb,
    )
    assert ok, f"Unexpected leakage violations: {violations}"
    assert "gesture_mismatch" not in json.dumps(schema, ensure_ascii=False)
    if variant in ("C", "D"):
        assert "finger_separation" in json.dumps(schema, ensure_ascii=False)
        assert "不得将指缝越大理解为质量越高" in prompt
    if variant == "D":
        assert "severe_review" in json.dumps(schema, ensure_ascii=False)
        assert "overall_naturalness" in json.dumps(schema, ensure_ascii=False)
        assert "在提交最终结果之前，请重新仔细检查所有" in prompt


def test_leakage_auditor_catches_prompt_skeleton_and_taskname():
    schema = proto.build_stage1_schema(variant="D", anon_task_id="Task_001", candidate_id="C01")
    # 1. Target pose image attached
    ok, v = proto.audit_payload_leakage(
        stage="stage1", anon_task_id="Task_001", prompt_text="clean",
        schema_obj=schema, image_items=[("01_source", "a.png"), ("02_target_pose", "target_pose.png")],
    )
    assert not ok and any("target_skeleton" in x for x in v)

    # 2. >12 images rejected
    too_many = [(f"{i:02d}_img", f"{i:02d}.png") for i in range(13)]
    ok, v = proto.audit_payload_leakage(
        stage="stage1", anon_task_id="Task_001", prompt_text="clean", schema_obj=schema, image_items=too_many,
    )
    assert not ok and any("too_many_stage1_images" in x for x in v)

    # 3. Non-anonymized task ID rejected
    ok, v = proto.audit_payload_leakage(
        stage="stage1", anon_task_id="T3_crossed_arms_180", prompt_text="clean", schema_obj=schema, image_items=[],
    )
    assert not ok and any("non_anonymized_task_id" in x for x in v)

    # 4. Dynamic editing prompt leak caught
    forb = proto.extract_prompt_forbidden_fragments(
        original_task_id="T2_open_palm_bouquet_164",
        original_prompt="右侧女生右手托住花束茎部，左手五指张开挥手",
        gesture_tags=["握持花束"],
    )
    ok, v = proto.audit_payload_leakage(
        stage="stage1", anon_task_id="Task_002",
        prompt_text="请检查握持花束动作是否准确", schema_obj=schema, image_items=[], extra_forbidden_tokens=forb,
    )
    assert not ok and any("dynamic_forbidden_token_leaked" in x for x in v)


def test_stage2_zero_leakage_hand_and_face():
    for dim in ("p1:face", "p2:left_hand"):
        schema = proto.build_stage2_schema(anon_task_id="Task_003", dimension=dim, candidate_ids=["C01", "C02", "C03", "C04"])
        prompt = proto.build_stage2_prompt(
            anon_task_id="Task_003", dimension=dim, candidate_ids=["C01", "C02", "C03", "C04"],
            board_path="/tmp/v3/ws/stage2_3x3.png", board_layout="3x3", use_read_file=True,
        )
        forb = proto.extract_prompt_forbidden_fragments(
            original_task_id="T3_crossed_arms_occl_180", gesture_tags=["交叉握臂", "举手张指"]
        )
        ok, v = proto.audit_payload_leakage(
            stage="stage2", anon_task_id="Task_003", prompt_text=prompt, schema_obj=schema,
            image_items=[("stage2_3x3", "/tmp/v3/ws/stage2_3x3.png")], extra_forbidden_tokens=forb,
        )
        assert ok, f"Stage 2 leakage: {v}"
        if dim.endswith("_hand"):
            assert "不同手势之间不存在预设优劣" in prompt


# ---------------------------------------------------------------------------
# 2. Validation Tests: finger_separation, overall_naturalness, severe_review
# ---------------------------------------------------------------------------


def test_stage1_validation_finger_separation_and_severe_review():
    # Valid full V3 response passes
    good = _make_stage1_response(variant="D")
    ok, errs = proto.validate_stage1_response(good, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert ok, errs

    # Missing finger_separation fails
    bad_fs = _make_stage1_response(variant="D")
    del bad_fs["hands"][0]["attributes"]["finger_separation"]
    ok, errs = proto.validate_stage1_response(bad_fs, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert not ok and any("missing finger_separation" in e for e in errs)

    # Unevaluable finger_separation with non-null score fails
    bad_fs2 = _make_stage1_response(variant="C")
    bad_fs2["hands"][0]["attributes"]["finger_separation"]["evaluable"] = False
    bad_fs2["hands"][0]["attributes"]["finger_separation"]["score"] = 2
    ok, errs = proto.validate_stage1_response(bad_fs2, variant="C", anon_task_id="Task_001", candidate_id="C01")
    assert not ok and any("must have score=null" in e for e in errs)

    # Whole-body eliminate WITHOUT confirmed severe_review fails
    bad_elim = _make_stage1_response(
        variant="D", overall_score=1, overall_decision="eliminate",
        severe_review={"status": "not_required", "region": "none", "error_type": "none", "evidence": ""},
        severe_review_items=[],
    )
    ok, errs = proto.validate_stage1_response(bad_elim, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert not ok and any("requires confirmed whole_body" in e for e in errs)

    # Dismissed severe_review on hand that still keeps severe_defect=True fails
    sev_hand = _make_hand("p2:left_hand", variant="D", score=1, fs_score=1, severe=True, error_type="fused_fingers", severity="severe")
    bad_dismiss = _make_stage1_response(
        variant="D",
        hands=[_make_hand("p1:left_hand", variant="D"), _make_hand("p1:right_hand", variant="D"), sev_hand, _make_hand("p2:right_hand", variant="D")],
        severe_review={"status": "dismissed", "region": "p2:left_hand", "error_type": "fused_fingers", "evidence": "正常遮挡"},
    )
    ok, errs = proto.validate_stage1_response(bad_dismiss, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert not ok and any("dismissed/uncertain" in e for e in errs)

    # overall_naturalness = null -> hold_uncertain is valid
    hold = _make_stage1_response(variant="D", overall_score=None, overall_decision="hold_uncertain")
    ok, errs = proto.validate_stage1_response(hold, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert ok, errs
    elig = proto.classify_candidate_eligibility(hold, variant="D")
    assert elig["status"] == "hold_uncertain" and not elig["eliminated"] and elig["held_uncertain"] and not elig["participates"]


# ---------------------------------------------------------------------------
# 3. Finger Separation Weights & Non-Amplification Invariant (Task 3)
# ---------------------------------------------------------------------------


def test_finger_separation_weights_and_null_non_amplification():
    assert abs(sum(ev.HAND_WEIGHTS_V3.values()) - 1.0) < 1e-9
    assert ev.HAND_WEIGHTS_V3 == {
        "topology": 0.20, "finger_separation": 0.20, "wrist": 0.15, "shape": 0.15, "texture": 0.10, "gesture": 0.20,
    }
    cids = [f"C0{i}" for i in range(1, 9)]
    # Case A: finger_separation is ALL null (e.g. fists/occlusion) while topology varies 0..4 (0..1)
    # Remaining attributes MUST keep exact nominal weights (topology=0.20), NOT amplified to 0.20/0.80=0.25!
    cand_results = {}
    for i, cid in enumerate(cids):
        topo = 4 if i < 4 else 2  # variance > 0 -> z = +1.0 for i<4, -1.0 for i>=4
        h = _make_hand(
            "p1:left_hand", variant="C", score=topo, fs_evaluable=False, fs_score=None,
            attr_scores={"topology": topo, "wrist": 4, "shape": 4, "texture": 4},
        )
        cand_results[cid] = {"parsed": _make_stage1_response(
            variant="C", candidate_id=cid,
            hands=[h, _make_hand("p1:right_hand", variant="C"), _make_hand("p2:left_hand", variant="C"), _make_hand("p2:right_hand", variant="C")],
        )}
    norm = ev.normalize_stage1_and_stage2(cand_results, {}, cids, arm="C1")
    spec = {"by_cid": {c: {"face_cosine_mapped_01": {}, "hand_gesture_01": {"p1:left_hand": 0.8}} for c in cids}}
    fus = ev.compute_stage3_v3_for_task(norm, spec, cids, arm="C1")
    a_abs = fus["regions"]["p1:left_hand"]["a_absolute"]
    # z_topology = +1.0 / -1.0; weight = 0.20 (NOT 0.25!)
    assert a_abs["C01"] == pytest.approx(0.20, abs=1e-5)
    assert a_abs["C05"] == pytest.approx(-0.20, abs=1e-5)
    assert fus["regions"]["p1:left_hand"]["channel_stats"]["finger_separation"]["valid_count"] == 0
    assert fus["regions"]["p1:left_hand"]["channel_stats"]["finger_separation"]["active"] is False

    # Case B: Single candidate has finger_separation=null while 6 others vary -> null candidate gets 0 from fs, NOT penalized as 0-score!
    cand_results_b = {}
    for i, cid in enumerate(cids):
        fs_ev = (cid != "C01")
        fs_sc = None if not fs_ev else (4 if i % 2 == 0 else 2)
        h = _make_hand(
            "p1:left_hand", variant="C", score=3, fs_evaluable=fs_ev, fs_score=fs_sc,
            attr_scores={"topology": 3, "wrist": 3, "shape": 3, "texture": 3},
        )
        cand_results_b[cid] = {"parsed": _make_stage1_response(
            variant="C", candidate_id=cid,
            hands=[h, _make_hand("p1:right_hand", variant="C"), _make_hand("p2:left_hand", variant="C"), _make_hand("p2:right_hand", variant="C")],
        )}
    norm_b = ev.normalize_stage1_and_stage2(cand_results_b, {}, cids, arm="C1")
    fus_b = ev.compute_stage3_v3_for_task(norm_b, spec, cids, arm="C1")
    assert fus_b["regions"]["p1:left_hand"]["a_absolute"]["C01"] == pytest.approx(0.0, abs=1e-6)
    assert fus_b["regions"]["p1:left_hand"]["channel_stats"]["finger_separation"]["valid_count"] == 7


# ---------------------------------------------------------------------------
# 4. Whole-Image Elimination, Zero Interference, Local Gate & Min Coverage (Task 5)
# ---------------------------------------------------------------------------


def test_whole_body_elimination_zero_loss_and_zero_interference():
    cids = [f"C0{i}" for i in range(1, 9)]
    cand_results = {}
    for i, cid in enumerate(cids):
        if cid == "C02":
            # Whole-body severe deformity (extra arm), even with great face/hand scores -> MUST be eliminated!
            resp = _make_stage1_response(variant="D", candidate_id=cid, overall_score=1, overall_decision="eliminate")
        else:
            f_sc = 4 if i % 2 == 0 else 2
            h_sc = 4 if i < 5 else 2
            resp = _make_stage1_response(
                variant="D", candidate_id=cid,
                faces=[_make_face("p1:face", score=f_sc), _make_face("p2:face", score=f_sc)],
                hands=[_make_hand(r, variant="D", score=h_sc, fs_score=h_sc) for r in proto.HAND_REGIONS],
                interaction_score=(4 if i % 2 == 0 else 2),
            )
        cand_results[cid] = {"parsed": resp}

    # Include C02 at #1 in Stage 2 raw rankings to verify it is stripped BEFORE compiling R_rank!
    s2 = {
        dim: {
            "protocol_valid": True,
            "candidate_ids": cids,
            "parsed": {
                "schema_version": "rl_reward_v3_stage2_rank",
                "task_id": "Task_001",
                "dimension": dim,
                "rank_groups": [["C02"], ["C01", "C03"], ["C04", "C05"], ["C06", "C07", "C08"]],
                "excluded": [],
                "tier_notes": [],
                "evidence": "test",
            },
        }
        for dim in proto.ALL_STAGE2_DIMS
    }
    norm = ev.normalize_stage1_and_stage2(cand_results, s2, cids, arm="D1")
    spec = {"by_cid": {c: {"face_cosine_mapped_01": {"p1:face": 0.8, "p2:face": 0.7}, "hand_gesture_01": {r: 0.7 for r in proto.HAND_REGIONS}} for c in cids}}
    fus = ev.compute_stage3_v3_for_task(norm, spec, cids, arm="D1")

    assert fus["eliminated_cids"] == ["C02"]
    assert fus["group_coverage"]["status"] == "normal_filtered"
    # C02 must be stripped from compiled Stage 2 rankings and get None rank reward
    assert "C02" not in [x for g in norm["rankings"]["p1:face"]["rank_groups"] for x in g]
    assert norm["rankings"]["p1:face"]["rank_rewards"]["C02"] is None
    # C01 & C03 become rank #1 tie among 7 surviving -> r_mid = 1.5 -> R_rank = 1 - 0.5/6 = 11/12
    assert norm["rankings"]["p1:face"]["rank_rewards"]["C01"] == pytest.approx(1.0 - 0.5 / 6.0, abs=1e-6)

    # C02 produces ZERO positive and ZERO negative loss & ZERO spatial budget
    for sc in ev.FUSION_SCHEMES:
        for rid in ev.ALL_REGIONS_WITH_INTER:
            assert fus["regions"][rid]["schemes"][sc]["after_gate"]["C02"] == 0.0
            assert fus["spatial_budgets"][sc]["C02"][rid] == 0.0

    # Counterfactual zero-interference check passes strictly
    assert ev.verify_eliminated_zero_interference(norm, spec, cids, arm="D1") is True

    # Spatial budget on a surviving candidate with active faces + hands + interaction -> 50% face, 40% hand, 10% interaction
    b_c01 = fus["spatial_budgets"]["R2_70_30"]["C01"]
    face_sum = b_c01["p1:face"] + b_c01["p2:face"]
    hand_sum = sum(b_c01[r] for r in proto.HAND_REGIONS)
    inter_sum = b_c01["p1_p2:interaction"]
    assert face_sum == pytest.approx(0.50, abs=1e-4)
    assert hand_sum == pytest.approx(0.40, abs=1e-4)
    assert inter_sum == pytest.approx(0.10, abs=1e-4)


def test_local_severe_hand_blocked_without_eliminating_candidate():
    cids = [f"C0{i}" for i in range(1, 9)]
    cand_results = {}
    for i, cid in enumerate(cids):
        if cid == "C04":
            # Only p2:left_hand has fused fingers; whole body is normal!
            bad_h = _make_hand("p2:left_hand", variant="D", score=1, fs_score=1, severe=True, error_type="fused_fingers", severity="severe")
            resp = _make_stage1_response(
                variant="D", candidate_id=cid,
                faces=[_make_face("p1:face", score=4), _make_face("p2:face", score=4)],
                hands=[_make_hand("p1:left_hand", variant="D", score=4), _make_hand("p1:right_hand", variant="D", score=4),
                       bad_h, _make_hand("p2:right_hand", variant="D", score=4)],
                overall_score=3, overall_decision="keep",
                severe_review={"status": "confirmed", "region": "p2:left_hand", "error_type": "fused_fingers", "evidence": "中指无名指融合"},
            )
        else:
            sc = 4 if i < 3 else 2
            resp = _make_stage1_response(
                variant="D", candidate_id=cid,
                faces=[_make_face("p1:face", score=sc), _make_face("p2:face", score=sc)],
                hands=[_make_hand(r, variant="D", score=sc, fs_score=sc) for r in proto.HAND_REGIONS],
            )
        cand_results[cid] = {"parsed": resp}

    # Even if Stage 2 erroneously puts C04 at rank #1 on p2:left_hand, safety gate must keep C04 <= 0!
    s2 = {
        "p2:left_hand": {
            "protocol_valid": True, "candidate_ids": cids,
            "parsed": {
                "schema_version": "rl_reward_v3_stage2_rank", "task_id": "Task_001", "dimension": "p2:left_hand",
                "rank_groups": [["C04"], ["C01", "C02", "C03"], ["C05", "C06", "C07", "C08"]],
                "excluded": [], "tier_notes": [], "evidence": "test",
            },
        }
    }
    norm = ev.normalize_stage1_and_stage2(cand_results, s2, cids, arm="D1")
    fus = ev.compute_stage3_v3_for_task(norm, {"by_cid": {}}, cids, arm="D1")

    assert "C04" in fus["surviving_cids"]
    # C04 healthy face gets positive advantage!
    assert fus["regions"]["p1:face"]["schemes"]["R2_70_30"]["after_gate"]["C04"] > 0.0
    # C04 fused hand is strictly <= 0 across ALL fusion schemes R0..R3!
    for sc in ev.FUSION_SCHEMES:
        assert fus["regions"]["p2:left_hand"]["schemes"][sc]["after_gate"]["C04"] <= 0.0


@pytest.mark.parametrize("n_elim,expected_status,expect_skip", [
    (0, "normal", False),
    (2, "normal_filtered", False),
    (4, "low_coverage_warning", False),
    (5, "skipped_insufficient_candidates", True),
])
def test_minimum_effective_candidate_thresholds(n_elim: int, expected_status: str, expect_skip: bool):
    cids = [f"C0{i}" for i in range(1, 9)]
    cand_results = {}
    for i, cid in enumerate(cids):
        if i < n_elim:
            resp = _make_stage1_response(variant="D", candidate_id=cid, overall_score=0, overall_decision="eliminate")
        else:
            sc = 4 if i % 2 == 0 else 2
            resp = _make_stage1_response(
                variant="D", candidate_id=cid,
                faces=[_make_face("p1:face", score=sc), _make_face("p2:face", score=sc)],
                hands=[_make_hand(r, variant="D", score=sc, fs_score=sc) for r in proto.HAND_REGIONS],
            )
        cand_results[cid] = {"parsed": resp}

    norm = ev.normalize_stage1_and_stage2(cand_results, {}, cids, arm="D1")
    fus = ev.compute_stage3_v3_for_task(norm, {"by_cid": {}}, cids, arm="D1")
    assert fus["group_coverage"]["status"] == expected_status
    assert fus["group_coverage"]["skip_group"] is expect_skip
    if expect_skip:
        for sc in ev.FUSION_SCHEMES:
            for cid in cids:
                for rid in ev.ALL_REGIONS_WITH_INTER:
                    assert fus["regions"][rid]["schemes"][sc]["after_gate"][cid] == 0.0
                    assert fus["spatial_budgets"][sc][cid][rid] == 0.0
    else:
        assert any(abs(v) > 1e-6 for v in fus["regions"]["p1:face"]["schemes"]["R2_70_30"]["after_gate"].values())


# ---------------------------------------------------------------------------
# 5. Stage 2 3x3 vs 1x9 Native-Pixel Board & End-to-End Dry-Run + HTML Test
# ---------------------------------------------------------------------------


def test_stage2_3x3_board_lossless_and_compact_aspect(tmp_path: Path):
    cols = [("SRC", "SRC (P1)", Image.new("RGB", (140, 160), (200, 100, 50)))]
    for i in range(1, 9):
        cols.append((f"C0{i}", f"C0{i} (p1:face)", Image.new("RGB", (140, 160), (20 * i, 150, 90))))

    b1 = prep.build_stage2_board_1x9(cols, tmp_path / "b_1x9.png", "V3 Stage 2 (1x9) | Task_001 | p1:face")
    b3 = prep.build_stage2_board_3x3(cols, tmp_path / "b_3x3.png", "V3 Stage 2 (3x3) | Task_001 | p1:face")

    assert b1["aspect_ratio"] > 5.0
    assert 0.6 <= b3["aspect_ratio"] <= 1.4
    assert b3["grid"] == [3, 3]
    # Verify lossless pixel fidelity on both boards
    im3 = Image.open(b3["path"]).convert("RGB")
    for col_id, _, src_im in cols:
        rect = b3["tile_rects"][col_id]
        assert im3.crop(rect).tobytes() == src_im.tobytes()


def test_end_to_end_dry_run_evaluate_and_html_report(tmp_path: Path):
    """Build a tiny synthetic V3 dataset, run dry-run zero-leakage audit, evaluate, and render HTML."""
    out_root = tmp_path / "v3_exp"
    tdir = out_root / "dataset" / "Task_001"
    ref_dir = tdir / "references"
    ref_dir.mkdir(parents=True)
    src_im = Image.new("RGB", (256, 320), (40, 80, 120))
    src_p = ref_dir / "01_source.png"
    src_im.save(src_p)
    src_f = ref_dir / "src_p1_face.png"
    Image.new("RGB", (80, 80), (180, 120, 90)).save(src_f)

    cids = [f"C0{i}" for i in range(1, 9)]
    cands_anon = {}
    s2_cols = {d: ([("SRC", "SRC", Image.open(src_f).convert("RGB"))] if d.endswith(":face") else []) for d in proto.ALL_STAGE2_DIMS}
    for cid in cids:
        cdir = tdir / "candidates" / cid
        rdir = cdir / "rois"
        rdir.mkdir(parents=True)
        fp = cdir / "02_candidate_full.png"
        Image.new("RGB", (256, 320), (60, 90, 130)).save(fp)
        input_files = [("01_source", str(src_p)), ("02_candidate_full", str(fp))]
        rois = {}
        for _, v3_key, rid in prep.V2_TO_V3_ROI_MAP:
            rp = rdir / f"{v3_key}.png"
            im = Image.new("RGB", (72, 72), (100, 140, 160))
            im.save(rp)
            rois[v3_key] = {"available": True, "region_id": rid, "path": str(rp), "width": 72, "height": 72, "crop_xyxy": [10, 10, 82, 82]}
            input_files.append((v3_key, str(rp)))
            if rid in s2_cols:
                s2_cols[rid].append((cid, cid, im))
        cands_anon[cid] = {
            "candidate_id": cid, "full_path": str(fp), "full_wh": [256, 320],
            "rois": rois, "missing_regions": {}, "input_files": input_files,
        }

    b1_map, b3_map = {}, {}
    for dim, cols in s2_cols.items():
        base = dim.replace(":", "_")
        m1 = prep.build_stage2_board_1x9(cols, tdir / "stage2_boards_1x9" / f"{base}_1x9.png", f"Task_001 | {dim}")
        m3 = prep.build_stage2_board_3x3(cols, tdir / "stage2_boards_3x3" / f"{base}_3x3.png", f"Task_001 | {dim}")
        b1_map[dim] = {"dimension": dim, "board_path": m1["path"], "columns": [c[0] for c in cols], **m1}
        b3_map[dim] = {"dimension": dim, "board_path": m3["path"], "columns": [c[0] for c in cols], **m3}

    tm_anon = {
        "schema": "dual_rl_reward_v3_task_anon_v1", "anon_task_id": "Task_001", "source_wh": [256, 320],
        "references": {"source_path": str(src_p), "src_p1_face_path": str(src_f), "src_p2_face_path": str(src_f)},
        "read_order": cids, "person_mapping": [["p1", "p1"], ["p2", "p2"]],
        "candidates": cands_anon, "stage2_boards_1x9": b1_map, "stage2_boards_3x3": b3_map, "specialist_available": True,
    }
    tm_path = tdir / "task_manifest_anon.json"
    tm_path.write_text(json.dumps(tm_anon), encoding="utf-8")
    (tdir / "specialist_signals.json").write_text(json.dumps({"available": True, "by_cid": {}}), encoding="utf-8")
    (out_root / "dataset/index_anon.json").write_text(
        json.dumps({"tasks": [{"anon_task_id": "Task_001", "manifest_path": str(tm_path)}]}), encoding="utf-8"
    )
    (out_root / "private").mkdir(parents=True)
    (out_root / "private/task_anonymization_map.json").write_text(json.dumps({
        "by_anon_id": {
            "Task_001": {
                "anon_task_id": "Task_001", "orig_task_id": "T1_double_v_1345", "title_zh": "测试组",
                "gesture_tags": ["双指V"], "original_prompt": "人物双手举起比出双指V字手势",
                "v2_a1_results_dir": str(tmp_path / "none"), "v2_a2_results_dir": str(tmp_path / "none"),
                "v2_s2_gemini_dir": str(tmp_path / "none"), "v2_s2_glimmer_dir": str(tmp_path / "none"),
            }
        }
    }), encoding="utf-8")

    # Dry-run Stage 1 (D1) & Stage 2 (3x3) — must pass leakage audit with ZERO external calls
    forb = proto.extract_prompt_forbidden_fragments(original_task_id="T1_double_v_1345", gesture_tags=["双指V"])
    dr1 = runner.execute_stage1_job(
        model_family="gemini", arm="D1", variant="D", tm_anon=tm_anon, cid="C01",
        out_path=out_root / "dry_run_audit/D1/Task_001/C01_run1.json",
        extra_forbidden_tokens=forb, dry_run=True,
    )
    assert dr1["status"] == "dry_run_ok" and dr1["leakage_audit_passed"] is True and dr1["n_images"] == 12
    dr2 = runner.execute_stage2_job(
        model_family="gemini", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=out_root / "dry_run_audit/S2_3x3_gemini/Task_001/p1_face_run1.json",
        extra_forbidden_tokens=forb, dry_run=True,
    )
    assert dr2["status"] == "dry_run_ok" and dr2["leakage_audit_passed"] is True

    # Write synthetic D1 results (1 eliminated, 7 surviving) -> evaluate -> render HTML
    for i, cid in enumerate(cids):
        resp = _make_stage1_response(
            variant="D", candidate_id=cid,
            overall_score=(1 if cid == "C02" else 4),
            overall_decision=("eliminate" if cid == "C02" else "keep"),
            faces=[_make_face("p1:face", score=(4 if i % 2 == 0 else 2)), _make_face("p2:face", score=3)],
            hands=[_make_hand(r, variant="D", score=(4 if i % 2 == 0 else 2), fs_score=(4 if i % 2 == 0 else 2)) for r in proto.HAND_REGIONS],
        )
        p = out_root / "results/D1/Task_001" / f"{cid}_run1.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "arm": "D1", "variant": "D", "anon_task_id": "Task_001", "candidate_id": cid,
            "status": "ok", "protocol_valid": True, "leakage_audit_passed": True,
            "extra_review_sessions": 0, "n_images": 12, "sent_image_keys": [k for k, _ in proto.IMAGE_SLOTS_V3],
            "elapsed_s": 12.5, "usage": {"total_tokens": 5000}, "prompt_text": dr1["prompt_text"], "parsed": resp,
        }), encoding="utf-8")

    res = ev.evaluate_all_arms(out_root=out_root, s2_layout="3x3")
    d1m = res["metrics_by_arm"]["D1"]
    assert d1m["prompt_leakage_count"] == 0
    assert d1m["target_pose_input_count"] == 0
    assert d1m["extra_review_sessions_count"] == 0
    assert d1m["finger_separation_completeness"]["rate"] == 1.0
    assert d1m["eliminated_in_training_count"] == 0
    assert d1m["eliminated_affecting_group_stats_count"] == 0
    assert d1m["local_severe_positive_advantage_by_scheme"]["R2_70_30"] == 0

    eval_dir = out_root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_only = {k: v for k, v in res.items() if k not in ("arms_data", "fusion_data")}
    (eval_dir / "benchmark_summary_3x3.json").write_text(json.dumps(summary_only), encoding="utf-8")
    (eval_dir / "full_fusion_and_arm_data_3x3.json").write_text(
        json.dumps({"arms": res["arms_data"], "fusion": res["fusion_data"]}), encoding="utf-8"
    )
    out_html = html_builder.build_html_report(out_root=out_root, out_html=out_root / "report/v3.html", s2_layout="3x3")
    html_text = out_html.read_text(encoding="utf-8")
    assert "双人 RL 奖励机制 V3" in html_text
    assert "实际发送给模型的完整提示词" in html_text
    assert "紧凑 3×3 原像素方阵" in html_text
