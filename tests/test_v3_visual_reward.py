"""Unit and targeted Gate 1 remediation regression tests for V3 Pure Visual Quality & Finger Separation RL Reward."""
from __future__ import annotations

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
                    "status": "confirmed", "region": "whole_body", "error_type": "extra_limb",
                    "evidence": "P1 右肩后侧多出一条独立手臂。",
                }
            else:
                severe_review = {
                    "status": "not_required", "region": "none", "error_type": "none",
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


def _wrap_valid_job(parsed: dict, *, arm: str = "D1", variant: str = "D", cid: str = "C01", anon_tid: str = "Task_001") -> dict:
    return {
        "arm": arm, "variant": variant, "anon_task_id": anon_tid, "candidate_id": cid,
        "backend": "gemini_cli", "returncode": 0, "expected_images": 12, "verified_read_images": 12,
        "tool_errors": 0, "leakage_audit_passed": True, "extra_review_sessions": 0,
        "n_images": 12, "sent_image_keys": [k for k, _ in proto.IMAGE_SLOTS_V3],
        "status": "ok", "protocol_valid": True, "elapsed_s": 10.0, "usage": {"total_tokens": 4000},
        "parsed": parsed,
    }


def _wrap_valid_s2(dim: str, rank_groups: list[list[str]], cids: list[str], *, anon_tid: str = "Task_001", board_path: str = "/tmp/b.png") -> dict:
    flat = [x for g in rank_groups for x in g]
    exc = [c for c in cids if c not in flat]
    return {
        "backend": "gemini_cli", "returncode": 0, "expected_images": 1, "verified_read_images": 1,
        "tool_errors": 0, "leakage_audit_passed": True, "extra_review_sessions": 0,
        "status": "ok", "protocol_valid": True, "candidate_ids": cids,
        "board_path": board_path, "board_layout": "3x3",
        "parsed": {
            "schema_version": "rl_reward_v3_stage2_rank", "task_id": anon_tid, "dimension": dim,
            "rank_groups": rank_groups, "excluded": exc, "tier_notes": [], "evidence": "ok",
        },
    }


def _build_synthetic_dataset(tmp_path: Path) -> tuple[Path, dict]:
    out_root = tmp_path / "v3_exp"
    tdir = out_root / "dataset" / "Task_001"
    ref_dir = tdir / "references"
    ref_dir.mkdir(parents=True)
    src_p = ref_dir / "01_source.png"
    Image.new("RGB", (256, 320), (40, 80, 120)).save(src_p)
    src_f = ref_dir / "src_p1_face.png"
    Image.new("RGB", (80, 80), (180, 120, 90)).save(src_f)
    gt_p = tmp_path / "target_gt.png"
    pose_p = tmp_path / "target_pose.png"
    mask_p = tmp_path / "masks.png"
    adv_p = tmp_path / "advantage.png"
    for p, col in ((gt_p, (70, 90, 110)), (pose_p, (0, 0, 0)), (mask_p, (30, 180, 50)), (adv_p, (200, 60, 60))):
        Image.new("RGB", (128, 160), col).save(p)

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
                "v2_a1_results_dir": str(tmp_path / "v2_a1"), "v2_a2_results_dir": str(tmp_path / "none"),
                "v2_s2_gemini_dir": str(tmp_path / "none"), "v2_s2_glimmer_dir": str(tmp_path / "none"),
                "human_review_assets": {
                    "target_gt_path": str(gt_p), "target_pose_path": str(pose_p),
                    "group_spatial_advantage_png": str(adv_p),
                    "candidate_training_masks_png": {c: str(mask_p) for c in cids},
                },
            }
        }
    }), encoding="utf-8")
    return out_root, tm_anon


# ---------------------------------------------------------------------------
# 1. Zero-Leakage & Prompt Hygiene (including B-variant finger_separation removal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["B", "C", "D"])
@pytest.mark.parametrize("model_family", ["gemini", "glimmer"])
def test_zero_leakage_stage1_and_b_prompt_cleanliness(variant: str, model_family: str):
    staged = [(f"/tmp/v3/ws/{k}.png", desc) for k, desc in proto.IMAGE_SLOTS_V3]
    schema = proto.build_stage1_schema(variant=variant, anon_task_id="Task_001", candidate_id="C04")
    prompt = proto.build_stage1_prompt(
        variant=variant, anon_task_id="Task_001", candidate_id="C04",
        person_mapping=[["p1", "p1"], ["p2", "p2"]], image_descriptions=staged,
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
        stage="stage1", anon_task_id="Task_001", prompt_text=prompt,
        schema_obj=schema, image_items=staged, extra_forbidden_tokens=forb,
    )
    assert ok, violations
    if variant == "B":
        # P1-8: Variant B must NOT mention finger_separation anywhere in prompt or schema!
        assert "finger_separation" not in prompt
        assert "finger_separation" not in json.dumps(schema)
    else:
        assert "finger_separation" in prompt
        assert "finger_separation" in json.dumps(schema)


# ---------------------------------------------------------------------------
# 2. P0-1 Regression: Contradictory / Failed-Read / Nonzero-RC NEVER enters rewards
# ---------------------------------------------------------------------------


def test_p0_1_invalid_and_failed_read_never_enters_rewards_or_resume(tmp_path: Path):
    out_root, tm_anon = _build_synthetic_dataset(tmp_path)
    # Exact Mentor reproduction: confirmed extra_limb in severe_review, yet overall_score=4, keep, rc=1, 0 images read!
    contradictory = _make_stage1_response(
        variant="D", candidate_id="C01", overall_score=4, overall_decision="keep",
        severe_review={"status": "confirmed", "region": "whole_body", "error_type": "extra_limb", "evidence": "多余手臂"},
        severe_review_items=[{"status": "confirmed", "region": "whole_body", "error_type": "extra_limb", "evidence": "多余手臂"}],
    )
    calls = {"n": 0}
    def fake_bad_runner(**kwargs):
        calls["n"] += 1
        return {
            "backend": "gemini_cli", "returncode": 1, "expected_images": 12, "verified_read_images": 0,
            "tool_errors": 2, "leakage_audit_passed": True, "extra_review_sessions": 0,
            "elapsed_s": 1.0, "parsed": contradictory, "stderr_tail": "",
        }

    out_p = out_root / "results/D1/Task_001/C01_run1.json"
    rec = runner.execute_stage1_job(
        model_family="gemini", arm="D1", variant="D", tm_anon=tm_anon, cid="C01",
        out_path=out_p, extra_forbidden_tokens=[], runner_override=fake_bad_runner,
    )
    assert rec["status"] == "invalid"
    assert rec["record_state"] == "invalid"
    assert rec["protocol_valid"] is False
    assert rec["eligibility"]["status"] == "invalid_scorer"
    assert rec["eligibility"]["participates"] is False
    assert rec["eligibility"]["eliminated"] is False  # Scorer failure != image elimination!

    # Resume MUST NOT reuse invalid record!
    prev_calls = calls["n"]
    runner.execute_stage1_job(
        model_family="gemini", arm="D1", variant="D", tm_anon=tm_anon, cid="C01",
        out_path=out_p, extra_forbidden_tokens=[], runner_override=fake_bad_runner,
    )
    assert calls["n"] > prev_calls

    # Evaluator MUST exclude invalid C01 from surviving_cids and give it 0 advantage & 0 spatial budget
    cids = tm_anon["read_order"]
    cand_map = {"C01": rec}
    for i, cid in enumerate(cids[1:], start=1):
        sc = 4 if i % 2 == 0 else 2
        cand_map[cid] = _wrap_valid_job(
            _make_stage1_response(
                variant="D", candidate_id=cid,
                faces=[_make_face("p1:face", score=sc), _make_face("p2:face", score=sc)],
                hands=[_make_hand(r, variant="D", score=sc, fs_score=sc) for r in proto.HAND_REGIONS],
            ),
            cid=cid,
        )
    norm = ev.normalize_stage1_and_stage2(cand_map, {}, cids, arm="D1", anon_task_id="Task_001")
    fus = ev.compute_stage3_v3_for_task(norm, {"by_cid": {}}, cids, arm="D1")
    assert "C01" not in fus["surviving_cids"]
    assert "C01" in fus["invalid_cids"]
    assert norm["record_states"]["C01"] == "invalid"
    assert fus["regions"]["p1:face"]["schemes"]["R2_70_30"]["after_gate"]["C01"] == 0.0
    assert fus["spatial_budgets"]["R2_70_30"]["C01"]["p1:face"] == 0.0
    assert ev.verify_eliminated_zero_interference(norm, {"by_cid": {}}, cids, arm="D1") is True


# ---------------------------------------------------------------------------
# 3. P0-2 Regression: D1/D2 Physical Pre-Board Exclusion & B/C/D Isolation
# ---------------------------------------------------------------------------


def test_p0_2_stage2_physical_exclusion_missing_never_kept_and_arm_isolation(tmp_path: Path):
    out_root, tm_anon = _build_synthetic_dataset(tmp_path)
    res_root = out_root / "results"
    cids = tm_anon["read_order"]

    # Populate D1: C02 & C05 eliminated, C08 MISSING (not_run!) -> ONLY 5 surviving: C01,C03,C04,C06,C07
    for cid in cids:
        if cid == "C08":
            continue  # Missing Stage 1 must NEVER be defaulted to surviving!
        if cid in ("C02", "C05"):
            resp = _make_stage1_response(variant="D", candidate_id=cid, overall_score=1, overall_decision="eliminate")
        else:
            resp = _make_stage1_response(variant="D", candidate_id=cid)
        p = res_root / "D1/Task_001" / f"{cid}_run1.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_wrap_valid_job(resp, arm="D1", variant="D", cid=cid)), encoding="utf-8")

    # Populate B1: all 8 valid -> B1 MUST remain completely unaffected by D1's eliminations!
    for cid in cids:
        resp = _make_stage1_response(variant="B", candidate_id=cid)
        p = res_root / "B1/Task_001" / f"{cid}_run1.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(_wrap_valid_job(resp, arm="B1", variant="B", cid=cid)), encoding="utf-8")

    det_d1 = runner.determine_surviving_candidates_for_arm(res_root=res_root, source_arm="D1", variant="D", tm_anon=tm_anon)
    det_b1 = runner.determine_surviving_candidates_for_arm(res_root=res_root, source_arm="B1", variant="B", tm_anon=tm_anon)
    assert det_d1["surviving_cids"] == ["C01", "C03", "C04", "C06", "C07"]
    assert "C02" in det_d1["excluded_before_stage2"]
    assert "C05" in det_d1["excluded_before_stage2"]
    assert "C08" in det_d1["excluded_before_stage2"]
    assert det_b1["surviving_cids"] == cids

    # Build D1 Stage 2 board (dry_run) -> MUST be physically filtered to 5 candidates & distinct from B1!
    d1_s2 = runner.execute_stage2_job(
        model_family="gemini", source_arm="D1", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=res_root / "S2_3x3_D1/Task_001/p1_face_run1.json",
        extra_forbidden_tokens=[], surviving_cids=det_d1["surviving_cids"],
        excluded_before_stage2=det_d1["excluded_before_stage2"],
        dynamic_board_dir=res_root / "_filtered_boards/S2_3x3_D1/Task_001", dry_run=True,
    )
    b1_s2 = runner.execute_stage2_job(
        model_family="gemini", source_arm="B1", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=res_root / "S2_3x3_B1/Task_001/p1_face_run1.json",
        extra_forbidden_tokens=[], surviving_cids=det_b1["surviving_cids"],
        excluded_before_stage2=det_b1["excluded_before_stage2"],
        dynamic_board_dir=res_root / "_filtered_boards/S2_3x3_B1/Task_001", dry_run=True,
    )
    assert d1_s2["is_filtered_board"] is True
    assert d1_s2["candidate_ids"] == ["C01", "C03", "C04", "C06", "C07"]
    assert "C02" not in d1_s2["prompt_text"] and "C05" not in d1_s2["prompt_text"] and "C08" not in d1_s2["prompt_text"]
    assert b1_s2["is_filtered_board"] is False
    assert b1_s2["candidate_ids"] == cids
    assert d1_s2["board_sha256"] != b1_s2["board_sha256"]
    assert d1_s2["eval_signature_sha256"] != b1_s2["eval_signature_sha256"]


# ---------------------------------------------------------------------------
# 4. P0-3 Regression: Signature-Protected Resume & <4 Surviving Never Reuses Old 4-Cand Rank
# ---------------------------------------------------------------------------


def test_p0_3_resume_never_reuses_old_4cand_when_only_3_survive_and_isolates_sig(tmp_path: Path):
    out_root, tm_anon = _build_synthetic_dataset(tmp_path)
    out_p = out_root / "results/S2_3x3_D1/Task_001/p1_face_run1.json"

    # Round 1: 4 surviving candidates ['C01','C02','C03','C04'] succeed and write to out_p
    r1_cids = ["C01", "C02", "C03", "C04"]
    r1 = runner.execute_stage2_job(
        model_family="gemini", source_arm="D1", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=out_p, extra_forbidden_tokens=[], surviving_cids=r1_cids,
        excluded_before_stage2={"C05": "elim", "C06": "elim", "C07": "elim", "C08": "elim"},
        dynamic_board_dir=out_root / "results/_filtered_boards/S2_3x3_D1/Task_001",
        runner_override=lambda **kw: _wrap_valid_s2("p1:face", [["C01"], ["C02", "C03"], ["C04"]], r1_cids),
    )
    assert r1["status"] == "ok" and out_p.exists()

    # Exact same signature -> resumes without calling runner_override!
    called = {"n": 0}
    r1_again = runner.execute_stage2_job(
        model_family="gemini", source_arm="D1", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=out_p, extra_forbidden_tokens=[], surviving_cids=r1_cids,
        excluded_before_stage2={"C05": "elim", "C06": "elim", "C07": "elim", "C08": "elim"},
        dynamic_board_dir=out_root / "results/_filtered_boards/S2_3x3_D1/Task_001",
        runner_override=lambda **kw: (called.__setitem__("n", called["n"] + 1) or {}),
    )
    assert called["n"] == 0 and r1_again["eval_signature_sha256"] == r1["eval_signature_sha256"]

    # Round 2 (exact Mentor reproduction): only 3 survive ['C02','C03','C04'] -> MUST SKIP, NEVER reuse old 4-cand rank!
    r2 = runner.execute_stage2_job(
        model_family="gemini", source_arm="D1", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=out_p, extra_forbidden_tokens=[], surviving_cids=["C02", "C03", "C04"],
        excluded_before_stage2={"C01": "elim", "C05": "elim", "C06": "elim", "C07": "elim", "C08": "elim"},
        dynamic_board_dir=out_root / "results/_filtered_boards/S2_3x3_D1/Task_001",
    )
    assert r2["status"] == "skipped_insufficient_candidates"
    assert r2["parsed"] is None
    # Original 4-cand file untouched; new signature-isolated dir created!
    assert json.loads(out_p.read_text(encoding="utf-8"))["candidate_ids"] == r1_cids
    sig_dirs = list((out_root / "results").glob("S2_3x3_D1__sig_*"))
    assert len(sig_dirs) == 1

    # Round 3: Different 5-candidate subset -> MUST NOT reuse Round 1 and MUST write to new signature dir!
    r3_cids = ["C01", "C02", "C03", "C04", "C05"]
    r3 = runner.execute_stage2_job(
        model_family="gemini", source_arm="D1", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=out_p, extra_forbidden_tokens=[], surviving_cids=r3_cids,
        excluded_before_stage2={"C06": "elim", "C07": "elim", "C08": "elim"},
        dynamic_board_dir=out_root / "results/_filtered_boards/S2_3x3_D1/Task_001",
        runner_override=lambda **kw: _wrap_valid_s2("p1:face", [["C05"], ["C01", "C02"], ["C03", "C04"]], r3_cids),
    )
    assert r3["status"] == "ok" and r3["candidate_ids"] == r3_cids
    assert r3["eval_signature_sha256"] != r1["eval_signature_sha256"]


# ---------------------------------------------------------------------------
# 5. P0-5 (Section 3.2) Regression: Bidirectional Severe Review Consistency
# ---------------------------------------------------------------------------


def test_p0_5_bidirectional_severe_review_consistency():
    # Exact Mentor reproduction: P1 left hand has fs=1, fused_fingers, severe=True, yet review is not_required!
    bad_hand = _make_hand(
        "p1:left_hand", variant="D", score=1, fs_score=1, severe=True, error_type="fused_fingers", severity="severe"
    )
    no_review = _make_stage1_response(
        variant="D",
        hands=[bad_hand, _make_hand("p1:right_hand", variant="D"), _make_hand("p2:left_hand", variant="D"), _make_hand("p2:right_hand", variant="D")],
        severe_review={"status": "not_required", "region": "none", "error_type": "none", "evidence": ""},
        severe_review_items=[],
    )
    ok, errs = proto.validate_stage1_response(no_review, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert not ok
    assert any("missing_confirmed_severe_review_for_region:p1:left_hand" in e for e in errs)
    assert any("missing_confirmed_severe_review_for_finger_separation:p1:left_hand" in e for e in errs)

    # Same region simultaneously confirmed AND dismissed -> MUST FAIL!
    contradictory_items = _make_stage1_response(
        variant="D",
        hands=[bad_hand, _make_hand("p1:right_hand", variant="D"), _make_hand("p2:left_hand", variant="D"), _make_hand("p2:right_hand", variant="D")],
        severe_review={"status": "confirmed", "region": "p1:left_hand", "error_type": "fused_fingers", "evidence": "融合"},
        severe_review_items=[
            {"status": "confirmed", "region": "p1:left_hand", "error_type": "fused_fingers", "evidence": "融合"},
            {"status": "dismissed", "region": "p1:left_hand", "error_type": "fused_fingers", "evidence": "误判"},
        ],
    )
    ok, errs = proto.validate_stage1_response(contradictory_items, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert not ok and any("contradictory_severe_review" in e for e in errs)

    # Uncertain review on hand yet still heavily penalized with score=1 -> MUST FAIL!
    harsh_uncertain = _make_stage1_response(
        variant="D",
        hands=[
            _make_hand("p1:left_hand", variant="D", score=1, fs_score=2, severe=False, error_type="hand_blur", severity="obvious"),
            _make_hand("p1:right_hand", variant="D"), _make_hand("p2:left_hand", variant="D"), _make_hand("p2:right_hand", variant="D"),
        ],
        severe_review={"status": "uncertain", "region": "p1:left_hand", "error_type": "fused_fingers", "evidence": "模糊存疑"},
        severe_review_items=[{"status": "uncertain", "region": "p1:left_hand", "error_type": "fused_fingers", "evidence": "模糊存疑"}],
    )
    ok, errs = proto.validate_stage1_response(harsh_uncertain, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert not ok and any("uncertain_review_still_penalized_severely" in e for e in errs)

    # Properly confirmed review for p1:left_hand PASSES!
    valid_confirmed = _make_stage1_response(
        variant="D",
        hands=[bad_hand, _make_hand("p1:right_hand", variant="D"), _make_hand("p2:left_hand", variant="D"), _make_hand("p2:right_hand", variant="D")],
        severe_review={"status": "confirmed", "region": "p1:left_hand", "error_type": "fused_fingers", "evidence": "复核确认融合"},
        severe_review_items=[{"status": "confirmed", "region": "p1:left_hand", "error_type": "fused_fingers", "evidence": "复核确认融合"}],
    )
    ok, errs = proto.validate_stage1_response(valid_confirmed, variant="D", anon_task_id="Task_001", candidate_id="C01")
    assert ok, errs


# ---------------------------------------------------------------------------
# 6. P1-1 & P1-2 Regression: Unrun Arm Returns N/A & V2 39/40 vs 40/40 Dual Audit
# ---------------------------------------------------------------------------


def test_p1_1_unrun_arm_returns_na_and_p1_2_v2_discrepancy_audit(tmp_path: Path):
    out_root, tm_anon = _build_synthetic_dataset(tmp_path)
    # Write V2 reference with 1 severe hand
    v2_ref_p = tmp_path / "v2_ref.json"
    v2_ref_p.write_text(json.dumps({
        "T1_double_v_1345": {
            "hands": {"C01_p2:left_hand": {"is_severe_deformity": True}},
            "faces": {"p1:face": {"identity_rank_groups": [["C01"], ["C02"]], "severe_cids": []}},
        }
    }), encoding="utf-8")

    # Write one archived A1 V2 record reproducing exact T1_double_v_1345/C01 discrepancy (archived=False, revalidated=True)
    v2_a1_dir = tmp_path / "v2_a1"
    v2_a1_dir.mkdir(parents=True)
    v2_parsed = {
        "schema_version": "rl_reward_v2_stage1", "task_id": "T1_double_v_1345", "candidate_id": "C01",
        "faces": [_make_face("p1:face"), _make_face("p2:face")],
        "hands": [
            _make_hand("p1:left_hand", variant="B"),
            _make_hand("p1:right_hand", variant="B"),
            {
                **_make_hand("p2:left_hand", variant="B", score=2, severe=False, error_type="joint_deformation", severity="obvious"),
                "score_distribution": {"0": 0, "1": 35, "2": 55, "3": 10, "4": 0},
            },
            _make_hand("p2:right_hand", variant="B"),
        ],
        "interaction": {
            "region_id": "p1_p2:interaction", "evaluable": False, "visibility": "insufficient_evidence",
            "contact_observation": "", "severe_defect": False, "error_type": "none", "severity": "none",
            "score": None, "score_distribution": None, "confidence": 0.2, "contact_score": None, "evidence": "",
        },
        "body_diagnosis": {"overall_score": 4},
    }
    (v2_a1_dir / "C01_run1.json").write_text(json.dumps({
        "status": "ok", "protocol_valid": False,
        "validation_errors": ["p2:left_hand: severe defect score 2 > 1 cap"],
        "elapsed_s": 20.0, "usage": {"total_tokens": 9000}, "parsed": v2_parsed,
    }), encoding="utf-8")

    res = ev.evaluate_all_arms(out_root=out_root, v2_ref_path=v2_ref_p, s2_layout="3x3")

    # P1-1: D1 has NOT been run -> arm_status == "not_run", confusion counts MUST be None (NOT FN=1, TN=...)!
    d1 = res["metrics_by_arm"]["D1"]
    assert d1["arm_status"] == "not_run"
    assert d1["state_counts"]["not_run"] == 8
    assert d1["severe_error_metrics"]["evaluated_regions"] == 0
    assert d1["severe_error_metrics"]["fn"] is None
    assert d1["severe_error_metrics"]["tn"] is None
    assert d1["effective_training_region_coverage"]["rate"] is None

    # P1-2: A1 preserves archived=0/1 AND revalidated=1/1 + revalidator SHA256 + discrepancy entry!
    a1 = res["metrics_by_arm"]["A1"]
    assert a1["archived_protocol_valid_n"] == "0/1"
    assert a1["revalidated_protocol_valid_n"] == "1/1"
    assert len(a1["revalidator_sha256"]) == 64
    assert len(a1["protocol_valid_discrepancies"]) == 1
    assert a1["protocol_valid_discrepancies"][0]["candidate_id"] == "C01"


# ---------------------------------------------------------------------------
# 7. Core Math Invariants & Upgraded HTML Workbench Regression
# ---------------------------------------------------------------------------


def test_finger_separation_null_non_amplification_and_min_coverage():
    cids = [f"C0{i}" for i in range(1, 9)]
    cand_results = {}
    for i, cid in enumerate(cids):
        topo = 4 if i < 4 else 2
        h = _make_hand("p1:left_hand", variant="C", score=topo, fs_evaluable=False, fs_score=None,
                       attr_scores={"topology": topo, "wrist": 4, "shape": 4, "texture": 4})
        cand_results[cid] = _wrap_valid_job(
            _make_stage1_response(variant="C", candidate_id=cid,
                                  hands=[h, _make_hand("p1:right_hand", variant="C"), _make_hand("p2:left_hand", variant="C"), _make_hand("p2:right_hand", variant="C")]),
            arm="C1", variant="C", cid=cid,
        )
    norm = ev.normalize_stage1_and_stage2(cand_results, {}, cids, arm="C1", anon_task_id="Task_001")
    fus = ev.compute_stage3_v3_for_task(norm, {"by_cid": {}}, cids, arm="C1")
    assert fus["regions"]["p1:left_hand"]["a_absolute"]["C01"] == pytest.approx(0.20, abs=1e-5)
    assert fus["regions"]["p1:left_hand"]["a_absolute"]["C05"] == pytest.approx(-0.20, abs=1e-5)

    assert ev.classify_group_coverage(8, 8)["status"] == "normal"
    assert ev.classify_group_coverage(6, 8)["status"] == "normal_filtered"
    assert ev.classify_group_coverage(4, 8)["status"] == "low_coverage_warning"
    assert ev.classify_group_coverage(3, 8)["skip_group"] is True


def test_html_workbench_has_four_image_strip_masks_and_dynamic_stage2_board(tmp_path: Path):
    out_root, tm_anon = _build_synthetic_dataset(tmp_path)
    cids = tm_anon["read_order"]
    # Simulate D1 eliminating C02 & C05 -> build actual filtered Stage 2 board in dry_run_audit
    runner.execute_stage2_job(
        model_family="gemini", source_arm="D1", tm_anon=tm_anon, dim="p1:face", board_layout="3x3",
        out_path=out_root / "dry_run_audit/S2_3x3_D1/Task_001/p1_face_run1.json",
        extra_forbidden_tokens=[], surviving_cids=["C01", "C03", "C04", "C06", "C07", "C08"],
        excluded_before_stage2={"C02": "eliminated", "C05": "eliminated"},
        dynamic_board_dir=out_root / "dry_run_audit/_filtered_boards/S2_3x3_D1/Task_001", dry_run=True,
    )
    v3_ref_p = tmp_path / "v3_ref.json"
    v3_ref_p.write_text(json.dumps({
        "tasks": {"Task_001": {"whole_body": {"C01": "normal_body", "C02": "confirmed_whole_body_deformity"},
                               "finger_separation": {"C01_p1:left_hand": "normal_closed_fingers", "C04_p2:left_hand": "narrow_adhesion"}}}
    }), encoding="utf-8")

    res = ev.evaluate_all_arms(out_root=out_root, v3_ref_path=v3_ref_p, s2_layout="3x3")
    assert res["v3_reference_coverage"]["independent_images"] == 3
    assert res["v3_reference_coverage"]["total_annotated_regions"] == 4

    eval_dir = out_root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_only = {k: v for k, v in res.items() if k not in ("arms_data", "fusion_data")}
    (eval_dir / "benchmark_summary_3x3.json").write_text(json.dumps(summary_only), encoding="utf-8")
    (eval_dir / "full_fusion_and_arm_data_3x3.json").write_text(
        json.dumps({"arms": res["arms_data"], "fusion": res["fusion_data"]}), encoding="utf-8"
    )
    html_p = html_builder.build_html_report(out_root=out_root, out_html=out_root / "report/v3.html", s2_layout="3x3")
    txt = html_p.read_text(encoding="utf-8")
    assert "标准四图对照" in txt
    assert "仅人工审查·未传模型" in txt
    assert "局部框示意·非训练掩码" in txt
    assert "真实训练 masks.png" in txt
    assert "已物理剔除淘汰候选" in txt
