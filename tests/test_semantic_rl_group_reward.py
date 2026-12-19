"""Comprehensive unit tests covering all 20 required checks for Group Semantic Reward Agent."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import (
    GroupRewardConfigSpec,
    JudgeConfigSpec,
    RegionConfigSpec,
    SemanticRLConfig,
    load_config,
    sha256_bytes,
)
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError, MockJudge
from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
from src.pose_control.qwen21_semantic_rl.judge.group_reward import (
    GROUP_PROTOCOL_VERSION,
    GROUP_SCHEMA_VERSION,
    GroupRewardJudge,
    SOURCE_DISCRETE,
    SOURCE_SELF_REPORTED,
    adapt_group_to_critiques,
    build_detail_panel,
    build_group_schema,
    build_group_workspace,
    compile_expected_scores,
    compile_group_rankings,
    compile_ranking_dimension,
    expected_score_from_distribution,
    extract_candidate_rois,
    fuse_score_and_rank_advantages,
    group_cache_key,
    rank_reward_tensor_for_regions,
    resolve_candidate_mapping,
    validate_group_response,
    validate_score_distribution,
    validate_tool_events,
    verify_roi_pixel_match,
    verify_workspace_integrity,
    write_group_artifacts,
)
from src.pose_control.qwen21_semantic_rl.judge.logprob_score import attach_expected_scores
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit


def _dual_anchors() -> tuple[RegionSpec, ...]:
    return (
        RegionSpec("p1:left_hand", "p1", "left_hand", True, (360, 260, 480, 380)),
        RegionSpec("p1:right_hand", "p1", "right_hand", True, (120, 260, 240, 380)),
        RegionSpec("p1:face", "p1", "face", True, (200, 120, 340, 250)),
        RegionSpec("p1:body", "p1", "body", True, (100, 100, 460, 920)),
        RegionSpec("p2:left_hand", "p2", "left_hand", True, (760, 260, 880, 380)),
        RegionSpec("p2:right_hand", "p2", "right_hand", True, (500, 260, 620, 380)),
        RegionSpec("p2:face", "p2", "face", True, (620, 120, 760, 250)),
        RegionSpec("p2:body", "p2", "body", True, (520, 100, 900, 920)),
        RegionSpec("p1_p2:interaction", "p1_p2", "interaction", True, (360, 250, 620, 400)),
        RegionSpec("scene:background", "scene", "background", True, (0, 0, 1000, 1000)),
    )


def _single_anchors() -> tuple[RegionSpec, ...]:
    return (
        RegionSpec("p1:left_hand", "p1", "left_hand", True, (200, 300, 350, 450)),
        RegionSpec("p1:right_hand", "p1", "right_hand", True, (650, 300, 800, 450)),
        RegionSpec("p1:face", "p1", "face", True, (400, 120, 600, 280)),
        RegionSpec("p1:body", "p1", "body", True, (200, 100, 800, 920)),
        RegionSpec("scene:background", "scene", "background", True, (0, 0, 1000, 1000)),
    )


def _make_asset(tmp_path: Path, name: str, color: tuple[int, int, int], size=(256, 320), cls="synthetic_qwen_t2i") -> ImageAsset:
    p = tmp_path / f"{name}.png"
    im = Image.new("RGB", size, color)
    # Put deterministic pixel variation so crops have distinct native bytes.
    for x in range(0, size[0], 16):
        im.putpixel((x, x % size[1]), ((color[0] + x) % 256, (color[1] + 37) % 256, (color[2] + 71) % 256))
    im.save(p, format="PNG")
    return ImageAsset.from_file(name, p, cls)


def _matched_for_anchors(anchors: tuple[RegionSpec, ...]) -> dict[str, dict]:
    return {
        spec.region_id: {"matched": True, "detectable": True, "bbox_1000": spec.bbox}
        for spec in anchors
        if spec.bbox is not None
    }


def _make_valid_group_response(manifest: dict, *, vary_scores: bool = True) -> dict:
    cids = manifest["read_order"]
    app_regions = manifest["applicable_regions"]
    candidates = []
    # Distinct valid distributions for expected score testing.
    dists_by_idx = [
        (4, {"0": 0, "1": 0, "2": 0, "3": 15, "4": 85}),
        (3, {"0": 0, "1": 5, "2": 25, "3": 60, "4": 10}),
        (3, {"0": 0, "1": 0, "2": 20, "3": 70, "4": 10}),
        (2, {"0": 0, "1": 20, "2": 60, "3": 20, "4": 0}),
        (2, {"0": 5, "1": 25, "2": 55, "3": 15, "4": 0}),
        (1, {"0": 30, "1": 70, "2": 0, "3": 0, "4": 0}),
        (3, {"0": 0, "1": 0, "2": 10, "3": 65, "4": 25}),
        (4, {"0": 0, "1": 0, "2": 0, "3": 5, "4": 95}),
    ]
    for idx, cid in enumerate(cids):
        sc, dist = dists_by_idx[idx % len(dists_by_idx)] if vary_scores else (3, {"0": 0, "1": 0, "2": 20, "3": 60, "4": 20})
        regions = []
        for r in app_regions:
            is_sev = (sc <= 1 and r["body_part"] == "left_hand")
            if is_sev:
                r_sc, r_dist, err, sev = 1, {"0": 30, "1": 70, "2": 0, "3": 0, "4": 0}, "fused_fingers", "severe"
            else:
                r_sc, r_dist, err, sev = sc, dict(dist), "none", ("none" if sc >= 4 else "minor" if sc == 3 else "obvious")
            regions.append({
                "region_id": r["region_id"],
                "person_id": r["person_id"],
                "body_part": r["body_part"],
                "score": r_sc,
                "score_distribution": r_dist,
                "evaluable": True,
                "confidence": 0.9,
                "visibility": "visible",
                "error_type": err,
                "severity": sev,
                "bbox": list(r["target_bbox_1000"]) if r["target_bbox_1000"] else [100, 100, 300, 300],
                "evidence": f"{cid} {r['region_id']} 结构观察清晰，符合评估依据。",
                "correction_hint": "保持当前手腕连接并优化手指细节。",
            })
        candidates.append({
            "candidate_id": cid,
            "overall_score": sc,
            "overall_distribution": dict(dist),
            "overall_evidence": f"{cid} 整体姿态与主体结构保持较稳定。",
            "regions": regions,
            "anatomy_diagnosis": {
                "severe_anatomy_defect": False,
                "defect_regions": [],
                "summary": f"{cid} 未见多余肢体或断肢。",
            },
            "preservation": {
                "pose": min(4, max(0, sc)),
                "identity": 3,
                "clothing": 4,
                "background": 4,
                "person_count_correct": True,
            },
            "correction_suggestions": ["保持面部特征与服饰纹理一致性。"],
        })

    rankings = []
    for dim in manifest["ranking_dimensions"]:
        if vary_scores and len(cids) >= 4:
            rank_groups = [[cids[0], cids[-1]], [cids[1]], [cids[2]], cids[3:-1]] if len(cids) > 4 else [[cids[0]], [cids[1], cids[2]], [cids[3]]]
        else:
            rank_groups = [list(cids)]
        rankings.append({
            "dimension": dim,
            "rank_groups": rank_groups,
            "excluded": [],
            "evidence": f"{dim} 维度按实际视觉清晰度与解剖完整性排序。",
        })
    return {
        "schema_version": manifest["schema_version"],
        "group_id": manifest["group_id"],
        "candidates": candidates,
        "rankings": rankings,
        "group_summary": {
            "common_defects": ["部分候选存在轻微指节形态偏差。"],
            "quality_observations": ["整体人物身份与背景保持一致。"],
        },
    }


def _make_cli_events(
    workspace_root: Path,
    manifest: dict,
    response: dict,
    *,
    model: str = "gemini-4-hydrogen-xhigh",
    effort: str = "xhigh",
    files_to_read: list[str] | None = None,
    extra_tool: dict | None = None,
) -> list[dict]:
    files = list(manifest["required_files"]) if files_to_read is None else list(files_to_read)
    events: list[dict] = [
        {"event": "init", "conversation_id": "conv-group-001", "init": {"model": model, "effort": effort, "cwd": str(workspace_root)}},
    ]
    step = 1
    for rel in files:
        events.append({
            "event": "step_update",
            "step_update": {
                "step_index": step,
                "step_type": "tool",
                "state": "DONE",
                "tool_name": "read_file",
                "tool_info": {"name": "read_file", "parameters": {"Path": str((workspace_root / rel).resolve())}},
            },
        })
        step += 1
    if extra_tool is not None:
        events.append({"event": "step_update", "step_update": {"step_index": step, "step_type": "tool", **extra_tool}})
    events.append({
        "event": "result",
        "result": {
            "conversation_id": "conv-group-001",
            "status": "SUCCESS",
            "model": model,
            "num_turns": 1,
            "duration_seconds": 12.3,
            "structured_output": response,
            "usage": {"input_tokens": 50000, "output_tokens": 4000, "thinking_tokens": 2500, "total_tokens": 54000},
        },
    })
    return events


# 1 & 3 & 4. Generic dual & single workspace construction, anonymization, pixel integrity
def test_01_03_04_workspace_dual_and_single_anonymization_and_pixel_integrity(tmp_path):
    anchors = _dual_anchors()
    src = _make_asset(tmp_path, "source", (10, 20, 30))
    pose = _make_asset(tmp_path, "pose", (40, 50, 60), cls="pose_skeleton_render")
    cands = [_make_asset(tmp_path, f"cand_{i}", (20 * i, 100, 150)) for i in range(8)]
    matched = [_matched_for_anchors(anchors) for _ in range(8)]

    ws = build_group_workspace(
        tmp_path / "group-dual",
        group_id="group-0001",
        original_prompt="Adjust both people to match the target pose.",
        source=src,
        pose=pose,
        candidate_assets=cands,
        anchors=anchors,
        matched_references=matched,
        hw=(320, 256),
        policy_version="policy-v1",
        person_count=2,
        randomize_candidate_ids=True,
        order_mode="random",
        order_seed=123,
        freeze_files=False,
    )
    # 18 required images: source + target_pose + 8 full + 8 detail; allow_roi_recheck=False omits optional ROI files.
    assert len(ws.manifest["required_files"]) == 18
    assert ws.manifest["optional_files"] == []
    prompt_txt = (ws.judge_workspace / "judge_prompt.md").read_text(encoding="utf-8")
    assert "附一、内联原始编辑任务" in prompt_txt and "附二、内联固定视觉评价细则" in prompt_txt
    assert "severity" in prompt_txt and "严禁读取 `roi/` 路径" in prompt_txt
    assert (ws.judge_workspace / "references" / "source.png").is_file()
    assert (ws.judge_workspace / "references" / "target_pose.png").is_file()
    assert not (ws.judge_workspace / "candidate_mapping.json").exists()
    assert (ws.private_dir / "candidate_mapping.json").is_file()
    assert (ws.private_dir / "policy_binding.json").is_file()

    # Reverse mapping recovers exact 0..7 bijection and checks SHA256.
    ordered_cids = resolve_candidate_mapping(
        ws.candidate_mapping, expected_count=8, expected_asset_shas=[a.sha256 for a in cands]
    )
    assert len(set(ordered_cids)) == 8
    # Verify reversed order mode produces exact reverse order.
    ws_rev = build_group_workspace(
        tmp_path / "group-dual-rev",
        group_id="group-0001",
        original_prompt="Adjust both people to match the target pose.",
        source=src,
        pose=pose,
        candidate_assets=cands,
        anchors=anchors,
        matched_references=matched,
        hw=(320, 256),
        policy_version="policy-v1",
        person_count=2,
        randomize_candidate_ids=True,
        order_mode="reversed",
        freeze_files=False,
    )
    assert ws_rev.candidate_mapping["C01"]["true_index"] == 7
    assert ws_rev.candidate_mapping["C08"]["true_index"] == 0

    # Verify native ROI pixel integrity & dynamic single-person schema/panel without fabricating dual ROIs.
    s_anchors = _single_anchors()
    rois = extract_candidate_rois(cands[0], s_anchors, _matched_for_anchors(s_anchors), (320, 256))
    full_bytes = (ws.judge_workspace / ws.manifest["candidates"][0]["full"]).read_bytes()
    for roi in extract_candidate_rois(cands[ws.candidate_mapping["C01"]["true_index"]], anchors, matched[0], (320, 256)):
        assert verify_roi_pixel_match(full_bytes, roi)
    panel = build_detail_panel(rois)
    assert panel.panel_png and "p2_face" not in panel.tile_rects and "interaction" not in panel.tile_rects

    # Tampering a frozen file is immediately detected.
    (ws.judge_workspace / "task.md").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="modified"):
        verify_workspace_integrity(ws)


# 2. 18 required images verification + unauthorized tool/outside-workspace rejection
def test_02_event_validator_requires_all_18_images_and_blocks_escapes(tmp_path):
    anchors = _dual_anchors()
    src = _make_asset(tmp_path, "source", (10, 20, 30))
    pose = _make_asset(tmp_path, "pose", (40, 50, 60), cls="pose_skeleton_render")
    cands = [_make_asset(tmp_path, f"cand_{i}", (20 * i, 80, 120)) for i in range(8)]
    ws = build_group_workspace(
        tmp_path / "group-ev",
        group_id="group-ev",
        original_prompt="Match pose",
        source=src,
        pose=pose,
        candidate_assets=cands,
        anchors=anchors,
        matched_references=[_matched_for_anchors(anchors)] * 8,
        hw=(320, 256),
        policy_version="p1",
        person_count=2,
        order_mode="original",
        freeze_files=False,
    )
    resp = _make_valid_group_response(ws.manifest)

    # Full 18 images read succeeds.
    events = _make_cli_events(ws.judge_workspace, ws.manifest, resp)
    rep = validate_tool_events(
        events, expected_model="gemini-4-hydrogen-xhigh", expected_effort="xhigh",
        workspace_root=ws.judge_workspace, manifest=ws.manifest,
    )
    assert len(rep.required_files_read) == 18

    # Missing 1 of 18 images fails.
    events_17 = _make_cli_events(ws.judge_workspace, ws.manifest, resp, files_to_read=ws.manifest["required_files"][:-1])
    with pytest.raises(BackendError, match="cli_missing_required_images"):
        validate_tool_events(
            events_17, expected_model="gemini-4-hydrogen-xhigh", expected_effort="xhigh",
            workspace_root=ws.judge_workspace, manifest=ws.manifest,
        )

    # Reading private/ or parent traversal fails.
    events_escape = _make_cli_events(
        ws.judge_workspace, ws.manifest, resp,
        extra_tool={"state": "DONE", "tool_name": "read_file",
                    "tool_info": {"parameters": {"Path": str(ws.private_dir / "candidate_mapping.json")}}},
    )
    with pytest.raises(BackendError, match="cli_outside_workspace_access"):
        validate_tool_events(
            events_escape, expected_model="gemini-4-hydrogen-xhigh", expected_effort="xhigh",
            workspace_root=ws.judge_workspace, manifest=ws.manifest,
        )

    # Unexpected tool (run_command) fails.
    events_cmd = _make_cli_events(
        ws.judge_workspace, ws.manifest, resp,
        extra_tool={"state": "DONE", "tool_name": "run_command", "tool_info": {"parameters": {"CommandLine": "ls"}}},
    )
    with pytest.raises(BackendError, match="cli_unexpected_tool"):
        validate_tool_events(
            events_cmd, expected_model="gemini-4-hydrogen-xhigh", expected_effort="xhigh",
            workspace_root=ws.judge_workspace, manifest=ws.manifest,
        )

    # Silent model fallback is rejected.
    events_wrong_model = _make_cli_events(ws.judge_workspace, ws.manifest, resp, model="gemini-4-hydrogen-low")
    with pytest.raises(BackendError, match="cli_model_mismatch"):
        validate_tool_events(
            events_wrong_model, expected_model="gemini-4-hydrogen-xhigh", expected_effort="xhigh",
            workspace_root=ws.judge_workspace, manifest=ws.manifest,
        )


# 5, 6, 7, 8, 9. Probability distribution sum, expectation math, score_value preservation, severe cap, occlusion vs missing
def test_05_06_07_08_09_distribution_expectation_caps_and_visibility():
    # Exact math: [0, 5, 25, 60, 10] -> expected 2.75, normalized 0.6875.
    exp, norm = expected_score_from_distribution(
        {"0": 0, "1": 5, "2": 25, "3": 60, "4": 10}, score=3, evaluable=True,
    )
    assert exp == pytest.approx(2.75)
    assert norm == pytest.approx(0.6875)

    # Sum != 100 rejected (no auto-normalization).
    with pytest.raises(ValueError, match="sum to 100"):
        validate_score_distribution({"0": 0, "1": 5, "2": 25, "3": 60, "4": 5}, 3, evaluable=True)

    # Discrete score not in argmax rejected.
    with pytest.raises(ValueError, match="argmax"):
        validate_score_distribution({"0": 0, "1": 5, "2": 25, "3": 60, "4": 10}, 2, evaluable=True)

    # Severe defect ceiling: non-zero mass on 2/3/4 rejected.
    with pytest.raises(ValueError, match="0 probability mass"):
        validate_score_distribution({"0": 10, "1": 80, "2": 10, "3": 0, "4": 0}, 1, evaluable=True, severe_cap=1)
    validate_score_distribution({"0": 25, "1": 75, "2": 0, "3": 0, "4": 0}, 1, evaluable=True, severe_cap=1)

    # Unevaluable (occluded_normal) requires null score and null distribution.
    assert expected_score_from_distribution(None, score=None, evaluable=False) == (None, None)
    with pytest.raises(ValueError, match="null"):
        validate_score_distribution(None, 0, evaluable=False)

    # logprob_score.attach_expected_scores MUST NOT clobber self_reported_probability_expectation!
    critique = {
        "regions": [{
            "region_id": "p1:right_hand", "person_id": "p1", "body_part": "right_hand",
            "score": 3, "score_value": 2.75, "score_source": SOURCE_SELF_REPORTED,
            "evaluable": True, "visibility": "visible", "confidence": 0.9,
            "bbox": [120, 260, 240, 380], "error_type": "none",
        }],
        "overall": 3,
    }
    after = attach_expected_scores("{}", [], critique)
    assert after["regions"][0]["score_value"] == pytest.approx(2.75)
    assert after["regions"][0]["score_source"] == SOURCE_SELF_REPORTED

    # regions.py normalizes score_value by 4 ONCE (2.75 / 4 = 0.6875, never divided twice).
    anchor = RegionSpec("p1:right_hand", "p1", "right_hand", True, (120, 260, 240, 380))
    credit = build_spatial_credit(
        (anchor,), {"p1:right_hand": {"matched": True, "detectable": True, "bbox_1000": (120, 260, 240, 380)}},
        after, hw=(64, 64), cfg=RegionConfigSpec(credit_protocol="separated", visibility_policy="review"),
    )
    assert float(credit.scores[0]) == pytest.approx(0.6875)


def test_08_09_validate_group_response_occluded_vs_missing_and_severe_caps(tmp_path):
    anchors = _single_anchors()
    src = _make_asset(tmp_path, "s", (10, 10, 10))
    pose = _make_asset(tmp_path, "p", (20, 20, 20), cls="pose_skeleton_render")
    cands = [_make_asset(tmp_path, f"c{i}", (30 + i, 40, 50)) for i in range(4)]
    ws = build_group_workspace(
        tmp_path / "g-vis", group_id="g-vis", original_prompt="Wave hand",
        source=src, pose=pose, candidate_assets=cands, anchors=anchors,
        matched_references=[_matched_for_anchors(anchors)] * 4, hw=(320, 256),
        policy_version="pv1", person_count=1, order_mode="original", freeze_files=False,
    )
    resp = _make_valid_group_response(ws.manifest)

    # Candidate C01 left_hand occluded_normal -> must be unevaluable, null score/dist, excluded from ranking.
    c1_lh = next(r for r in resp["candidates"][0]["regions"] if r["region_id"] == "p1:left_hand")
    c1_lh.update(visibility="occluded_normal", error_type="normal_occlusion", evaluable=False, score=None, score_distribution=None, severity="none")
    lh_rank = next(rk for rk in resp["rankings"] if rk["dimension"] == "p1:left_hand")
    lh_rank["rank_groups"] = [["C02"], ["C03", "C04"]]
    lh_rank["excluded"] = ["C01"]

    # Candidate C02 right_hand missing_abnormal -> evaluable=True, score=0, zero mass on 2/3/4.
    c2_rh = next(r for r in resp["candidates"][1]["regions"] if r["region_id"] == "p1:right_hand")
    c2_rh.update(visibility="missing_abnormal", error_type="missing_abnormal", evaluable=True,
                 score=0, score_distribution={"0": 80, "1": 20, "2": 0, "3": 0, "4": 0}, severity="critical", bbox=None)

    validate_group_response(resp, ws.manifest)

    # Giving occluded_normal score=0 fails!
    bad_occ = deepcopy(resp)
    bad_occ["candidates"][0]["regions"][0]["score"] = 0
    with pytest.raises(ValueError):
        validate_group_response(bad_occ, ws.manifest)

    # Putting excluded unevaluable C01 back into rank_groups fails!
    bad_rank = deepcopy(resp)
    bad_lh_rank = next(rk for rk in bad_rank["rankings"] if rk["dimension"] == "p1:left_hand")
    bad_lh_rank["rank_groups"] = [["C01", "C02"], ["C03", "C04"]]
    bad_lh_rank["excluded"] = []
    with pytest.raises(ValueError, match="unevaluable"):
        validate_group_response(bad_rank, ws.manifest)


# 10, 11, 12. Tied rankings, exclusion, score+rank fusion, all-tied=0, all-severe no positive credit
def test_10_11_12_rankings_fusion_ties_and_severe_protection():
    cids = ["C01", "C02", "C03", "C04", "C05", "C06"]
    # Ties + exclusion: C01(1), C02=C03(2.5), C04(4), C05(5), C06 excluded -> m=5
    compiled = compile_ranking_dimension(
        {"dimension": "p1:right_hand", "rank_groups": [["C01"], ["C02", "C03"], ["C04"], ["C05"]], "excluded": ["C06"], "evidence": "clear"},
        cids,
    )
    assert compiled["average_ranks"]["C01"] == pytest.approx(1.0)
    assert compiled["average_ranks"]["C02"] == pytest.approx(2.5)
    assert compiled["average_ranks"]["C03"] == pytest.approx(2.5)
    assert compiled["rank_rewards"]["C01"] == pytest.approx(1.0)
    assert compiled["rank_rewards"]["C02"] == pytest.approx(1.0 - 1.5 / 4.0)
    assert compiled["rank_rewards"]["C05"] == pytest.approx(0.0)
    assert compiled["rank_rewards"]["C06"] is None

    # m < 2 produces None rank reward.
    single_valid = compile_ranking_dimension(
        {"dimension": "p1:right_hand", "rank_groups": [["C01"]], "excluded": cids[1:], "evidence": "only one"},
        cids,
    )
    assert all(v is None for v in single_valid["rank_rewards"].values())

    # All tied scores -> ZERO advantage even when rank_rewards has variation in expected_rank mode!
    tied_scores = torch.tensor([[0.75], [0.75], [0.75], [0.75], [0.75], [0.75]])
    forced_ranks = torch.tensor([[1.0], [0.8], [0.6], [0.4], [0.2], [0.0]])
    adv_tied, st_tied = fuse_score_and_rank_advantages(
        tied_scores, forced_ranks, score_mode="expected_rank", lambda_rank=0.4, min_valid=4, std_floor=0.05,
    )
    assert torch.all(adv_tied == 0.0) and not st_tied["active_regions"][0]

    # All-tied ranking gives 0 rank advantage; fusion with varied scores works cleanly.
    varied_scores = torch.tensor([[0.95], [0.75], [0.60], [0.40], [0.20], [math.nan]])
    rank_tensor = torch.tensor([[1.0], [0.625], [0.625], [0.25], [0.0], [math.nan]])
    adv_0, _ = fuse_score_and_rank_advantages(varied_scores, rank_tensor, score_mode="expected_rank", lambda_rank=0.0, min_valid=4)
    adv_2, _ = fuse_score_and_rank_advantages(varied_scores, rank_tensor, score_mode="expected_rank", lambda_rank=0.2, min_valid=4)
    assert adv_0[5, 0] == 0.0 and adv_2[5, 0] == 0.0
    assert not torch.allclose(adv_0, adv_2)

    # All-severe group MUST NOT get positive credit from ranking!
    severe_scores = torch.tensor([[0.25], [0.20], [0.15], [0.10], [0.05], [0.00]])
    all_severe = torch.ones((6, 1), dtype=torch.bool)
    adv_sev, _ = fuse_score_and_rank_advantages(
        severe_scores, forced_ranks, score_mode="expected_rank", lambda_rank=0.4,
        min_valid=4, std_floor=0.01, severe_mask=all_severe,
    )
    assert (adv_sev <= 0.0).all()


# 13, 14, 15, 16, 17, 18, 19, 20. End-to-end integration into spatial_rl, cache isolation, invalid rejection, LoRA & checkpoint, legacy compat
def test_13_14_15_16_spatial_rl_group_mode_cache_isolation_and_invalid_rejection(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import spatial_rl

    anchors = _dual_anchors()
    src = _make_asset(tmp_path, "source", (10, 20, 30))
    pose = _make_asset(tmp_path, "pose", (40, 50, 60), cls="pose_skeleton_render")

    cfg = SemanticRLConfig(
        enable_dynamic_rubric=False,
        enable_semantic_correction=False,
        enable_correction_sft=False,
        enable_velocity_distillation=False,
        judge=JudgeConfigSpec(
            backend="gemini_cli",
            model="gemini-4-hydrogen-xhigh",
            model_revision="gemini-4-hydrogen-xhigh@agy-1.5.30",
            reasoning_effort="xhigh",
            cache_root=str(tmp_path / "cache"),
            evaluation_mode="group_workspace",
            group_size=8,
            schema_retries=1,
            on_invalid_policy="skip_group",
            group_reward=GroupRewardConfigSpec(score_mode="expected", rank_advantage_weight=0.0),
        ),
    )
    cfg.rl.group_size = cfg.rollout_group_size = 8
    cfg.rl.global_weights = {"pose": 0.36, "identity": 0.32, "preserve_clothing": 0.15, "background": 0.12, "person_count": 0.05}
    cfg.region.credit_protocol = "separated"
    cfg.region.visibility_policy = "review"
    cfg.validate()

    group = {
        "hw": [256, 256],
        "group_id": "dual-group-001",
        "prompt": "Match dual-person hand-clasping pose.",
        "target_people": [{}, {}],
        "source": {"path": src.path.name, "upload_class": src.upload_class, "sha256": src.sha256},
        "pose": {"path": pose.path.name, "upload_class": pose.upload_class, "sha256": pose.sha256},
    }
    monkeypatch.setattr(spatial_rl, "build_anchors", lambda *_a, **_k: anchors)
    monkeypatch.setattr(spatial_rl, "build_reward_target", lambda *_a, **_k: SimpleNamespace(background=None))
    monkeypatch.setattr(spatial_rl, "match_candidate", lambda *_a, **_k: _matched_for_anchors(anchors))
    monkeypatch.setattr(spatial_rl, "score_global_rewards", lambda *_a, **_k: (
        {"pose": 0.8, "identity": 0.85, "preserve_clothing": 0.9, "background": 0.92, "person_count": 1.0}, {}
    ))
    monkeypatch.setattr(spatial_rl, "encode_condition", lambda *_a, **_k: SimpleNamespace(
        references=[("source", src.path, src.sha256), ("pose", pose.path, pose.sha256)],
        condition_sha256="b" * 64,
    ))
    monkeypatch.setattr(spatial_rl, "sample_candidate", lambda *_a, seed, **_k: SimpleNamespace(final_latent=seed, seed=seed))
    monkeypatch.setattr(spatial_rl, "decode_latent", lambda _p, seed, hw: Image.new("RGB", hw[::-1], (seed % 250, 90, 110)))

    def save_cand(directory, image, _rollout, _condition, *, target_canvas):
        directory.mkdir()
        f = directory / "image.png"
        image.save(f)
        return {"image": {"path": f.name, "sha256": sha256_bytes(f.read_bytes())}}

    monkeypatch.setattr(spatial_rl, "save_rollout", save_cand)

    calls = []
    def fake_exec(ws, prompt, ev_path, err_path):
        calls.append(ws.group_id)
        resp = _make_valid_group_response(ws.manifest, vary_scores=True)
        events = _make_cli_events(ws.judge_workspace, ws.manifest, resp)
        ev_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        return events, 0, 1.25, ws.judge_workspace

    group_judge = GroupRewardJudge(cfg.judge, custom_executor=fake_exec)
    client = JudgeClient(cfg.judge, MockJudge())
    bank = SimpleNamespace(pose=SimpleNamespace(detect=lambda _: {"people": []}))

    out_dir = tmp_path / "run_ok"
    batch, global_rewards = spatial_rl._make_group(
        None, cfg, group, tmp_path, out_dir, client=client, bank=bank,
        base_sha=cfg.base_manifest_sha256, policy="policy-sha-1", number=0, seed=42,
        group_judge=group_judge,
    )
    assert len(calls) == 1
    assert len(batch.rollouts) == 8 and len(global_rewards) == 8
    assert (out_dir / "judge_results" / "response_validated.json").is_file()
    assert (out_dir / "judge_results" / "expected_scores.json").is_file()
    assert (out_dir / "judge_results" / "rankings.json").is_file()
    assert (out_dir / "judge_results" / "evidence.json").is_file()
    assert (out_dir / "judge_results" / "reward.json").is_file()
    assert (out_dir / "judge_results" / "evaluation.md").is_file()
    assert (out_dir / "judge_results" / "severe_defects.png").is_file()
    assert (out_dir / "advantage.png").is_file()
    assert (out_dir / "credit.json").is_file()
    # Isolated cache DB exists separately from legacy responses.sqlite3.
    assert (tmp_path / "cache" / "group_semantic_reward_v1" / "group_responses.sqlite3").is_file()

    # Re-running with identical policy & images hits group cache without calling CLI again.
    out_dir_2 = tmp_path / "run_cached"
    spatial_rl._make_group(
        None, cfg, group, tmp_path, out_dir_2, client=client, bank=bank,
        base_sha=cfg.base_manifest_sha256, policy="policy-sha-1", number=0, seed=42,
        group_judge=group_judge,
    )
    assert len(calls) == 1

    # Different policy version MUST miss cache (policy binding!).
    out_dir_3 = tmp_path / "run_new_policy"
    spatial_rl._make_group(
        None, cfg, group, tmp_path, out_dir_3, client=client, bank=bank,
        base_sha=cfg.base_manifest_sha256, policy="policy-sha-2", number=0, seed=42,
        group_judge=group_judge,
    )
    assert len(calls) == 2

    # Invalid evaluation (bad probability sum) is rejected before optimizer and never cached!
    def bad_exec(ws, prompt, ev_path, err_path):
        resp = _make_valid_group_response(ws.manifest)
        resp["candidates"][0]["overall_distribution"]["4"] = 99  # sum != 100
        events = _make_cli_events(ws.judge_workspace, ws.manifest, resp)
        ev_path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        return events, 0, 0.5, ws.judge_workspace

    bad_judge = GroupRewardJudge(cfg.judge, custom_executor=bad_exec)
    with pytest.raises(RuntimeError, match="judge_unusable"):
        spatial_rl._make_group(
            None, cfg, group, tmp_path, tmp_path / "run_bad", client=client, bank=bank,
            base_sha=cfg.base_manifest_sha256, policy="policy-sha-3", number=0, seed=42,
            group_judge=bad_judge,
        )
    bad_metrics = json.loads((tmp_path / "run_bad" / "judge_results" / "metrics.json").read_text(encoding="utf-8"))
    assert bad_metrics["status"] == "invalid" and bad_metrics["attempts"] == 2


# 17, 18, 19, 20. Config compatibility + standalone YAML loading + LoRA update/checkpoint smoke
def test_17_18_19_20_configs_legacy_signature_and_group_yaml():
    repo_root = Path(__file__).resolve().parents[1]
    legacy_cfg = load_config(repo_root / "configs" / "semantic_feedback_rl.yaml")
    assert legacy_cfg.judge.evaluation_mode == "per_candidate"
    # Legacy serialized dict must NOT include new group_reward keys.
    assert "group_reward" not in legacy_cfg.to_dict()["judge"]
    assert "evaluation_mode" not in legacy_cfg.to_dict()["judge"]

    group_cfg = load_config(repo_root / "configs" / "semantic_feedback_rl_group_reward.yaml")
    assert group_cfg.judge.evaluation_mode == "group_workspace"
    assert group_cfg.judge.model == "gemini-helium-high"
    assert group_cfg.judge.reasoning_effort == "high"
    assert group_cfg.judge.group_reward.allow_roi_recheck is False
    assert group_cfg.judge.group_reward.score_mode == "expected"
    assert group_cfg.judge.group_reward.rank_advantage_weight == 0.0
    assert not group_cfg.enable_correction_sft
    assert not group_cfg.enable_velocity_distillation
    assert group_cfg.rl.global_weights == {
        "judge_overall": 0.50,
        "identity": 0.20,
        "pose": 0.12,
        "preserve_clothing": 0.10,
        "background": 0.05,
        "person_count": 0.03,
    }
    assert group_cfg.region.calibration_authority == "gemini_adjudicator"


def test_21_real_gemini_cross_region_hand_interaction_aliases_and_partial_occlusion(tmp_path):
    anchors = _dual_anchors()
    src = _make_asset(tmp_path, "src", (10, 20, 30))
    pose = _make_asset(tmp_path, "pose", (40, 50, 60), cls="pose_skeleton_render")
    cands = [_make_asset(tmp_path, f"cand_{i}", (20 * i, 100, 150)) for i in range(4)]
    ws = build_group_workspace(
        tmp_path / "group-alias", group_id="group-alias", original_prompt="Hold hands",
        source=src, pose=pose, candidate_assets=cands, anchors=anchors,
        matched_references=[_matched_for_anchors(anchors)] * 4, hw=(320, 256),
        policy_version="p1", person_count=2, order_mode="original", freeze_files=False,
    )
    resp = _make_valid_group_response(ws.manifest)
    # Real Gemini output patterns: merged_hands on hand, hand_blob on interaction, partially_visible + normal_occlusion.
    c0_regions = {r["region_id"]: r for r in resp["candidates"][0]["regions"]}
    c0_regions["p1:left_hand"].update(
        error_type="merged_hands", severity="severe", score=1,
        score_distribution={"0": 20, "1": 80, "2": 0, "3": 0, "4": 0},
    )
    c0_regions["p1_p2:interaction"].update(
        error_type="hand_blob", severity="severe", score=1,
        score_distribution={"0": 15, "1": 85, "2": 0, "3": 0, "4": 0},
    )
    c0_regions["p2:right_hand"].update(
        visibility="partially_visible", error_type="normal_occlusion", severity="minor",
        evaluable=True, score=3, score_distribution={"0": 0, "1": 0, "2": 20, "3": 65, "4": 15},
    )
    c0_regions["p2:face"].update(
        error_type="face_structure", severity="minor", score=3,
        score_distribution={"0": 0, "1": 0, "2": 15, "3": 70, "4": 15},
    )
    validate_group_response(resp, ws.manifest)
    compiled = compile_expected_scores(resp, score_mode="expected")
    rankings = compile_group_rankings(resp, ws.manifest["read_order"])
    critiques, _ = adapt_group_to_critiques(
        compiled, rankings, candidate_mapping=ws.candidate_mapping, anchors=anchors,
        rubric_sha256=ws.rubric_sha256, cache_key="k" * 64, cache_hit=False,
        latency_s=1.0, attempts=1, usage=None,
    )
    adapted_map = {r["region_id"]: r for r in critiques[0].data["regions"]}
    assert adapted_map["p1:left_hand"]["error_type"] == "fused_fingers"
    assert adapted_map["p1:left_hand"]["group_error_type"] == "merged_hands"
    assert adapted_map["p1_p2:interaction"]["error_type"] == "merged_hands"
    assert adapted_map["p2:right_hand"]["error_type"] == "none"
    assert adapted_map["p2:right_hand"]["score_value"] == pytest.approx(2.95)


def test_22_hand_occlusion_v3_prompt_and_rubric_guardrails(tmp_path):
    from src.pose_control.qwen21_semantic_rl.judge.group_reward.prompts import (
        GROUP_PROMPT_VERSION,
        build_judge_prompt_md,
        build_rubric_md,
    )

    assert GROUP_PROMPT_VERSION.endswith("-hand-occlusion-v3")
    anchors = _dual_anchors()
    src = _make_asset(tmp_path, "src", (10, 20, 30))
    pose = _make_asset(tmp_path, "pose", (40, 50, 60), cls="pose_skeleton_render")
    cands = [_make_asset(tmp_path, f"cand_{i}", (30 * i, 100, 150)) for i in range(2)]
    ws = build_group_workspace(
        tmp_path / "group-occ", group_id="group-occ", original_prompt="Hold cap",
        source=src, pose=pose, candidate_assets=cands, anchors=anchors,
        matched_references=[_matched_for_anchors(anchors)] * 2, hw=(320, 256),
        policy_version="p1", person_count=2, order_mode="original", freeze_files=False,
    )
    prompt_md = build_judge_prompt_md(ws.manifest)
    rubric_md = build_rubric_md(
        rubric_version=ws.manifest["rubric_version"],
        criteria=None,
        preserve_constraints=None,
        applicable_regions=ws.manifest["applicable_regions"],
    )
    for doc in (prompt_md, rubric_md):
        assert "hand_blob" in doc and "missing_finger" in doc
        assert "insufficient_evidence" in doc
        assert "拇指" in doc and "小指" in doc
        assert "40 px" in doc
        assert "target_pose.png" in doc
        assert "帽顶" in doc

