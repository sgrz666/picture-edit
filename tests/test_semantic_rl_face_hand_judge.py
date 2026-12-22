"""Offline checks for blind face/hand scoring. No model or CLI calls."""

from copy import deepcopy

import pytest
from jsonschema import Draft7Validator
from PIL import Image

from src.pose_control.qwen21_semantic_rl.config import JudgeConfigSpec, sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
from src.pose_control.qwen21_semantic_rl.judge.group_reward import (
    GroupRewardJudge, adapt_group_to_critiques, build_group_workspace, group_cache_key,
    validate_group_response, validate_tool_events, verify_manifest, verify_workspace_integrity,
)
from src.pose_control.qwen21_semantic_rl.judge.group_reward.reward_adapter import core_critique
from src.pose_control.qwen21_semantic_rl.judge.schema import validate_critique
from tests.test_semantic_rl_group_reward import (
    _dual_anchors, _make_asset, _make_cli_events, _make_valid_group_response, _matched_for_anchors, _single_anchors,
)


FACE, HAND = "face_roi_board.png", "hand_roi_board.png"


def _workspace(root, *, dual=True, miss=False, count=8):
    anchors = _dual_anchors() if dual else _single_anchors()
    refs = [_matched_for_anchors(anchors) for _ in range(count)]
    refs[-1]["p1:left_hand"]["wrist_1000"] = (340, 510)
    if miss:
        refs[0]["p1:left_hand"].update(detectable=False, bbox_1000=None)
    return build_group_workspace(
        root / "group", group_id="group1", original_prompt="Move hands.",
        source=_make_asset(root, "source", (85, 35, 5), size=(1024, 800)),
        pose=_make_asset(root, "pose", (10, 20, 30), cls="pose_skeleton_render"),
        candidate_assets=[_make_asset(root, f"asset{i}", (10 + i, 80, 65)) for i in range(count)],
        anchors=anchors, matched_references=refs, hw=(320, 256), policy_version="frozen",
        person_count=2 if dual else 1, person_mapping=[["p1", "p2"], ["p2", "p1"]] if dual else [],
        order_mode="reversed", face_hand=True, freeze_files=False,
        source_face_boxes={"p1": (150, 120, 300, 310), "p2": (700, 150, 850, 330)} if dual else {"p1": None},
    )


def test_boards_are_bound_to_source_mapping_candidate_pixels_and_anatomical_rows(tmp_path):
    ws = _workspace(tmp_path, miss=True)
    m = ws.manifest
    assert m["required_files"][-2:] == [FACE, HAND] and len(set(m["required_files"])) == 20
    assert not {"body", "background"} & {r["body_part"] for r in m["applicable_regions"]}
    assert "anatomy" not in m["ranking_dimensions"]
    err_enum = ws.schema["properties"]["candidates"]["items"]["properties"]["regions"]["items"]["properties"]["error_type"]["enum"]
    assert "fused_limbs" not in err_enum and "pose" not in err_enum and "extra_finger" in err_enum
    prompt = (ws.judge_workspace / "judge_prompt.md").read_text("utf8")
    assert all(path in prompt for path in m["required_files"]) and "gesture_mismatch" in prompt
    boards = m["roi_boards"]
    assert len(boards[FACE]) == 18 and len(boards[HAND]) == 32
    assert [t["column"] for t in boards[FACE][:9]] == ["SRC", *m["read_order"]]
    assert [t["region_id"] for t in boards[HAND][::8]] == [
        "p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand",
    ]
    src = boards[FACE][0]
    assert (src["region_id"], src["source_person_id"]) == ("p1:face", "p2")
    assert src["bbox_1000"] == [700, 150, 850, 330] and src["crop_xyxy"][0] > 512
    hand = boards[HAND][0]
    assert hand["column"] == "C01" and ws.candidate_mapping["C01"]["true_index"] == 7
    assert hand["crop_xyxy"][3] >= 164  # wrist y = 0.51 * 320
    assert boards[HAND][7]["crop_sha256"] is None  # no fallback to target box
    for name, cells in boards.items():
        with Image.open(ws.judge_workspace / name) as board:
            assert board.format == "PNG"
            for cell in cells:
                if cell["crop_xyxy"] is None:
                    continue
                image = m["references"]["source"] if cell["column"] == "SRC" else (
                    f"candidates/{cell['column']}/full.png")
                assert cell["image_sha256"] == m["file_sha256"][image]
                with Image.open(ws.judge_workspace / image) as full:
                    crop = full.crop(cell["crop_xyxy"])
                assert sha256_bytes(crop.tobytes()) == cell["crop_sha256"]
                tile = board.crop(cell["tile_xyxy"])
                assert tile.width >= crop.width and tile.height >= crop.height
                assert tile.tobytes() == crop.resize(tile.size, Image.Resampling.NEAREST).tobytes()
    verify_workspace_integrity(ws)
    m["roi_boards"][FACE][0]["crop_xyxy"][0] += 1
    with pytest.raises(ValueError, match="manifest"):
        verify_workspace_integrity(ws)


def test_missing_source_and_interaction_not_invented(tmp_path):
    ws = _workspace(tmp_path, dual=False)
    assert ws.manifest["roi_boards"][FACE][0]["crop_xyxy"] is None
    assert "interaction" not in ws.manifest["ranking_dimensions"]
    assert len(ws.manifest["roi_boards"][HAND]) == 16


def test_face_hand_requires_eight(tmp_path):
    with pytest.raises(ValueError, match="8"):
        _workspace(tmp_path, count=7)


def test_board_coverage_mandatory_and_digest_bound(tmp_path):
    ws = _workspace(tmp_path)
    m = ws.manifest
    def key(manifest):
        return group_cache_key(
            model="model", reasoning_effort="high", cli_version="v", cli_sha256="0" * 64,
            manifest=manifest, policy_version="frozen", schema_sha256=ws.schema_sha256, rubric_sha256=ws.rubric_sha256,
        )
    for name in (FACE, HAND):
        events = _make_cli_events(ws.judge_workspace, m, {}, files_to_read=[p for p in m["required_files"] if p != name])
        with pytest.raises(BackendError, match="missing_required_images"):
            validate_tool_events(events, expected_model="gemini-4-hydrogen-xhigh", expected_effort="xhigh",
                                 workspace_root=ws.judge_workspace, manifest=m, require_all_images=False)
        altered = deepcopy(m)
        altered["file_sha256"][name] = "e" * 64
        assert key(m) != key(altered)
        altered["required_files"][-1] = FACE
        with pytest.raises(ValueError):
            verify_manifest(altered)
    altered = deepcopy(m)
    altered["roi_boards"][FACE][0]["crop_xyxy"][0] += 1
    assert key(m) != key(altered)
    for field, value in (("source_person_id", "p1"), ("region_id", "p2:face"), ("crop_sha256", None)):
        altered = deepcopy(m)
        altered["roi_boards"][FACE][0][field] = value
        with pytest.raises(ValueError, match="manifest"):
            verify_manifest(altered)


def _response(ws):
    data = _make_valid_group_response(ws.manifest, vary_scores=False)
    for candidate in data["candidates"]:
        for row in candidate["regions"]:
            part = row["body_part"]
            if part == "face":
                keys = ("identity", "structure", "detail")
            elif part == "interaction":
                keys = ("contact",)
            else:
                keys = ("topology", "wrist", "shape", "texture")
            row["gesture_mismatch"] = True if part.endswith("_hand") else None
            row["attributes"] = {k: dict(score=3, confidence=0.8, evidence=f"{part} {k} 清晰可辨") for k in keys}
    return data


def _row(data, part):
    return next(r for r in data["candidates"][0]["regions"] if r["body_part"] == part)


def test_attribute_schema_evidence_and_visibility(tmp_path):
    ws = _workspace(tmp_path)
    valid = _response(ws)
    Draft7Validator(ws.schema).validate(valid)
    assert validate_group_response(valid, ws.manifest).valid
    for k, value in [("score", True), ("score", 5), ("evidence", ""), ("confidence", 1.1), ("confidence", False)]:
        reply = deepcopy(valid)
        _row(reply, "face")["attributes"]["identity"][k] = value
        with pytest.raises(ValueError):
            validate_group_response(reply, ws.manifest, require_evidence=False)
    for part, changes in [
        ("interaction", dict(attributes={"contact": None})),
        ("left_hand", dict(attributes={"identity": None})),
        ("right_hand", dict(gesture_mismatch="yes")),
        ("left_hand", dict(error_type="pose", severity="severe")),
        ("face", dict(gesture_mismatch=False)),
        ("face", dict(error_type="extra_finger")),
        ("face", dict(error_type="contact")),
        ("face", dict(error_type="missing_abnormal")),
        ("left_hand", dict(error_type="none", severity="severe", score=1,
                           score_distribution={"0": 0, "1": 100, "2": 0, "3": 0, "4": 0})),
        ("interaction", dict(error_type="missing_abnormal", visibility="missing_abnormal",
                             attributes={"contact": None}, score=0,
                             score_distribution={"0": 100, "1": 0, "2": 0, "3": 0, "4": 0})),
        ("face", dict(evidence=" ")),
    ]:
        reply = deepcopy(valid)
        _row(reply, part).update(changes)
        with pytest.raises(ValueError):
            validate_group_response(reply, ws.manifest, require_evidence=False)
    hidden = _row(valid, "left_hand")
    hidden.update(evaluable=False, visibility="occluded_normal", error_type="normal_occlusion",
                  score=None, score_distribution=None, severity="none", bbox=None, gesture_mismatch=None)
    rank = next(r for r in valid["rankings"] if r["dimension"] == hidden["region_id"])
    rank.update(rank_groups=[ws.manifest["read_order"][1:]], excluded=["C01"])
    with pytest.raises(ValueError):
        validate_group_response(valid, ws.manifest)
    hidden["attributes"] = dict.fromkeys(hidden["attributes"])
    assert validate_group_response(valid, ws.manifest).valid
    # Hand missing_abnormal with error_type='missing_hand' must be accepted as consistent abnormal absence.
    miss_hand = deepcopy(valid)
    mh = _row(miss_hand, "right_hand")
    mh.update(evaluable=True, visibility="missing_abnormal", error_type="missing_hand",
              score=0, score_distribution={"0": 100, "1": 0, "2": 0, "3": 0, "4": 0},
              severity="severe", bbox=None, gesture_mismatch=None,
              attributes=dict.fromkeys(mh["attributes"]))
    assert validate_group_response(miss_hand, ws.manifest).valid


def test_identity_requires_source_crop(tmp_path):
    ws = _workspace(tmp_path, dual=False)
    reply = _response(ws)
    with pytest.raises(ValueError, match="identity"):
        validate_group_response(reply, ws.manifest)
    for candidate in reply["candidates"]:
        next(r for r in candidate["regions"] if r["body_part"] == "face")["attributes"]["identity"] = None
    assert validate_group_response(reply, ws.manifest).valid


def _judge(ws, tmp_path, reply, *, skip=None):
    cfg = JudgeConfigSpec(cache_root=str(tmp_path / "cache"), evaluation_mode="group_workspace", schema_retries=0)
    cfg.group_reward.face_hand = True
    def execute(workspace, prompt, *logs):
        files = [p for p in ws.manifest["required_files"] if p != skip]
        events = _make_cli_events(ws.judge_workspace, ws.manifest, reply, files_to_read=files,
                                  model=cfg.model, effort=cfg.reasoning_effort)
        return events, 0, 0.01, ws.judge_workspace
    return GroupRewardJudge(cfg, custom_executor=execute)


def test_judge_requires_protocol_match_and_audit_on_cache_miss_or_hit(tmp_path):
    ws = _workspace(tmp_path)
    reply = _response(ws)
    partial = _judge(ws, tmp_path, reply, skip=HAND).evaluate_group(ws)
    assert partial.status == "invalid" and "missing_required_images" in partial.error
    judge = _judge(ws, tmp_path, reply)
    assert judge.evaluate_group(ws).status == "ok"
    assert judge.evaluate_group(ws).cache_hit
    for key in ("validate_tool_events", "require_all_images", "face_hand", "require_evidence", "strict_anatomy_gate"):
        setattr(judge.group_cfg, key, False)
        with pytest.raises(ValueError, match="face.hand"):
            judge.evaluate_group(ws)
        setattr(judge.group_cfg, key, True)


def test_local_attributes_and_expectation_survive_adapter_in_true_candidate_order(tmp_path):
    ws = _workspace(tmp_path)
    reply = _response(ws)
    _row(reply, "face")["attributes"]["identity"]["score"] = 2
    _row(reply, "face")["score_distribution"] = {"0": 0, "1": 0, "2": 10, "3": 65, "4": 25}
    _row(reply, "left_hand")["attributes"]["texture"] = None
    result = _judge(ws, tmp_path, reply).evaluate_group(ws)
    assert result.status == "ok", result.error
    assert result.metrics["required_files_read_count"] == 20
    assert result.metrics["protocol_version"] == ws.manifest["protocol_version"]
    critiques, ids = adapt_group_to_critiques(
        result.compiled_scores, result.compiled_rankings, candidate_mapping=ws.candidate_mapping,
        anchors=_dual_anchors(), rubric_sha256=ws.rubric_sha256, cache_key=result.cache_key,
        cache_hit=False, latency_s=result.latency_s, attempts=result.attempts, usage=result.usage,
    )
    assert ids[-1] == "C01"
    data = critiques[-1].data
    validate_critique(core_critique(data), _dual_anchors())
    by_id = {row["region_id"]: row for row in data["regions"]}
    face, hand = by_id["p1:face"], by_id["p1:left_hand"]
    assert face["attributes"] == {"identity": 0.5, "structure": 0.75, "detail": 0.75}
    assert face["attributes_raw"] == _row(reply, "face")["attributes"]
    assert face["score_value"] == pytest.approx(3.15)
    assert hand["gesture_mismatch"] is True and hand["attributes"]["texture"] is None
    for rid in ("scene:background", "p1:body", "p2:body"):
        assert not by_id[rid]["evaluable"] and by_id[rid]["score_value"] is None
