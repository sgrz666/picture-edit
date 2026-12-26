"""Offline protocol, event-auditing, cropping, prompt-parity, and scoring tests for SalArt-VQA Pilot."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

EXP_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = EXP_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common import MODEL_ID, parse_official_response
from crops import (
    compute_nine_window_boxes,
    export_full_and_nine_crops,
    select_arm_b_windows,
    select_arm_execution_order,
)
from prompts import WINDOW_LAYOUT_SPEC, build_prompt
from scoring import compute_q4_paired_metrics, evaluate_q1_predictions
from validator import validate_session_events


def _valid_q1_json(answer: str = "yes") -> str:
    return (
        f'{{"answer": "{answer}", '
        f'"chosen_reason": "Clear structural defect visible in local view.", '
        f'"option_analysis": {{"yes": "Dominant defect present.", "no": "Defect is too salient to ignore."}}}}'
    )


def _make_events(
    ws: Path,
    read_plan: list[tuple[str, str]],  # list of (mode, path_str): mode in ('seq', 'par_with_prev', 'incomplete')
    *,
    model: str = MODEL_ID,
    response: str | None = None,
    extra_tool: str | None = None,
    denied_actions: list[str] | None = None,
    conv_id: str = "conv-1234-test",
) -> list[dict]:
    events: list[dict] = [
        {
            "event": "init",
            "conversation_id": conv_id,
            "init": {
                "model": model,
                "cwd": str(ws),
                "permission_mode": "request-review",
                "tools": ["read_file", "view_file"],
            },
        },
        {"event": "step_update", "step_update": {"step_index": 0, "state": "DONE", "step_type": "user_input"}},
    ]
    step_idx = 2
    if extra_tool is not None:
        events.append({"event": "step_update", "step_update": {"step_index": step_idx, "state": "DONE", "step_type": "agent_response"}})
        step_idx += 1
        events.append({
            "event": "step_update",
            "step_update": {
                "step_index": step_idx,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": extra_tool,
                "tool_info": {"name": extra_tool, "parameters": {"CommandLine": "ls"}},
            },
        })
        step_idx += 1

    i = 0
    while i < len(read_plan):
        mode, path_str = read_plan[i]
        # Start an agent turn before each sequential read.
        events.append({"event": "step_update", "step_update": {"step_index": step_idx, "state": "DONE", "step_type": "agent_response"}})
        step_idx += 1

        # Group any immediately following 'par_with_prev' calls in the same turn (no intervening agent_response).
        batch = [(mode, path_str)]
        j = i + 1
        while j < len(read_plan) and read_plan[j][0] == "par_with_prev":
            batch.append(read_plan[j])
            j += 1

        batch_steps = []
        for b_mode, b_path in batch:
            s_i = step_idx
            step_idx += 1
            batch_steps.append((s_i, b_mode, b_path))
            events.append({
                "event": "step_update",
                "step_update": {
                    "step_index": s_i,
                    "state": "ACTIVE",
                    "step_type": "tool",
                    "tool_name": "read_file",
                    "tool_info": {"name": "read_file", "parameters": {"Path": b_path}},
                },
            })
        for s_i, b_mode, b_path in batch_steps:
            if b_mode == "incomplete":
                continue
            events.append({
                "event": "step_update",
                "step_update": {
                    "step_index": s_i,
                    "state": "DONE",
                    "step_type": "tool",
                    "tool_name": "read_file",
                    "duration_seconds": 0.1,
                    "tool_info": {"name": "read_file", "parameters": {"Path": b_path}},
                },
            })
        i = j

    events.append({"event": "step_update", "step_update": {"step_index": step_idx, "state": "DONE", "step_type": "agent_response"}})
    res_obj: dict = {
        "conversation_id": conv_id,
        "status": "SUCCESS",
        "response": _valid_q1_json("yes") if response is None else response,
        "duration_seconds": 12.34,
        "num_turns": 1,
        "usage": {"input_tokens": 1000, "output_tokens": 100, "thinking_tokens": 50, "cache_read_tokens": 500, "total_tokens": 1100},
    }
    if denied_actions is not None:
        res_obj["denied_actions"] = denied_actions
    events.append({"event": "result", "result": res_obj})
    return events


def test_nine_window_crops_exact_pixels_even_and_odd(tmp_path: Path) -> None:
    for w, h in ((1024, 768), (1001, 777), (513, 515)):
        arr = np.random.default_rng(42).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        buf = BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        meta = export_full_and_nine_crops(buf.getvalue(), tmp_path / f"case_{w}_{h}", prefix="S0001")
        boxes = compute_nine_window_boxes(w, h)
        assert len(boxes) == 9
        assert all(b.width == w // 2 and b.height == h // 2 for b in boxes)
        assert meta["crop_width"] == w // 2 and meta["crop_height"] == h // 2
        assert len(meta["windows"]) == 9
        # Verify row-major top-left positions: 1=(0,0), 5=(w//4, h//4), 9=(w//2, h//2)
        assert boxes[0].x0 == 0 and boxes[0].y0 == 0
        assert boxes[4].x0 == w // 4 and boxes[4].y0 == h // 4
        assert boxes[8].x0 == w // 2 and boxes[8].y0 == h // 2


def test_deterministic_arm_b_and_order() -> None:
    w_a = select_arm_b_windows("S0001")
    w_b = select_arm_b_windows("S0001")
    assert w_a == w_b and len(w_a) == 2 and w_a[0] != w_a[1]
    assert all(1 <= x <= 9 for x in w_a)
    ord1 = select_arm_execution_order("S0001")
    assert sorted(ord1) == ["A", "B", "C"]
    assert ord1 == select_arm_execution_order("S0001")


def test_prompt_parity_and_no_leakage() -> None:
    sys_p = "OFFICIAL_SYSTEM_PROMPT_EXACT"
    q1_p = "OFFICIAL_Q1_PROMPT_EXACT"
    w_paths = {i: f"/iso/img_abc_w{i}.png" for i in range(1, 10)}
    p_a = build_prompt(arm="A", system_prompt=sys_p, question_prompt=q1_p, full_image_path="/iso/img_abc_full.png")
    p_b = build_prompt(arm="B", system_prompt=sys_p, question_prompt=q1_p, full_image_path="/iso/img_abc_full.png", window_paths={2: w_paths[2], 7: w_paths[7]}, fixed_windows=[2, 7])
    p_c = build_prompt(arm="C", system_prompt=sys_p, question_prompt=q1_p, full_image_path="/iso/img_abc_full.png", window_paths=w_paths)

    for p in (p_a, p_b, p_c):
        assert f"[System Instruction]\n{sys_p}\n" in p
        assert f"[Question]\n{q1_p}" in p
        for leak in ("SalArt", "clean_reference", "Arm A", "Arm B", "Arm C", "只看整图", "固定选区", "自主选区"):
            assert leak.lower() not in p.lower()
    # B and C share identical 9-window coordinate specification.
    assert WINDOW_LAYOUT_SPEC in p_b
    assert WINDOW_LAYOUT_SPEC in p_c


def test_validator_happy_paths_and_desensitization(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    full = (ws / "img_tok_full.png").as_posix()
    wins = {f"img_tok_w{i}.png": i for i in range(1, 10)}

    # Arm A valid
    ev_a = _make_events(ws, [("seq", full)])
    out_a = validate_session_events(ev_a, arm="A", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files={})
    assert out_a.is_valid and out_a.final_answer == "yes" and out_a.observed_windows == [] and out_a.sequential_verified
    # Verify desensitization removed raw workspace path & raw conv_id
    dumped = str(out_a.desensitized_events)
    assert "conv-1234-test" not in dumped
    assert str(ws) not in dumped
    assert "<WORKSPACE>/img_tok_full.png" in dumped

    # Arm B valid (exact order [3, 8])
    ev_b = _make_events(ws, [("seq", full), ("seq", (ws / "img_tok_w3.png").as_posix()), ("seq", (ws / "img_tok_w8.png").as_posix())])
    out_b = validate_session_events(ev_b, arm="B", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files={"img_tok_w3.png": 3, "img_tok_w8.png": 8}, expected_fixed_windows=[3, 8])
    assert out_b.is_valid and out_b.observed_windows == [3, 8] and out_b.sequential_verified

    # Arm C valid (2 distinct windows read sequentially)
    ev_c = _make_events(ws, [("seq", full), ("seq", (ws / "img_tok_w5.png").as_posix()), ("seq", (ws / "img_tok_w1.png").as_posix())])
    out_c = validate_session_events(ev_c, arm="C", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files=wins)
    assert out_c.is_valid and out_c.observed_windows == [5, 1] and out_c.sequential_verified and not out_c.pause_batch


def test_validator_catches_under_over_duplicate_parallel_and_security(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    full = (ws / "img_tok_full.png").as_posix()
    wins = {f"img_tok_w{i}.png": i for i in range(1, 10)}

    # 1. Under-read (A reads 0 files)
    out = validate_session_events(_make_events(ws, []), arm="A", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files={})
    assert not out.is_valid and "a_under_read_zero" in (out.failure_reason or "") and out.final_answer is None

    # 2. Over-read (A reads full twice)
    out = validate_session_events(_make_events(ws, [("seq", full), ("seq", full)]), arm="A", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files={})
    assert not out.is_valid and "a_over_read" in (out.failure_reason or "")

    # 3. C requests two windows in parallel without waiting for first to return -> MUST fail AND pause_batch!
    ev_par = _make_events(ws, [("seq", full), ("seq", (ws / "img_tok_w2.png").as_posix()), ("par_with_prev", (ws / "img_tok_w6.png").as_posix())])
    out = validate_session_events(ev_par, arm="C", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files=wins)
    assert not out.is_valid and not out.sequential_verified and out.pause_batch and "c_non_sequential_read" in (out.failure_reason or "")

    # 4. C duplicate window read (w4 twice)
    ev_dup = _make_events(ws, [("seq", full), ("seq", (ws / "img_tok_w4.png").as_posix()), ("seq", (ws / "img_tok_w4.png").as_posix())])
    out = validate_session_events(ev_dup, arm="C", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files=wins)
    assert not out.is_valid and "c_duplicate_window_read" in (out.failure_reason or "")

    # 5. C under-read (only 1 window) -> invalid + pause
    ev_u = _make_events(ws, [("seq", full), ("seq", (ws / "img_tok_w4.png").as_posix())])
    out = validate_session_events(ev_u, arm="C", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files=wins)
    assert not out.is_valid and out.pause_batch and "c_under_read" in (out.failure_reason or "")

    # 6. C over-read (3 windows)
    ev_o = _make_events(ws, [("seq", full), ("seq", (ws / "img_tok_w1.png").as_posix()), ("seq", (ws / "img_tok_w2.png").as_posix()), ("seq", (ws / "img_tok_w3.png").as_posix())])
    out = validate_session_events(ev_o, arm="C", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files=wins)
    assert not out.is_valid and "c_over_read" in (out.failure_reason or "")

    # 7. Outside workspace read -> security violation
    ev_out = _make_events(ws, [("seq", (tmp_path / "secret.txt").as_posix())])
    out = validate_session_events(ev_out, arm="A", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files={})
    assert not out.is_valid and out.security_violation and "cli_outside_workspace_access" in (out.failure_reason or "")

    # 8. Disallowed tool (run_command) -> security violation
    ev_tool = _make_events(ws, [("seq", full)], extra_tool="run_command")
    out = validate_session_events(ev_tool, arm="A", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files={})
    assert not out.is_valid and out.security_violation and "cli_unexpected_tool" in (out.failure_reason or "")

    # 9. Malformed answer JSON -> invalid & scored as None
    ev_bad = _make_events(ws, [("seq", full)], response="I think yes, definitely an artifact!")
    out = validate_session_events(ev_bad, arm="A", question_id="q1", expected_model=MODEL_ID, workspace_root=ws, full_filename="img_tok_full.png", allowed_window_files={})
    assert not out.is_valid and out.final_answer is None and "parse_error" in (out.failure_reason or "")


def test_scoring_invalid_as_error_fpr_definition_and_alignment() -> None:
    # 4 images: 2 positive (P1, P2), 2 negative (N1, N2)
    labels = {
        "P1": {"image_role": "artifact", "artifact_type": "anatomy_anomaly", "q1_answer": "yes", "pair_id": None, "q4_answer": "A"},
        "P2": {"image_role": "artifact", "artifact_type": "count_anomaly", "q1_answer": "yes", "pair_id": None, "q4_answer": "B"},
        "N1": {"image_role": "clean_reference", "artifact_type": "NA", "q1_answer": "no", "pair_id": None, "q4_answer": "E"},
        "N2": {"image_role": "clean_reference", "artifact_type": "NA", "q1_answer": "no", "pair_id": None, "q4_answer": "E"},
    }
    anon_ids = ["P1", "P2", "N1", "N2"]

    def rec(aid: str, arm: str, ans: str | None, valid: bool = True, wins: list[int] | None = None) -> dict:
        return {
            "anon_id": aid,
            "arm": arm,
            "session_sha256": f"sha_{aid}_{arm}",
            "final_answer": ans,
            "is_valid": valid,
            "failure_reason": None if valid else "parse_error",
            "observed_windows": wins or [],
            "sequential_verified": True,
            "duration_seconds": 10.0,
            "usage": {"total_tokens": 1000},
        }

    # Arm A: P1=yes(ok), P2=no(wrong), N1=yes(FP), N2=invalid(counts as wrong for real_acc, NOT as explicit FP!)
    # Arm B: P1=yes, P2=yes, N1=no, N2=yes (FP)
    # Arm C: all 4 correct (flips P2, N1, N2 from A!)
    records = [
        rec("P1", "A", "yes", True),
        rec("P2", "A", "no", True),
        rec("N1", "A", "yes", True),
        rec("N2", "A", None, False),
        rec("P1", "B", "yes", True, [1, 2]),
        rec("P2", "B", "yes", True, [3, 4]),
        rec("N1", "B", "no", True, [5, 6]),
        rec("N2", "B", "yes", True, [7, 8]),
        rec("P1", "C", "yes", True, [5, 1]),
        rec("P2", "C", "yes", True, [2, 9]),
        rec("N1", "C", "no", True, [4, 6]),
        rec("N2", "C", "no", True, [5, 8]),
    ]

    report = evaluate_q1_predictions(records, labels, anon_ids, n_resamples=1000, seed=20261226)
    assert report["session_independence"]["all_unique"] is True

    m_a = report["arm_metrics"]["A"]
    assert m_a["artifact_recall"] == pytest.approx(0.5)
    assert m_a["real_correct_rate"] == pytest.approx(0.0)  # N1=FP, N2=invalid -> 0/2
    assert m_a["real_false_positive_rate"] == pytest.approx(0.5)  # ONLY N1 explicitly answered yes -> 1/2!
    assert m_a["balanced_accuracy"] == pytest.approx(0.25)
    assert m_a["invalid_count"] == 1

    m_c = report["arm_metrics"]["C"]
    assert m_c["balanced_accuracy"] == pytest.approx(1.0)
    assert m_c["real_false_positive_rate"] == pytest.approx(0.0)
    assert report["flips"]["A_wrong_C_right_count"] == 3
    assert report["flips"]["A_right_C_wrong_count"] == 0
    assert report["bootstrap"]["contrasts"]["C_minus_A"]["balanced_accuracy"]["point_diff"] == pytest.approx(0.75)


def test_q4_paired_both_sides_metric() -> None:
    labels = {
        "S1": {"image_role": "artifact", "pair_id": "pair_01", "q4_answer": "B"},
        "S2": {"image_role": "paired_generated_counterpart", "pair_id": "pair_01", "q4_answer": "E"},
        "S3": {"image_role": "artifact", "pair_id": "pair_02", "q4_answer": "C"},
        "S4": {"image_role": "paired_generated_counterpart", "pair_id": "pair_02", "q4_answer": "E"},
    }
    by_arm = {
        "A": {
            "S1": {"is_valid": True, "final_answer": "B"},
            "S2": {"is_valid": True, "final_answer": "E"},  # pair_01 both ok
            "S3": {"is_valid": True, "final_answer": "C"},
            "S4": {"is_valid": True, "final_answer": "A"},  # pair_02 ref side wrong -> pair fails
        },
        "B": {
            "S1": {"is_valid": True, "final_answer": "B"},
            "S2": {"is_valid": True, "final_answer": "E"},
            "S3": {"is_valid": True, "final_answer": "C"},
            "S4": {"is_valid": True, "final_answer": "E"},
        },
        "C": {
            "S1": {"is_valid": True, "final_answer": "B"},
            "S2": {"is_valid": True, "final_answer": "E"},
            "S3": {"is_valid": True, "final_answer": "C"},
            "S4": {"is_valid": True, "final_answer": "E"},
        },
    }
    q4 = compute_q4_paired_metrics(by_arm, labels, n_resamples=500, seed=20261226)
    assert q4["pairs_total"] == 2
    assert q4["per_arm"]["A"]["both_sides_correct"] == 1
    assert q4["per_arm"]["C"]["both_sides_correct"] == 2
    assert q4["contrasts"]["C_minus_A"]["point_diff"] == pytest.approx(0.5)
