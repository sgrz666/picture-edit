"""Comprehensive offline preflight tests for AC4 (Section 5 Item 1 compliance)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

RUN_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = RUN_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from ac4_common import EXPECTED_STAGE2_100_SHA256, MODEL_ID, sha256_text
from ac4_prompts import build_ac4_prompt
from ac4_runner import is_quota_or_transient_error
from ac4_scoring import compute_two_window_box_coverage, evaluate_ac4_predictions
from ac4_validator import validate_ac4_events


def _valid_mc_json(letter: str = "B") -> str:
    return json.dumps({
        "answer": letter,
        "chosen_reason": "Selected option best matches the visible artifact.",
        "option_analysis": {k: f"Analysis for {k}." for k in "ABCDE"},
    })


def _make_events(
    ws: Path,
    read_plan: list[tuple[str, str]],
    *,
    response: str,
    model: str = MODEL_ID,
    conv_id: str = "conv-ac4-0001",
    extra_tool: str | None = None,
) -> list[dict]:
    events: list[dict] = [
        {"event": "init", "conversation_id": conv_id, "init": {"model": model, "cwd": str(ws), "permission_mode": "request-review", "tools": ["read_file"]}},
        {"event": "step_update", "step_update": {"step_index": 0, "state": "DONE", "step_type": "user_input"}},
    ]
    step_idx = 2
    if extra_tool:
        events.append({"event": "step_update", "step_update": {"step_index": step_idx, "state": "DONE", "step_type": "agent_response"}})
        step_idx += 1
        events.append({"event": "step_update", "step_update": {"step_index": step_idx, "state": "DONE", "step_type": "tool", "tool_name": extra_tool, "tool_info": {"name": extra_tool, "parameters": {"CommandLine": "dir"}}}})
        step_idx += 1

    i = 0
    while i < len(read_plan):
        mode, path_str = read_plan[i]
        events.append({"event": "step_update", "step_update": {"step_index": step_idx, "state": "DONE", "step_type": "agent_response"}})
        step_idx += 1
        batch = [(mode, path_str)]
        j = i + 1
        while j < len(read_plan) and read_plan[j][0] == "par_with_prev":
            batch.append(read_plan[j])
            j += 1
        step_ids = []
        for b_mode, b_path in batch:
            s_i = step_idx
            step_idx += 1
            step_ids.append((s_i, b_mode, b_path))
            events.append({"event": "step_update", "step_update": {"step_index": s_i, "state": "ACTIVE", "step_type": "tool", "tool_name": "read_file", "tool_info": {"name": "read_file", "parameters": {"Path": b_path}}}})
        for s_i, b_mode, b_path in step_ids:
            if b_mode != "incomplete":
                events.append({"event": "step_update", "step_update": {"step_index": s_i, "state": "DONE", "step_type": "tool", "tool_name": "read_file", "duration_seconds": 0.1, "tool_info": {"name": "read_file", "parameters": {"Path": b_path}}}})
        i = j

    events.append({"event": "step_update", "step_update": {"step_index": step_idx, "state": "DONE", "step_type": "agent_response"}})
    events.append({"event": "result", "result": {"conversation_id": conv_id, "status": "SUCCESS", "response": response, "duration_seconds": 15.0, "num_turns": 1, "usage": {"total_tokens": 2000}}})
    return events


def test_prepared_freeze_100_hash_and_preflight_eight_samples() -> None:
    freeze = json.loads((RUN_DIR / "data" / "ac4_dataset_freeze.json").read_text(encoding="utf-8"))
    split = json.loads((RUN_DIR / "data" / "ac4_split_manifest_public.json").read_text(encoding="utf-8"))
    samples = json.loads((RUN_DIR / "report" / "ac4_preflight_samples.json").read_text(encoding="utf-8"))
    priv = json.loads((RUN_DIR / "data" / "private" / "ac4_answer_map.json").read_text(encoding="utf-8"))

    # Exact 100-image SHA256 verification
    assert freeze["split_verification"]["stage2_100_sha256"] == EXPECTED_STAGE2_100_SHA256
    assert sha256_text("\n".join(sorted(split["stage2_100_anon_ids"]))) == EXPECTED_STAGE2_100_SHA256
    assert freeze["null_q1_generated_counterparts"] == 119
    assert freeze["artifacts_with_differing_q234_answers"] == 13
    assert freeze["valid_question_slots_two_arms"] == 7362

    # Verify Q3 uses official overlay image while Q1/Q2/Q4 use unboxed image, across all 8 A/C samples
    assert set(samples["questions"].keys()) == {"q1", "q2", "q3", "q4"}
    q1_sha = samples["questions"]["q1"]["A"]["full_png_sha256"]
    q2_sha = samples["questions"]["q2"]["A"]["full_png_sha256"]
    q3_sha = samples["questions"]["q3"]["A"]["full_png_sha256"]
    q4_sha = samples["questions"]["q4"]["A"]["full_png_sha256"]
    assert q1_sha == q2_sha == q4_sha
    assert q3_sha != q1_sha
    assert samples["questions"]["q3"]["A"]["image_source"] == "q3_overlay_image"
    assert samples["questions"]["q3"]["C"]["image_source"] == "q3_overlay_image"
    assert len(samples["questions"]["q3"]["A"]["workspace_files"]) == 1
    assert len(samples["questions"]["q3"]["C"]["workspace_files"]) == 10

    # Verify cross-question differing answers exist in private map
    diff_rows = [
        v for v in priv["by_anon_id"].values()
        if v["image_role"] == "artifact" and not (v["q2_answer"] == v["q3_answer"] == v["q4_answer"])
    ]
    assert len(diff_rows) == 13


def test_cross_question_leakage_guard() -> None:
    with pytest.raises(RuntimeError, match="Forbidden leakage"):
        build_ac4_prompt(
            arm="A",
            system_prompt="You are answering one closed-set visual question.",
            question_prompt="Previous q1_answer was yes. Now answer Q2.",
            full_image_path="/iso/v_abc_full.png",
        )


def test_validator_session_reuse_parallel_duplicate_invalid_and_security(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    full = (ws / "v_tok_full.png").as_posix()
    wins = {f"v_tok_w{i}.png": i for i in range(1, 10)}

    # 1. Happy path C on Q3
    ev_ok = _make_events(ws, [("seq", full), ("seq", (ws / "v_tok_w3.png").as_posix()), ("seq", (ws / "v_tok_w7.png").as_posix())], response=_valid_mc_json("C"), conv_id="conv-unique-1")
    out_ok = validate_ac4_events(ev_ok, arm="C", question_id="q3", expected_model=MODEL_ID, workspace_root=ws, full_filename="v_tok_full.png", allowed_window_files=wins, prior_session_sha256s=set())
    assert out_ok.is_valid and out_ok.final_answer == "C" and out_ok.observed_windows == [3, 7]

    # 2. Session reuse detected -> security violation!
    prior = {out_ok.conversation_id_sha256}
    out_reuse = validate_ac4_events(ev_ok, arm="C", question_id="q4", expected_model=MODEL_ID, workspace_root=ws, full_filename="v_tok_full.png", allowed_window_files=wins, prior_session_sha256s=prior)
    assert not out_reuse.is_valid and out_reuse.security_violation and "cli_session_reuse_detected" in (out_reuse.failure_reason or "")

    # 3. Parallel two-window read by C -> pause_batch + invalid!
    ev_par = _make_events(ws, [("seq", full), ("seq", (ws / "v_tok_w1.png").as_posix()), ("par_with_prev", (ws / "v_tok_w2.png").as_posix())], response=_valid_mc_json("A"), conv_id="conv-par")
    out_par = validate_ac4_events(ev_par, arm="C", question_id="q2", expected_model=MODEL_ID, workspace_root=ws, full_filename="v_tok_full.png", allowed_window_files=wins)
    assert not out_par.is_valid and not out_par.sequential_verified and out_par.pause_batch

    # 4. Duplicate window read by C -> invalid
    ev_dup = _make_events(ws, [("seq", full), ("seq", (ws / "v_tok_w5.png").as_posix()), ("seq", (ws / "v_tok_w5.png").as_posix())], response=_valid_mc_json("A"), conv_id="conv-dup")
    out_dup = validate_ac4_events(ev_dup, arm="C", question_id="q2", expected_model=MODEL_ID, workspace_root=ws, full_filename="v_tok_full.png", allowed_window_files=wins)
    assert not out_dup.is_valid and "c_duplicate_window_read" in (out_dup.failure_reason or "")

    # 5. Invalid JSON response on Q4 -> invalid and final_answer=None
    ev_bad = _make_events(ws, [("seq", full)], response="Option B looks right", conv_id="conv-bad")
    out_bad = validate_ac4_events(ev_bad, arm="A", question_id="q4", expected_model=MODEL_ID, workspace_root=ws, full_filename="v_tok_full.png", allowed_window_files={})
    assert not out_bad.is_valid and out_bad.final_answer is None and "parse_error" in (out_bad.failure_reason or "")

    # 6. Quota interruption detection (for safe resume without saving pending task as answered)
    assert is_quota_or_transient_error(1, "Error: HTTP 429 RESOURCE_EXHAUSTED quota exceeded", []) == "quota_exhausted"


def test_scoring_null_q1_differing_q234_all4_all3_q4pair_and_box_coverage() -> None:
    """Verify exact denominators, null-Q1 skipping, differing Q2-Q4 letters, All Q1-4, All Q2-4, Q4 pairs, and Q1 GT-box coverage."""
    labels = {
        # Paired artifact with DIFFERING Q2/Q3/Q4 answers (A, B, C)
        "S1": {
            "image_role": "artifact", "has_pair": True, "pair_id": "p1", "artifact_type": "count_anomaly",
            "image_sha256": "sha_1", "image_width": 1000, "image_height": 1000,
            "q1_answer": "yes", "q2_answer": "A", "q3_answer": "B", "q4_answer": "C",
            "q2_options": {"A": "hand", "E": "none"}, "q4_options": {"C": "extra finger", "E": "none"},
            "q3_boxes": {"B": {"x1": 100, "y1": 100, "x2": 300, "y2": 300}},
        },
        # Paired generated counterpart: Q1 is NULL! Must NOT be fabricated as 'no' or counted as error!
        "S2": {
            "image_role": "paired_generated_counterpart", "has_pair": True, "pair_id": "p1", "artifact_type": "NA",
            "image_sha256": "sha_2", "image_width": 1000, "image_height": 1000,
            "q1_answer": None, "q2_answer": "E", "q3_answer": "E", "q4_answer": "E",
            "q2_options": {"E": "none"}, "q4_options": {"E": "none"}, "q3_boxes": {},
        },
        # Unpaired artifact
        "S3": {
            "image_role": "artifact", "has_pair": False, "pair_id": None, "artifact_type": "anatomy_anomaly",
            "image_sha256": "sha_3", "image_width": 1000, "image_height": 1000,
            "q1_answer": "yes", "q2_answer": "D", "q3_answer": "D", "q4_answer": "D",
            "q2_options": {"D": "arm", "E": "none"}, "q4_options": {"D": "twisted arm", "E": "none"},
            "q3_boxes": {"D": {"x1": 600, "y1": 600, "x2": 900, "y2": 900}},
        },
        # Clean real reference
        "S4": {
            "image_role": "clean_reference", "has_pair": False, "pair_id": None, "artifact_type": "NA",
            "image_sha256": "sha_4", "image_width": 1000, "image_height": 1000,
            "q1_answer": "no", "q2_answer": "E", "q3_answer": "E", "q4_answer": "E",
            "q2_options": {"E": "none"}, "q4_options": {"E": "none"}, "q3_boxes": {},
        },
    }
    anon_ids = ["S1", "S2", "S3", "S4"]
    seq = 0

    def rec(aid: str, q: str, arm: str, ans: str | None, valid: bool = True, wins: list[int] | None = None) -> dict:
        nonlocal seq
        seq += 1
        return {
            "anon_id": aid, "question_id": q, "arm": arm,
            "session_sha256": f"sess_{seq}",
            "final_answer": ans, "is_valid": valid,
            "observed_windows": wins or [], "wall_seconds": 10.0, "duration_seconds": 9.0,
            "usage": {"total_tokens": 1000}, "chosen_reason": "reason",
        }

    records = [
        # S1: A gets Q1/Q2/Q3 right, Q4 wrong (answers A instead of C -> fails all3 & all4); C gets ALL 4 right! Window 1 covers [0..500,0..500] -> 100% of GT box [100..300]!
        rec("S1", "q1", "A", "yes"), rec("S1", "q2", "A", "A"), rec("S1", "q3", "A", "B"), rec("S1", "q4", "A", "A"),
        rec("S1", "q1", "C", "yes", wins=[1, 5]), rec("S1", "q2", "C", "A", wins=[1, 2]), rec("S1", "q3", "C", "B", wins=[1, 4]), rec("S1", "q4", "C", "C", wins=[1, 5]),
        # S2 (generated counterpart, NO Q1!): A gets Q2/Q3/Q4=E; C gets Q2/Q3/Q4=E
        rec("S2", "q2", "A", "E"), rec("S2", "q3", "A", "E"), rec("S2", "q4", "A", "E"),
        rec("S2", "q2", "C", "E", wins=[2, 5]), rec("S2", "q3", "C", "E", wins=[2, 5]), rec("S2", "q4", "C", "E", wins=[2, 5]),
        # S3: A gets all 4 wrong; C gets Q1 wrong DESPITE window 9 fully covering [600..900] (tests full_coverage_yet_q1_wrong!), gets Q2/Q3/Q4 right
        rec("S3", "q1", "A", "no"), rec("S3", "q2", "A", "E"), rec("S3", "q3", "A", "E"), rec("S3", "q4", "A", "E"),
        rec("S3", "q1", "C", "no", wins=[9, 5]), rec("S3", "q2", "C", "D", wins=[9, 8]), rec("S3", "q3", "C", "D", wins=[9, 6]), rec("S3", "q4", "C", "D", wins=[9, 8]),
        # S4 (real): A gets Q1 INVALID (must count as wrong for Specificity/Accuracy, NOT explicit FP!), Q2-Q4=E; C gets all 4 right
        rec("S4", "q1", "A", None, valid=False), rec("S4", "q2", "A", "E"), rec("S4", "q3", "A", "E"), rec("S4", "q4", "A", "E"),
        rec("S4", "q1", "C", "no", wins=[4, 6]), rec("S4", "q2", "C", "E", wins=[4, 6]), rec("S4", "q3", "C", "E", wins=[4, 6]), rec("S4", "q4", "C", "E", wins=[4, 6]),
    ]

    rep = evaluate_ac4_predictions(records, labels, anon_ids, n_resamples=1000, seed=20261226)
    assert rep["scope"]["missing_slots_count"] == 0
    assert rep["scope"]["q1_eligible_images"] == 3  # S2 skipped cleanly!
    assert rep["metrics_table"]["overall_all4"]["total"] == 3
    assert rep["metrics_table"]["overall_all3"]["total"] == 4
    assert rep["metrics_table"]["generated_all3"]["total"] == 1

    # Artifact All Q1-4: A=0/2, C=1/2 (S1 ok, S3 failed Q1)
    assert rep["primary_metric_artifact_all4"]["A_correct"] == 0
    assert rep["primary_metric_artifact_all4"]["C_correct"] == 1
    assert rep["primary_metric_artifact_all4"]["diff_C_minus_A"] == pytest.approx(0.5)

    # S4 invalid Q1 on A: Specificity=0/1, Real FPR (explicit yes)=0/1!
    assert rep["q1_detection"]["per_arm"]["A"]["specificity"] == pytest.approx(0.0)
    assert rep["q1_detection"]["per_arm"]["A"]["real_false_positive_rate"] == pytest.approx(0.0)
    assert rep["q1_detection"]["per_arm"]["A"]["invalid_count"] == 1

    # Q4 paired both-sides: p1 (S1+S2) -> A failed S1 Q4 so 0/1; C passed both so 1/1!
    assert rep["q4_paired_both_sides"]["pairs_total"] == 1
    assert rep["q4_paired_both_sides"]["A_both_correct"] == 0
    assert rep["q4_paired_both_sides"]["C_both_correct"] == 1

    # Q1 GT-box coverage: both S1 (win 1) & S3 (win 9) have 100% coverage, and S3 is flagged in full_coverage_yet_q1_wrong!
    assert rep["q1_gt_box_coverage"]["full_coverage_count"] == 2
    assert rep["q1_gt_box_coverage"]["full_coverage_yet_q1_wrong_count"] == 1
    assert rep["q1_gt_box_coverage"]["full_coverage_yet_q1_wrong"][0]["anon_id"] == "S3"


def test_no_delete_or_move_calls_in_ac4_scripts() -> None:
    """Static safety check: AC4 runner/prepare scripts must never call rmtree/unlink/remove/move."""
    forbidden_ops = ("rmtree(", ".unlink(", "os.remove(", "shutil.move(")
    for py in sorted((RUN_DIR / "scripts").glob("*.py")):
        src = py.read_text(encoding="utf-8")
        for op in forbidden_ops:
            assert op not in src, f"Forbidden destructive op {op} found in {py.name}"
