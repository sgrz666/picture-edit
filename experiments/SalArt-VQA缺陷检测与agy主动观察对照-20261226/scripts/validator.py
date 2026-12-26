"""Strict stream-json event validator, sequential-read auditor, and desensitizer."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from common import (
    ALLOWED_READ_TOOLS,
    parse_official_response,
    sanitize_object,
    sha256_text,
)

SECURITY_VIOLATION_CODES = frozenset((
    "cli_outside_workspace_access",
    "cli_disallowed_file_read",
    "cli_unexpected_tool",
    "cli_denied_actions",
    "cli_model_mismatch",
    "cli_multiple_sessions",
    "cli_multiple_results",
))

PAUSE_BATCH_CODES = frozenset((
    "c_non_sequential_read",
    "cli_incomplete_read_events",
))


@dataclass
class ValidationOutcome:
    is_valid: bool
    failure_reason: str | None
    security_violation: bool
    pause_batch: bool
    conversation_id_sha256: str | None
    model: str | None
    permission_mode: str | None
    status: str | None
    num_turns: int | None
    duration_seconds: float | None
    usage: dict[str, Any]
    read_events: list[dict[str, Any]]
    observed_windows: list[int]
    sequential_verified: bool
    final_answer: str | None
    chosen_reason: str | None
    option_analysis: dict[str, str] | None
    raw_response_text: str | None
    parse_error: str | None
    desensitized_events: list[dict[str, Any]] = field(default_factory=list)


def _extract_path_candidates(parameters: Any) -> list[str]:
    if not isinstance(parameters, Mapping):
        return []
    found: list[str] = []
    for key in ("Path", "path", "AbsolutePath", "file_path", "filepath", "file"):
        val = parameters.get(key)
        if isinstance(val, str) and val.strip():
            found.append(val.strip())
    for key in ("Paths", "paths", "files"):
        vals = parameters.get(key)
        if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
            for item in vals:
                if isinstance(item, str) and item.strip():
                    found.append(item.strip())
    return found


def _resolve_in_workspace(raw_path: str, workspace_root: Path) -> tuple[str | None, str | None]:
    """Resolve raw_path strictly inside workspace_root. Returns (rel_posix, error_code)."""
    cleaned = raw_path.replace("\\", "/")
    if cleaned.startswith("~") or ".." in Path(cleaned).parts:
        return None, "cli_outside_workspace_access"
    ws_resolved = workspace_root.resolve()
    candidate = Path(cleaned)
    try:
        resolved = candidate.resolve() if candidate.is_absolute() else (ws_resolved / candidate).resolve()
        rel = resolved.relative_to(ws_resolved).as_posix()
        return rel, None
    except ValueError:
        return None, "cli_outside_workspace_access"


def desensitize_events(
    events: Sequence[Mapping[str, Any]],
    *,
    workspace_root: Path,
    session_sha256: str | None,
) -> list[dict[str, Any]]:
    """Produce a clean, secret-free, path-sanitized event trace for auditing and archiving."""
    out: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        kind = ev.get("event")
        rec: dict[str, Any] = {"event_index": idx, "event": kind}
        if session_sha256:
            rec["session_sha256"] = session_sha256
        if kind == "init":
            init = ev.get("init") or {}
            rec["init"] = {
                "model": init.get("model"),
                "cwd": "<ISOLATED_WORKSPACE>",
                "permission_mode": init.get("permission_mode"),
                "tools_count": len(init.get("tools") or []),
            }
        elif kind == "step_update":
            st = ev.get("step_update") or {}
            step_type = st.get("step_type")
            rec["step_index"] = st.get("step_index")
            rec["step_type"] = step_type
            rec["state"] = st.get("state")
            if st.get("duration_seconds") is not None:
                rec["duration_seconds"] = st.get("duration_seconds")
            if st.get("usage") is not None:
                rec["usage"] = dict(st.get("usage"))
            if step_type == "tool":
                ti = st.get("tool_info") or {}
                rec["tool_name"] = st.get("tool_name")
                rec["parameters"] = sanitize_object(ti.get("parameters"), workspace_root)
                rec["error"] = bool(ti.get("error"))
            elif step_type == "agent_response" and st.get("text_delta") is not None:
                rec["text_delta_len"] = len(str(st.get("text_delta")))
        elif kind == "result":
            res = ev.get("result") or {}
            rec["result"] = {
                "status": res.get("status"),
                "duration_seconds": res.get("duration_seconds"),
                "num_turns": res.get("num_turns"),
                "denied_actions": sanitize_object(res.get("denied_actions"), workspace_root),
                "usage": dict(res.get("usage") or {}),
                "response_len": len(str(res.get("response") or "")),
            }
        out.append(rec)
    return out


def validate_session_events(
    events: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    question_id: str,
    expected_model: str,
    workspace_root: Path,
    full_filename: str,
    allowed_window_files: Mapping[str, int],  # rel_filename -> window_id (1..9)
    expected_fixed_windows: Sequence[int] | None = None,
) -> ValidationOutcome:
    """Audit all CLI stream-json events, tool read order/sequentiality, and parse the final answer."""
    if arm not in ("A", "B", "C"):
        raise ValueError(f"Unsupported arm: {arm!r}")

    allowed_files = {full_filename} | set(allowed_window_files.keys())

    init_payload: dict[str, Any] | None = None
    result_payload: dict[str, Any] | None = None
    conv_id: str | None = None
    security_errors: list[str] = []
    other_errors: list[str] = []

    # Track tool calls by step_index preserving exact event order.
    tool_calls: dict[int, dict[str, Any]] = {}
    tool_order: list[int] = []
    agent_done_steps: list[tuple[int, int]] = []  # (event_idx, step_index)

    for ev_idx, ev in enumerate(events):
        if not isinstance(ev, Mapping):
            other_errors.append("cli_malformed_event")
            continue
        kind = ev.get("event")
        if kind == "init":
            if init_payload is not None:
                security_errors.append("cli_multiple_sessions")
            init_payload = dict(ev.get("init") or {})
            if isinstance(ev.get("conversation_id"), str) and ev["conversation_id"].strip():
                conv_id = ev["conversation_id"].strip()
        elif kind == "result":
            if result_payload is not None:
                security_errors.append("cli_multiple_results")
            result_payload = dict(ev.get("result") or {})
            if isinstance(result_payload.get("conversation_id"), str) and result_payload["conversation_id"].strip():
                conv_id = result_payload["conversation_id"].strip()
        elif kind == "step_update":
            st = ev.get("step_update")
            if not isinstance(st, Mapping):
                continue
            step_type = st.get("step_type")
            step_index = st.get("step_index")
            state = st.get("state")

            if step_type == "agent_response" and state == "DONE" and isinstance(step_index, int):
                agent_done_steps.append((ev_idx, step_index))
                continue

            if step_type != "tool":
                continue

            if not isinstance(step_index, int):
                other_errors.append("cli_invalid_tool_step")
                continue

            if step_index not in tool_calls:
                tool_order.append(step_index)
                tool_calls[step_index] = {
                    "step_index": step_index,
                    "tool_name": None,
                    "request_event_index": ev_idx,
                    "done_event_index": None,
                    "state": None,
                    "duration_seconds": None,
                    "files": [],
                    "error": False,
                    "error_detail": None,
                    "parameters": None,
                }
            entry = tool_calls[step_index]
            tname = st.get("tool_name") or entry["tool_name"]
            entry["tool_name"] = tname
            entry["state"] = state
            if st.get("duration_seconds") is not None:
                entry["duration_seconds"] = st.get("duration_seconds")
            if state == "DONE" and entry["done_event_index"] is None:
                entry["done_event_index"] = ev_idx

            if tname not in ALLOWED_READ_TOOLS:
                security_errors.append(f"cli_unexpected_tool:{tname}")

            ti = st.get("tool_info") or {}
            if ti.get("error"):
                entry["error"] = True
                entry["error_detail"] = str(ti.get("error"))[:200]
            params = ti.get("parameters")
            if params is not None:
                entry["parameters"] = sanitize_object(params, workspace_root)
                paths = _extract_path_candidates(params)
                if len(paths) != 1:
                    other_errors.append("cli_unverifiable_tool_parameters")
                else:
                    rel, err = _resolve_in_workspace(paths[0], workspace_root)
                    if err is not None:
                        security_errors.append(err)
                    elif rel not in allowed_files:
                        security_errors.append(f"cli_disallowed_file_read:{rel}")
                    else:
                        if rel not in entry["files"]:
                            entry["files"].append(rel)

    session_sha = sha256_text(conv_id) if conv_id else None
    desensitized = desensitize_events(events, workspace_root=workspace_root, session_sha256=session_sha)

    actual_model = (init_payload or {}).get("model")
    perm_mode = (init_payload or {}).get("permission_mode")
    if init_payload is None:
        other_errors.append("cli_missing_init")
    elif actual_model != expected_model:
        security_errors.append(f"cli_model_mismatch:{actual_model}")

    status = (result_payload or {}).get("status")
    num_turns = (result_payload or {}).get("num_turns")
    duration_seconds = (result_payload or {}).get("duration_seconds")
    usage = dict((result_payload or {}).get("usage") or {})
    raw_response_text: str | None = None

    if result_payload is None:
        other_errors.append("cli_missing_result")
    else:
        if result_payload.get("denied_actions"):
            security_errors.append("cli_denied_actions")
        if status != "SUCCESS":
            other_errors.append(f"cli_non_success_status:{status}")
        if not conv_id:
            other_errors.append("cli_missing_conversation_id")
        resp = result_payload.get("response")
        if isinstance(resp, str):
            raw_response_text = resp

    # Build chronological read_events list and check completeness & sequentiality.
    read_events: list[dict[str, Any]] = []
    read_incomplete = False
    for step_idx in tool_order:
        c = tool_calls[step_idx]
        rel = c["files"][0] if len(c["files"]) == 1 else None
        if c["state"] != "DONE" or c["done_event_index"] is None or c["error"] or rel is None:
            read_incomplete = True
        role = "full" if rel == full_filename else ("window" if rel in allowed_window_files else "unknown")
        wid = allowed_window_files.get(rel) if rel in allowed_window_files else None
        read_events.append({
            "step_index": c["step_index"],
            "tool_name": c["tool_name"],
            "request_event_index": c["request_event_index"],
            "done_event_index": c["done_event_index"],
            "file_rel": rel,
            "role": role,
            "window_id": wid,
            "state": c["state"],
            "duration_seconds": c["duration_seconds"],
            "error": c["error"],
            "intervening_agent_step_index": None,
        })

    # Verify strict sequentiality between consecutive reads:
    # next read requested strictly AFTER previous read DONE, AND at least one agent_response DONE in between.
    sequential_verified = True
    for i in range(1, len(read_events)):
        prev_r = read_events[i - 1]
        curr_r = read_events[i]
        prev_done = prev_r["done_event_index"]
        curr_req = curr_r["request_event_index"]
        if prev_done is None or curr_req <= prev_done:
            sequential_verified = False
            continue
        intervening = [
            st_idx
            for ev_i, st_idx in agent_done_steps
            if prev_done < ev_i < curr_req and prev_r["step_index"] < st_idx < curr_r["step_index"]
        ]
        if intervening:
            curr_r["intervening_agent_step_index"] = intervening[-1]
        else:
            sequential_verified = False

    observed_windows = [r["window_id"] for r in read_events if r["role"] == "window" and r["window_id"] is not None]

    # Arm-specific read compliance checks.
    protocol_errors: list[str] = []
    pause_batch = False

    if read_incomplete:
        protocol_errors.append("cli_incomplete_read_events")
        pause_batch = True

    rels_in_order = [r["file_rel"] for r in read_events]
    if arm == "A":
        if len(read_events) == 0:
            protocol_errors.append("a_under_read_zero")
        elif len(read_events) > 1:
            protocol_errors.append(f"a_over_read:{len(read_events)}")
        elif rels_in_order != [full_filename]:
            protocol_errors.append("a_wrong_file_read")
    elif arm == "B":
        if not expected_fixed_windows or len(expected_fixed_windows) != 2:
            raise ValueError("Arm B validation requires expected_fixed_windows of length 2")
        exp_w1, exp_w2 = int(expected_fixed_windows[0]), int(expected_fixed_windows[1])
        if len(read_events) < 3:
            protocol_errors.append(f"b_under_read:{len(read_events)}")
        elif len(read_events) > 3:
            protocol_errors.append(f"b_over_read:{len(read_events)}")
        else:
            if read_events[0]["role"] != "full":
                protocol_errors.append("b_full_not_first")
            if observed_windows != [exp_w1, exp_w2]:
                protocol_errors.append(f"b_window_mismatch:expected={[exp_w1, exp_w2]},actual={observed_windows}")
            if not sequential_verified:
                protocol_errors.append("b_non_sequential_read")
    elif arm == "C":
        if len(read_events) < 3:
            protocol_errors.append(f"c_under_read:{len(read_events)}")
            pause_batch = True
        elif len(read_events) > 3:
            protocol_errors.append(f"c_over_read:{len(read_events)}")
        else:
            if read_events[0]["role"] != "full":
                protocol_errors.append("c_full_not_first")
            if len(observed_windows) != 2:
                protocol_errors.append(f"c_invalid_window_count:{len(observed_windows)}")
            elif observed_windows[0] == observed_windows[1]:
                protocol_errors.append(f"c_duplicate_window_read:{observed_windows[0]}")
            if not sequential_verified:
                protocol_errors.append("c_non_sequential_read")
                pause_batch = True

    # Parse final response using verbatim official SalArt-VQA parser.
    final_answer: str | None = None
    chosen_reason: str | None = None
    option_analysis: dict[str, str] | None = None
    parse_error: str | None = None
    if raw_response_text is not None:
        try:
            parsed = parse_official_response(raw_response_text, question_id)
            final_answer = parsed["answer"]
            chosen_reason = parsed["chosen_reason"]
            option_analysis = parsed["option_analysis"]
        except ValueError as exc:
            parse_error = str(exc)
    else:
        parse_error = "missing_response_text"

    security_violation = bool(security_errors)
    all_failures = security_errors + other_errors + protocol_errors
    if parse_error:
        all_failures.append(f"parse_error:{parse_error}")

    is_valid = (not all_failures) and (final_answer is not None)
    failure_reason = "; ".join(all_failures) if all_failures else None

    return ValidationOutcome(
        is_valid=is_valid,
        failure_reason=failure_reason,
        security_violation=security_violation,
        pause_batch=pause_batch,
        conversation_id_sha256=session_sha,
        model=actual_model,
        permission_mode=perm_mode,
        status=status,
        num_turns=num_turns if isinstance(num_turns, int) else None,
        duration_seconds=duration_seconds if isinstance(duration_seconds, (int, float)) else None,
        usage=usage,
        read_events=read_events,
        observed_windows=observed_windows,
        sequential_verified=sequential_verified,
        final_answer=final_answer if is_valid else None,
        chosen_reason=chosen_reason,
        option_analysis=option_analysis,
        raw_response_text=raw_response_text,
        parse_error=parse_error,
        desensitized_events=desensitized,
    )
