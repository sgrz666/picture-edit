"""Strict CLI stream-json tool-event auditing for workspace-based group reward evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from ...config import sha256_bytes
from ..backends import BackendError
from .manifest import FACE_HAND_PROTOCOL, verify_manifest


ALLOWED_READ_TOOLS = frozenset(("read_file", "view_file"))


@dataclass(frozen=True)
class EventValidationReport:
    conversation_id: str
    session_sha256: str
    model: str
    effort: str | None
    num_turns: int
    duration_seconds: float | None
    usage: dict[str, Any]
    required_files_read: tuple[str, ...]
    optional_files_read: tuple[str, ...]
    metadata_files_read: tuple[str, ...]
    tool_call_count: int
    raw_result_payload: dict[str, Any] | str


def _extract_path_candidates(parameters: Any) -> list[str]:
    """Extract all path-like string arguments from a read_file/view_file tool call."""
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


def _resolve_workspace_relpath(raw_path: str, workspace_root: Path, allowed_files: set[str]) -> str:
    """Resolve a tool path parameter strictly inside workspace_root and verify allowlist membership."""
    cleaned = raw_path.replace("\\", "/")
    if cleaned.startswith("~") or ".." in Path(cleaned).parts:
        raise BackendError(f"cli_outside_workspace_access:{raw_path}")
    ws_resolved = workspace_root.resolve()
    candidate = Path(cleaned)
    if candidate.is_absolute():
        try:
            resolved = candidate.resolve()
            rel = resolved.relative_to(ws_resolved).as_posix()
        except ValueError:
            raise BackendError(f"cli_outside_workspace_access:{raw_path}") from None
    else:
        resolved = (ws_resolved / candidate).resolve()
        try:
            rel = resolved.relative_to(ws_resolved).as_posix()
        except ValueError:
            raise BackendError(f"cli_outside_workspace_access:{raw_path}") from None
    if rel not in allowed_files:
        raise BackendError(f"cli_disallowed_file_read:{rel}")
    return rel


def validate_tool_events(
    events: Sequence[Mapping[str, Any]],
    *,
    expected_model: str,
    expected_effort: str,
    workspace_root: Path,
    manifest: Mapping[str, Any],
    require_all_images: bool = True,
    allow_roi_recheck: bool = True,
    max_roi_reads: int | None = None,
) -> EventValidationReport:
    """Verify CLI model, session independence, tool allowlist, path containment, and full image coverage."""
    face_hand = manifest.get("protocol_version") == FACE_HAND_PROTOCOL
    if face_hand:
        verify_manifest(manifest)
        require_all_images = True
    required_files = set(manifest["required_files"])
    optional_files = set(manifest["optional_files"])
    metadata_files = set(manifest["metadata_files"])
    allowed_files = set(required_files) | set(metadata_files)
    if allow_roi_recheck:
        allowed_files |= optional_files

    init_payload: dict[str, Any] | None = None
    result_payload: dict[str, Any] | None = None
    calls: dict[int, dict[str, Any]] = {}

    for event in events:
        if not isinstance(event, Mapping):
            raise BackendError("cli_malformed_event")
        kind = event.get("event")
        if kind == "init":
            if init_payload is not None:
                raise BackendError("cli_multiple_sessions")
            init_payload = dict(event.get("init") or {})
        elif kind == "result":
            if result_payload is not None:
                raise BackendError("cli_multiple_results")
            result_payload = dict(event.get("result") or {})
        step = event.get("step_update")
        if not isinstance(step, Mapping) or step.get("step_type") != "tool":
            continue
        step_index = step.get("step_index")
        if type(step_index) is not int:
            raise BackendError("cli_invalid_tool_step")
        entry = calls.setdefault(step_index, {"tool": None, "state": None, "files": set(), "error": False})
        tool_name = step.get("tool_name") or entry["tool"]
        if tool_name not in ALLOWED_READ_TOOLS:
            raise BackendError(f"cli_unexpected_tool:{tool_name}")
        entry["tool"] = tool_name
        entry["state"] = step.get("state")
        info = step.get("tool_info") or {}
        if info.get("error"):
            entry["error"] = True
            raise BackendError(f"cli_tool_read_failed:{info.get('error')}")
        params = info.get("parameters")
        raw_paths = _extract_path_candidates(params)
        if face_hand and params is not None and len(raw_paths) != 1:
            raise BackendError("cli_unverifiable_tool_parameters")
        if raw_paths:
            for rp in raw_paths:
                rel = _resolve_workspace_relpath(rp, workspace_root, allowed_files)
                if face_hand and entry["files"] and rel not in entry["files"]:
                    raise BackendError("cli_changed_read_path")
                entry["files"].add(rel)
        elif params is not None:
            # Fallback string scan only if parameters had an alternate key name, still strictly checking allowlist.
            dumped = json.dumps(params, ensure_ascii=False)
            if ".." in dumped or "private" in dumped:
                raise BackendError("cli_outside_workspace_access")
            matched = {
                rel for rel in allowed_files
                if re.search(r"(?<![\w./-])" + re.escape(rel) + r"(?![\w./-])", dumped)
            }
            if not matched:
                raise BackendError("cli_unverifiable_tool_parameters")
            entry["files"].update(matched)

    if init_payload is None:
        raise BackendError("cli_missing_init")
    actual_model = init_payload.get("model")
    if actual_model != expected_model:
        raise BackendError(f"cli_model_mismatch:expected={expected_model},actual={actual_model}")
    actual_effort = init_payload.get("effort")
    if actual_effort not in (None, expected_effort):
        raise BackendError(f"cli_effort_mismatch:expected={expected_effort},actual={actual_effort}")

    if result_payload is None:
        raise BackendError("cli_missing_result")
    if result_payload.get("denied_actions"):
        raise BackendError("cli_denied_actions")
    num_turns = result_payload.get("num_turns")
    if (
        result_payload.get("status") != "SUCCESS"
        or result_payload.get("model") not in (None, expected_model)
        or type(num_turns) is not int
        or not 1 <= num_turns <= 3
        or not isinstance(result_payload.get("conversation_id"), str)
        or not result_payload["conversation_id"].strip()
    ):
        raise BackendError("cli_incomplete_session")

    seen_files: set[str] = set()
    for call in calls.values():
        if call["state"] != "DONE" or call["error"] or not call["files"]:
            raise BackendError("cli_unverified_read")
        if max_roi_reads is not None and seen_files.intersection(call["files"], optional_files):
            raise BackendError("cli_duplicate_roi_read")
        seen_files.update(call["files"])
        if max_roi_reads is not None and len(seen_files & optional_files)>max_roi_reads:
            raise BackendError("cli_roi_budget_exceeded")

    if require_all_images:
        missing_required = required_files - seen_files
        if missing_required:
            raise BackendError(f"cli_missing_required_images:{sorted(missing_required)}")

    payload = result_payload.get("structured_output")
    if payload is None:
        payload = result_payload.get("response")
    if not isinstance(payload, (dict, str)):
        raise BackendError("cli_invalid_response_payload")

    conv_id = result_payload["conversation_id"]
    usage = dict(result_payload.get("usage") or {})
    return EventValidationReport(
        conversation_id=conv_id,
        session_sha256=sha256_bytes(conv_id.encode("utf-8")),
        model=actual_model,
        effort=actual_effort,
        num_turns=int(result_payload["num_turns"]),
        duration_seconds=result_payload.get("duration_seconds"),
        usage=usage,
        required_files_read=tuple(sorted(seen_files & required_files)),
        optional_files_read=tuple(sorted(seen_files & optional_files)),
        metadata_files_read=tuple(sorted(seen_files & metadata_files)),
        tool_call_count=len(calls),
        raw_result_payload=payload,
    )
