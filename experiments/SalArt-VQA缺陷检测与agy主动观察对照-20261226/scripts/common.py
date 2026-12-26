"""Shared constants, hashing, desensitization, and official SalArt-VQA response parsing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

DATASET_REPO = "salartvqa/SalArt-VQA"
DATASET_REVISION = "f4e90e49f0ca033c5191c210735d8d3e53eed948"
DATASET_TAG = "v1"
GLOBAL_SEED = 20261226

MODEL_ID = "gemini-helium-high"
EXPECTED_CLI_VERSION = "1.6.4"

ARMS = ("A", "B", "C")
ARM_LABELS = {
    "A": "A_只看整图",
    "B": "B_固定选区",
    "C": "C_自主选区",
}

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_READ_TOOLS = frozenset(("read_file", "view_file"))

DENIED_TOOLS = (
    "run_command",
    "write_file",
    "write_to_file",
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
    "sed_file",
    "search_web",
    "read_url_content",
    "list_dir",
    "find_by_name",
    "grep_search",
    "invoke_subagent",
    "define_subagent",
    "manage_subagents",
    "run_workflow",
    "schedule",
    "swarm",
    "send_message",
    "manage_task",
    "ask_question",
    "call_mcp_tool",
    "list_resources",
    "read_resource",
    "generate_image",
    "browser_subagent",
    "open_browser_url",
    "read_browser_page",
    "browser_click_element",
    "browser_drag_pixel_to_pixel",
    "browser_get_dom",
    "browser_get_network_request",
    "browser_input",
    "browser_list_network_requests",
    "browser_mouse_down",
    "browser_mouse_up",
    "browser_move_mouse",
    "browser_press_key",
    "browser_refresh_page",
    "browser_resize_window",
    "browser_scroll",
    "browser_scroll_dom",
    "browser_select_option",
    "browser_wait",
    "capture_browser_console_logs",
    "capture_browser_screenshot",
    "click_browser_pixel",
    "execute_browser_javascript",
    "list_browser_pages",
    "notebook_edit",
    "notebook_execution",
    "delete_knowledge",
    "search_marketplace",
    "list_plugin_accounts",
    "command_status",
    "send_command_input",
    "manage_inbox",
)

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"sk-[0-9A-Za-z]{20,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
    re.compile(r"hf_[0-9A-Za-z]{20,}"),
    re.compile(r"(?i)bearer\s+[0-9A-Za-z._\-]{20,}"),
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def assert_no_secrets(payload: Any, *, context: str = "payload") -> None:
    dumped = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    for pat in _SECRET_PATTERNS:
        if pat.search(dumped):
            raise ValueError(f"Potential secret detected in {context}")


def write_json(path: Path, payload: Any) -> None:
    assert_no_secrets(payload, context=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sanitize_path_string(value: str, workspace_root: Path) -> str:
    """Replace absolute workspace/user paths with a neutral <WORKSPACE> placeholder."""
    ws_resolved = workspace_root.resolve()
    ws_posix = ws_resolved.as_posix()
    ws_win = str(ws_resolved)
    out = value.replace("\\", "/")
    out = out.replace(ws_posix, "<WORKSPACE>")
    out = out.replace(ws_win.replace("\\", "/"), "<WORKSPACE>")
    # Guard against any residual C:/Users/<user> or /home/<user> prefix
    out = re.sub(r"[A-Za-z]:/Users/[^/\s\"']+", "<USER_HOME>", out)
    out = re.sub(r"/home/[^/\s\"']+", "<USER_HOME>", out)
    return out


def sanitize_object(obj: Any, workspace_root: Path) -> Any:
    if isinstance(obj, str):
        return sanitize_path_string(obj, workspace_root)
    if isinstance(obj, Mapping):
        return {k: sanitize_object(v, workspace_root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_object(v, workspace_root) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_object(v, workspace_root) for v in obj]
    return obj


def normalize_answer(text: Any, question: str) -> str | None:
    """Official SalArt-VQA normalize_answer (verbatim logic from metrics.py)."""
    if not isinstance(text, str):
        return None
    q = question.lower()
    value = text.strip().lower() if q == "q1" else text.strip().upper()
    allowed = ("yes", "no") if q == "q1" else tuple("ABCDE")
    return value if value in allowed else None


def parse_official_response(text: str, question: str) -> dict[str, Any]:
    """Official SalArt-VQA parse_response (verbatim logic from metrics.py).

    Reads the final JSON object containing `answer`, `chosen_reason`, `option_analysis`,
    allowing surrounding reasoning text or Markdown fences.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty response text")
    decoder = json.JSONDecoder()
    value = None
    for match in re.finditer(r"\{", text):
        try:
            candidate, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(candidate, dict) and "answer" in candidate:
            value = candidate
    if not isinstance(value, dict) or set(value.keys()) != {"answer", "chosen_reason", "option_analysis"}:
        raise ValueError("Required JSON keys: answer, chosen_reason, option_analysis")
    q = question.lower()
    answer = normalize_answer(value["answer"], q)
    if answer is None:
        raise ValueError("Invalid answer choice")
    if not isinstance(value["chosen_reason"], str) or not value["chosen_reason"].strip():
        raise ValueError("chosen_reason must be a nonempty string")
    keys = {"yes", "no"} if q == "q1" else set("ABCDE")
    analysis = value["option_analysis"]
    if not isinstance(analysis, dict) or set(analysis.keys()) != keys:
        raise ValueError("option_analysis must explain every answer choice")
    if any(not isinstance(v, str) or not v.strip() for v in analysis.values()):
        raise ValueError("Each option explanation must be a nonempty string")
    return {
        "answer": answer,
        "chosen_reason": value["chosen_reason"],
        "option_analysis": analysis,
    }
