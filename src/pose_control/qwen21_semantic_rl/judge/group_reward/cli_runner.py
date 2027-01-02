"""Group-level Gemini CLI runner with isolated runtime permissions, event auditing, and caching."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping

from ...config import JudgeConfigSpec, assert_no_secrets, sha256_json
from ..backends import BackendError
from ..gemini_cli import AGY_SHA256
from .event_validator import EventValidationReport, validate_tool_events
from .manifest import FACE_HAND_PROTOCOL, GROUP_CACHE_NAMESPACE, group_cache_key
from .repair import apply_patch, repair_request, score_issues
from .rank_compiler import compile_group_rankings
from .response_validator import GroupValidationReport, validate_group_response
from .score_compiler import compile_expected_scores
from .workspace import GroupWorkspace, verify_workspace_integrity


SUPPORTED_CLI_MODELS = frozenset((
    "gemini-helium-xhigh",
    "gemini-helium-high",
    "gemini-helium-medium",
    "gemini-helium-low",
    "gemini-4-hydrogen-xhigh",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-medium",
    "gemini-4-hydrogen-low",
    "gemini-4-neon-high",
))
SUPPORTED_EFFORTS = frozenset(("low", "medium", "high", "xhigh", "max"))

_DENIED_TOOLS = (
    "run_command",
    "write_file",
    "edit_file",
    "search_web",
    "invoke_subagent",
    "define_subagent",
    "manage_subagents",
    "run_workflow",
    "schedule",
    "swarm",
    "send_message",
    "manage_task",
    "ask_question",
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
    "browser_wait",
)


@dataclass(frozen=True)
class GroupEvaluationResult:
    status: str
    error: str | None
    cache_key: str
    cache_hit: bool
    attempts: int
    latency_s: float
    model: str
    effort: str
    session_sha256: str | None
    usage: dict[str, Any] | None
    raw_response: dict[str, Any] | str | None
    validated_response: dict[str, Any] | None
    compiled_scores: dict[str, Any] | None
    compiled_rankings: dict[str, Any] | None
    event_report: EventValidationReport | None
    validation_report: GroupValidationReport | None
    metrics: dict[str, Any]


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_constant(val):
    raise ValueError(f"Non-finite JSON constant: {val!r}")


def _write_json_overwrite(path: Path, payload: Any) -> None:
    assert_no_secrets(payload, context=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _build_isolation_settings(isolated_workspace: Path) -> dict[str, Any]:
    """Construct strict per-session CLI settings allowing ONLY reads inside isolated_workspace."""
    ws_posix = isolated_workspace.resolve().as_posix()
    return {
        "toolPermission": "request-review",
        "permissions": {
            "allow": [
                f"read_file({ws_posix}/**)",
                f"view_file({ws_posix}/**)",
            ],
            "deny": list(_DENIED_TOOLS),
        },
    }


def _sanitized_env(*, preserve_gemini_api_key: bool = False) -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if preserve_gemini_api_key and k == "GEMINI_API_KEY":
            env[k] = v
            continue
        if re.search(r"API_KEY|PASSWORD|SECRET|ACCESS_TOKEN|CREDENTIAL", k, re.I):
            continue
        env[k] = v
    return env


def _absolute_prompt(prompt, root, manifest):
    """Only the runner knows the temporary path. Never give the judge the source tree."""
    root = root.resolve()
    paths = []
    for rel in manifest["required_files"]:
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or path.relative_to(root).as_posix() != rel:
            raise ValueError("Invalid isolated image path")
        absolute = path.as_posix()
        paths.append(absolute)
        prompt = prompt.replace(f"`{rel}`", f"`{absolute}`")
    return (prompt + "\nUse only these exact absolute Path arguments for required read_file calls, "
            "without abbreviating or rebuilding the directory:\n" + "\n".join(paths))


def _run_stream(args, cwd, timeout):
    # Iterating a PIPE before calling wait(timeout=...) can block forever on a silent CLI.
    try:
        return subprocess.run(args, cwd=cwd, env=_sanitized_env(), stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        # A timeout cannot turn an already denied tool action into a retry.
        partial = exc.stdout or b""
        events = _events(partial[:partial.rfind(b"\n")+1])
        diagnostic = _exit_error(subprocess.CompletedProcess([], -1, stderr=exc.stderr or b""), events, "cli")
        if diagnostic.code == "cli_denied_actions" or "_denied_" in diagnostic.code:
            raise diagnostic from None
        raise BackendError("agy_group_timeout", retryable=True, usage=diagnostic.usage) from None


def _events(stdout):
    events = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
        except ValueError:
            raise BackendError("cli_malformed_event") from None
        if not isinstance(event, dict):
            raise BackendError("cli_malformed_event")
        events.append(event)
    return events


def _exit_error(proc, events, stage):
    # Persist codes only. Stderr may include URLs, credentials, or prompt content.
    message = proc.stderr.lower()
    usage = next(((e.get("result") or {}).get("usage") for e in reversed(events)
                  if e.get("event") == "result"), None)
    if any((e.get("result") or {}).get("denied_actions") or
           ((e.get("step_update") or {}).get("tool_info") or {}).get("error") for e in events):
        return BackendError("cli_denied_actions", usage=usage)
    for kind, phrases in (
        ("denied", (b"denied", b"permission", b"forbidden", b"sandbox")),
        ("model", (b"invalid model", b"unsupported model")),
        ("auth", (b"sign in", b"unauthorized", b"invalid_grant")),
        ("quota", (b"quota", b"rate limit", b"resource_exhausted", b"429")),
        ("network", (b"timeout", b"timed out", b"connection", b"deadline exceeded", b"eof", b"unavailable")),
    ):
        if any(word in message for word in phrases):
            return BackendError(f"{stage}_{kind}_exit_{proc.returncode}", retryable=kind == "network", usage=usage)
    return BackendError(f"{stage}_exit_{proc.returncode}", usage=usage)


class GroupCLIRunner:
    """Executes one fresh, isolated Antigravity CLI session per GroupWorkspace."""

    def __init__(
        self,
        *,
        model: str,
        reasoning_effort: str,
        timeout_s: float = 900.0,
        executable: Path | None = None,
        expected_cli_sha256: str | None = AGY_SHA256,
        cli_version: str = "agy-1.5.30",
        use_sandbox: bool = True,
        staging_root: Path | None = None,
    ):
        if model not in SUPPORTED_CLI_MODELS:
            raise BackendError(f"unsupported_cli_model:{model}", may_have_billed=False)
        if reasoning_effort not in SUPPORTED_EFFORTS or not model.endswith("-"+reasoning_effort):
            raise BackendError(f"unsupported_cli_effort:{reasoning_effort}", may_have_billed=False)
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise BackendError("invalid_cli_timeout", may_have_billed=False)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_s = float(timeout_s)
        self.executable = executable or (Path.home() / ".local/bin/agy")
        self.expected_cli_sha256 = expected_cli_sha256
        self.cli_version = cli_version
        self.use_sandbox = use_sandbox
        self.staging_root = staging_root

    def resolve_executable(self) -> tuple[str, str]:
        try:
            with self.executable.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
        except OSError:
            raise BackendError("agy_unavailable", may_have_billed=False) from None
        if self.expected_cli_sha256 and digest != self.expected_cli_sha256:
            raise BackendError("agy_revision_mismatch", may_have_billed=False)
        return str(self.executable), digest

    def numeric_patch(self, issues):
        """Text-only correction in a fresh empty cwd using the same CLI flags as vision."""
        exe, _ = self.resolve_executable()
        prompt, schema = repair_request(issues)
        assert_no_secrets(prompt, context="score repair")
        root = Path(tempfile.mkdtemp(prefix="agy-numeric-", dir=self.staging_root)).resolve()
        cwd = root / "empty"
        cwd.mkdir()
        settings = _build_isolation_settings(cwd)
        settings["permissions"]["allow"] = []
        settings["permissions"]["deny"].extend(["read_file", "view_file"])
        _write_json_overwrite(root / "settings.json", settings)
        _write_json_overwrite(root / "schema.json", schema)
        limit = min(300, math.ceil(self.timeout_s))
        args = [exe, "-p", prompt, "--model", self.model, "--settings", str(root / "settings.json"),
                "--output-format", "stream-json", "--json-schema", str(root / "schema.json"),
                "--print-timeout", f"{limit}s", "--disable-slash-commands", "--sandbox"]
        try:
            proc = _run_stream(args, cwd, limit + 15)
        except BackendError as exc:
            if exc.code == "agy_group_timeout":
                raise BackendError("numeric_repair_timeout", retryable=True, usage=exc.usage) from None
            raise
        events = _events(proc.stdout)
        if any((e.get("step_update") or {}).get("step_type") == "tool" for e in events):
            raise BackendError("unexpected_repair_tools")
        if proc.returncode:
            raise _exit_error(proc, events, "numeric_repair")
        try:
            return validate_tool_events(events, expected_model=self.model, expected_effort=self.reasoning_effort,
                workspace_root=cwd, manifest={"required_files": [], "optional_files": [], "metadata_files": []})
        except BackendError as exc:
            usage = next(((e.get("result") or {}).get("usage") for e in reversed(events)
                          if e.get("event") == "result"), None)
            raise BackendError(exc.code, usage=usage, retryable=exc.code in
                               {"cli_missing_result", "cli_invalid_response_payload"}) from None

    def run_once(
        self,
        workspace: GroupWorkspace,
        *,
        prompt_text: str,
        events_log_path: Path,
        stderr_log_path: Path,
    ) -> tuple[list[dict[str, Any]], int, float, Path]:
        """Run one isolated CLI session inside a temp mirror of judge_workspace (no parent private/ dir)."""
        exe, _ = self.resolve_executable()
        assert_no_secrets([prompt_text, workspace.schema], context="group_cli_input")
        verify_workspace_integrity(workspace)

        if self.staging_root is not None:
            self.staging_root.mkdir(parents=True, exist_ok=True)
        iso_root = Path(tempfile.mkdtemp(prefix="agy-group-iso-", dir=self.staging_root)).resolve()
        iso_ws = iso_root / "judge_workspace"
        try:
            shutil.copytree(workspace.judge_workspace, iso_ws)
            verify_workspace_integrity(workspace, root_override=iso_ws)

            settings_path = iso_root / "settings.json"
            settings_path.write_text(
                json.dumps(_build_isolation_settings(iso_ws), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            args = [
                exe,
                "-p",
                _absolute_prompt(prompt_text, iso_ws, workspace.manifest),
                "--model",
                self.model,
                # The model ID already specifies the effort tier.
                "--settings",
                str(settings_path),
                "--output-format",
                "stream-json",
                "--json-schema",
                str(iso_ws / "schema.json"),
                "--print-timeout",
                f"{math.ceil(self.timeout_s)}s",
                "--disable-slash-commands",
            ]
            if self.use_sandbox:
                args.append("--sandbox")

            events_log_path.parent.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            proc = _run_stream(args, iso_ws, self.timeout_s + 30)
            events = _events(proc.stdout)
            with events_log_path.open("x", encoding="utf-8") as ev_out:
                for event in events:
                    step = event.get("step_update") or {}
                    info = step.get("tool_info") or {}
                    record = {
                        "event": event.get("event"),
                        "step_index": step.get("step_index"),
                        "step_type": step.get("step_type"),
                        "state": step.get("state"),
                        "tool_name": step.get("tool_name"),
                        "parameters": info.get("parameters") if step.get("step_type") == "tool" else None,
                        "error": bool(info.get("error")),
                    }
                    assert_no_secrets(record, context="group event")
                    ev_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if proc.returncode:
                error = _exit_error(proc, events, "visual")
                stderr_log_path.write_text(error.code, encoding="utf-8")
                raise error
            return events, proc.returncode, round(time.monotonic() - started, 3), iso_ws
        finally:
            verify_workspace_integrity(workspace, root_override=iso_ws)



class GroupRewardJudge:
    """Workspace-based Group Semantic Reward Agent with isolated caching, event auditing, and compilers."""

    def __init__(
        self,
        cfg: JudgeConfigSpec,
        *,
        runner: GroupCLIRunner | None = None,
        custom_executor: Callable[[GroupWorkspace, str, Path, Path], tuple[list[dict[str, Any]], int, float, Path]] | None = None,
        request_budget: Any | None = None,
    ):
        self.cfg = cfg
        self.group_cfg = cfg.group_reward
        self.tokens = 0
        self.request_budget = request_budget
        self.cache_root = Path(cfg.cache_root) / GROUP_CACHE_NAMESPACE
        self.cache_root.mkdir(parents=True, exist_ok=True)
        # Strictly separate SQLite DB from legacy per-candidate `responses.sqlite3`!
        self.cache_path = self.cache_root / "group_responses.sqlite3"
        with closing(self._cache_conn()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS group_responses (key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
        if custom_executor is not None:
            self.runner = runner
            self._custom_executor = custom_executor
        else:
            self._custom_executor = None
            self.runner = runner or GroupCLIRunner(
                model=cfg.model,
                reasoning_effort=cfg.reasoning_effort,
                timeout_s=cfg.timeout_s,
                use_sandbox=self.group_cfg.use_sandbox,
                staging_root=self.cache_root / "staging",
            )

    def _cache_conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.cache_path, timeout=20)

    def _get_cached(self, key: str) -> dict[str, Any] | None:
        with closing(self._cache_conn()) as conn:
            row = conn.execute("SELECT payload FROM group_responses WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        cached = json.loads(row[0])
        assert_no_secrets(cached, context="cached_group_judge_response")
        return cached

    def _put_cached(self, key: str, payload: Mapping[str, Any]) -> None:
        assert_no_secrets(payload, context="cached_group_judge_response")
        serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with closing(self._cache_conn()) as conn, conn:
            conn.execute("INSERT OR IGNORE INTO group_responses(key, payload) VALUES (?, ?)", (key, serialized))

    def _cli_identity(self) -> tuple[str, str]:
        if self.runner is not None:
            if self._custom_executor is None:
                _, sha = self.runner.resolve_executable()
            else:
                sha = self.runner.expected_cli_sha256 or ("0" * 64)
            return self.runner.cli_version, sha
        return "custom-runner", "0" * 64

    def _budget(self):
        if self.tokens >= self.cfg.budget.max_total_tokens:
            raise RuntimeError("Group CLI token budget exhausted")

    def _reserve_request(self, kind: str, *, group_id: str, attempt: int, repair_attempt: int | None = None) -> str | None:
        if self.request_budget is None:
            return None
        return self.request_budget.authorize_request(
            kind=kind, group_id=group_id, attempt=attempt, repair_attempt=repair_attempt,
        )

    def _finish_request(self, token_id: str | None, *, status: str, tokens: int = 0, error: str | None = None) -> None:
        if self.request_budget is None or token_id is None:
            return
        self.request_budget.record_result(token_id, status=status, tokens=tokens, error=error)

    def _repair(self, workspace, parsed, issues, visual, attempt, account):
        """Retry only the text patch. Never rescore images after committing to a repair."""
        tries = 1 + min(2, max(0, int(self.cfg.schema_retries)))
        used_sessions = {visual.session_sha256}
        for number in range(1, tries+1):
            self._budget()
            req_id = self._reserve_request("numeric_patch", group_id=workspace.group_id, attempt=attempt, repair_attempt=number)
            started = time.monotonic()
            try:
                receipt = self.runner.numeric_patch(issues)
            except BackendError as exc:
                toks = int((exc.usage or {}).get("total_tokens", 0) or 0)
                self._finish_request(req_id, status="failed", tokens=toks, error=exc.code)
                account("numeric_patch", attempt, exc.usage, time.monotonic()-started,
                        repair_attempt=number, error=exc.code)
                if not exc.retryable or number == tries:
                    raise
                continue
            except Exception as exc:
                self._finish_request(req_id, status="failed", tokens=0, error=f"{type(exc).__name__}: {exc}")
                raise
            toks = int((receipt.usage or {}).get("total_tokens", 0) or 0)
            self._finish_request(req_id, status="succeeded", tokens=toks)
            account("numeric_patch", attempt, receipt.usage, receipt.duration_seconds,
                    repair_attempt=number)
            if receipt.session_sha256 in used_sessions:
                raise BackendError("cli_reused_repair_session")
            used_sessions.add(receipt.session_sha256)
            try:
                patch = receipt.raw_result_payload
                if isinstance(patch, str):
                    patch = json.loads(patch, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
                assert_no_secrets(patch, context="numeric reply")
                result = apply_patch(parsed, issues, patch)
            except (TypeError, ValueError, KeyError) as exc:
                if "API key" in str(exc):
                    raise BackendError("unsafe_repair_reply") from None
                if number == tries:
                    raise BackendError("numeric_repair_invalid", retryable=True) from None
                continue
            repair = dict(issues=issues, reply=patch, session_sha256=receipt.session_sha256,
                          repair_attempt=number, visual_session_sha256=visual.session_sha256)
            _write_json_overwrite(workspace.judge_results/f"repair_attempt_{attempt:02d}.json", repair)
            return result, repair

    def evaluate_group(self, workspace: GroupWorkspace) -> GroupEvaluationResult:
        """Evaluate one frozen GroupWorkspace end-to-end with strict verification and bounded retries."""
        verify_workspace_integrity(workspace)
        face_hand = workspace.manifest["protocol_version"] == FACE_HAND_PROTOCOL
        if getattr(self.group_cfg, "face_hand", False) is not face_hand:
            raise ValueError("Configured face-hand protocol differs from the frozen workspace")
        if face_hand and not all(flag is True for flag in (
            self.group_cfg.require_all_images, self.group_cfg.validate_tool_events, self.group_cfg.require_evidence,
            self.group_cfg.require_score_distribution, self.group_cfg.strict_anatomy_gate,
            self.group_cfg.workspace_isolation, self.group_cfg.use_sandbox, self.group_cfg.fresh_session,
        )):
            raise ValueError("Incomplete face-hand audit or scoring configuration")
        protocol = FACE_HAND_PROTOCOL if face_hand else self.group_cfg.protocol
        cli_version, cli_sha = self._cli_identity()
        cache_key = group_cache_key(
            model=self.cfg.model,
            reasoning_effort=self.cfg.reasoning_effort,
            cli_version=cli_version,
            cli_sha256=cli_sha,
            manifest=workspace.manifest,
            policy_version=workspace.policy_version,
            schema_sha256=workspace.schema_sha256,
            rubric_sha256=workspace.rubric_sha256,
        )
        started = time.perf_counter()

        cache_key = sha256_json([cache_key,self.group_cfg.max_roi_reads,self.group_cfg.repair_scores])
        if face_hand:
            cache_key = sha256_json([cache_key, workspace.file_digests["manifest.json"]])
        cached = self._get_cached(cache_key)
        if cached is not None:
            if face_hand:
                receipt = cached.get("metrics", {})
                if (not cached.get("session_sha256") or receipt.get("cache_key") != cache_key
                        or receipt.get("protocol_version") != protocol
                        or receipt.get("required_files_read") != sorted(workspace.manifest["required_files"])):
                    raise ValueError("Missing or inconsistent cached face-hand read receipt")
            raw_data = cached["validated_response"]
            original = cached.get("raw_response", raw_data)
            val_report = validate_group_response(
                raw_data,
                workspace.manifest,
                require_evidence=self.group_cfg.require_evidence,
                require_bbox=self.group_cfg.require_bbox,
                allow_null_bbox=self.group_cfg.allow_null_bbox,
                require_score_distribution=self.group_cfg.require_score_distribution,
                require_overall_ranking=self.group_cfg.require_overall_ranking,
                require_regional_rankings=self.group_cfg.require_regional_rankings,
                allow_ties=self.group_cfg.allow_ties,
                strict_anatomy_gate=self.group_cfg.strict_anatomy_gate,
            )
            compiled_scores = compile_expected_scores(
                raw_data,
                score_mode=self.group_cfg.score_mode,
                strict_anatomy_gate=self.group_cfg.strict_anatomy_gate,
                protocol_version=protocol,
            )
            compiled_rankings = compile_group_rankings(raw_data, workspace.manifest["read_order"])
            metrics = {
                **cached.get("metrics", {}),
                "cache_key": cache_key,
                "cache_hit": True,
                "attempts": 0,
                "usage": None, "total_usage": {}, "total_latency_s": round(time.perf_counter()-started,3),
                "attempt_history": [], "sessions": [],
                "elapsed_s": round(time.perf_counter() - started, 3),
            }
            _write_json_overwrite(workspace.judge_results / "response_raw.json", original)
            _write_json_overwrite(workspace.judge_results / "response_validated.json", raw_data)
            _write_json_overwrite(workspace.judge_results / "metrics.json", metrics)
            return GroupEvaluationResult(
                status="ok",
                error=None,
                cache_key=cache_key,
                cache_hit=True,
                attempts=0,
                latency_s=time.perf_counter() - started,
                model=self.cfg.model,
                effort=self.cfg.reasoning_effort,
                session_sha256=cached.get("session_sha256"),
                usage=None,
                raw_response=original,
                validated_response=raw_data,
                compiled_scores=compiled_scores,
                compiled_rankings=compiled_rankings,
                event_report=None,
                validation_report=val_report,
                metrics=metrics,
            )

        base_prompt = (workspace.judge_workspace / "judge_prompt.md").read_text(encoding="utf-8")
        max_attempts = 1 + max(0, int(self.cfg.schema_retries))
        last_error: str | None = None
        last_raw: Any = None
        last_metrics: dict[str, Any] = {}
        attempt_history: list[dict[str, Any]] = []
        sessions = []
        total_usage = {}

        def account(kind, attempt, usage, elapsed, **extra):
            sessions.append(dict(kind=kind, attempt=attempt, usage=usage, elapsed_s=elapsed, **extra))
            for key, value in (usage or {}).items():
                if type(value) is int and value >= 0:
                    total_usage[key] = total_usage.get(key, 0) + value
                    if key == "total_tokens":
                        self.tokens += value
            _write_json_overwrite(workspace.judge_results/"usage.json",
                                  dict(sessions=sessions, total_usage=total_usage, tokens_after=self.tokens))
            if self.tokens > self.cfg.budget.max_total_tokens:
                raise RuntimeError("Group CLI token budget exceeded")

        for attempt in range(1, max_attempts + 1):
            self._budget()
            stage = "visual"
            visual_started = time.monotonic()
            prompt = base_prompt
            repair = None
            if attempt > 1 and last_error:
                prompt = (
                    base_prompt
                    + "\n\n## 上次校验失败提示（仅用于修正格式/完整性，不得改变客观评价标准）\n"
                    + f"- 失败原因：{last_error}\n"
                    + "- 请确保所有必需图片均已通过视觉工具打开，每个可评价区域的 `score_distribution` 五项整数之和严格为 100，"
                    + "`score` 为最大概率项，确认严重缺陷最高 1 分且 2/3/4 分概率为 0，且所有候选在每个排序维度中各出现一次。\n"
                )
            events_path = workspace.judge_results / f"events_attempt_{attempt:02d}.jsonl"
            stderr_path = workspace.judge_results / ("stderr.log" if attempt == 1 else f"stderr_attempt_{attempt:02d}.log")
            visual_req_id = self._reserve_request("visual", group_id=workspace.group_id, attempt=attempt)
            visual_finalized = False
            try:
                if self._custom_executor is not None:
                    events, returncode, elapsed_s, iso_ws = self._custom_executor(workspace, prompt, events_path, stderr_path)
                    if face_hand:
                        verify_workspace_integrity(workspace, root_override=iso_ws)
                else:
                    assert self.runner is not None
                    events, returncode, elapsed_s, iso_ws = self.runner.run_once(
                        workspace,
                        prompt_text=prompt,
                        events_log_path=events_path,
                        stderr_log_path=stderr_path,
                    )
                stage = "receipt"
                reported = next((e.get("result") or {} for e in reversed(events) if e.get("event")=="result"), {})
                vis_toks = int(((reported.get("usage") or {}).get("total_tokens", 0)) or 0)
                account("visual",attempt,reported.get("usage"),elapsed_s)
                if returncode != 0:
                    err_code = (
                        "cli_invalid_model_selection"
                        if stderr_path.exists() and b"invalid model selection" in stderr_path.read_bytes()
                        else f"agy_exit_code_{returncode}"
                    )
                    self._finish_request(visual_req_id, status="failed", tokens=vis_toks, error=err_code)
                    visual_finalized = True
                    raise BackendError(err_code)
                self._finish_request(visual_req_id, status="succeeded", tokens=vis_toks)
                visual_finalized = True

                ev_report: EventValidationReport | None = None
                if self.group_cfg.validate_tool_events:
                    ev_report = validate_tool_events(
                        events,
                        expected_model=self.cfg.model,
                        expected_effort=self.cfg.reasoning_effort,
                        workspace_root=iso_ws,
                        manifest=workspace.manifest,
                        require_all_images=self.group_cfg.require_all_images,
                        allow_roi_recheck=self.group_cfg.allow_roi_recheck, max_roi_reads=self.group_cfg.max_roi_reads,
                    )
                    raw_payload = ev_report.raw_result_payload
                else:
                    res = next((e["result"] for e in reversed(events) if e.get("event") == "result"), None)
                    if res is None:
                        raise BackendError("cli_missing_result")
                    raw_payload = res.get("structured_output")
                    if raw_payload is None:
                        raw_payload = res.get("response")

                assert_no_secrets(raw_payload, context="group reply")
                stage = "response"
                last_raw = raw_payload
                parsed = (
                    json.loads(raw_payload, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
                    if isinstance(raw_payload, str)
                    else raw_payload
                )
                _write_json_overwrite(workspace.judge_results/f"response_attempt_{attempt:02d}.json",parsed)
                if self.group_cfg.repair_scores and ev_report is not None and self.runner is not None and self._custom_executor is None:
                    # Reject foreign fields or IDs before deriving another prompt from a reply.
                    from jsonschema import Draft7Validator
                    issue = next(Draft7Validator(workspace.schema).iter_errors(parsed), None)
                    if issue is not None:
                        raise ValueError(f"Malformed judge reply ({issue.validator})")
                    issues = score_issues(parsed)
                    if issues and len(issues) <= 4:
                        stage = "repair"
                        parsed, repair = self._repair(workspace, parsed, issues, ev_report, attempt, account)
                        stage = "repaired_response"
                val_report = validate_group_response(
                    parsed,
                    workspace.manifest,
                    require_evidence=self.group_cfg.require_evidence,
                    require_bbox=self.group_cfg.require_bbox,
                    allow_null_bbox=self.group_cfg.allow_null_bbox,
                    require_score_distribution=self.group_cfg.require_score_distribution,
                    require_overall_ranking=self.group_cfg.require_overall_ranking,
                    require_regional_rankings=self.group_cfg.require_regional_rankings,
                    allow_ties=self.group_cfg.allow_ties,
                    strict_anatomy_gate=self.group_cfg.strict_anatomy_gate,
                )
                stage = "compilation"
                compiled_scores = compile_expected_scores(
                    parsed,
                    score_mode=self.group_cfg.score_mode,
                    strict_anatomy_gate=self.group_cfg.strict_anatomy_gate,
                    protocol_version=protocol,
                )
                compiled_rankings = compile_group_rankings(parsed, workspace.manifest["read_order"])

                # Copy winning attempt events to canonical events.jsonl if retry succeeded.
                if events_path.exists():
                    shutil.copyfile(events_path, workspace.judge_results / "events.jsonl")

                metrics = {
                    "status": "ok",
                    "protocol_version": protocol,
                    "group_id": workspace.group_id,
                    "policy_version": workspace.policy_version,
                    "model": self.cfg.model,
                    "reasoning_effort": self.cfg.reasoning_effort,
                    "cli_version": cli_version,
                    "cli_sha256": cli_sha,
                    "cache_key": cache_key,
                    "cache_hit": False,
                    "attempts": attempt,
                    "attempt_history": attempt_history,
                    "sessions":sessions, "total_usage":total_usage,
                    "numeric_repairs":list(repair["issues"]) if repair else [],
                    "elapsed_s": elapsed_s,
                    "total_latency_s": round(time.perf_counter() - started, 3),
                    "session_sha256": ev_report.session_sha256 if ev_report else None,
                    "num_turns": ev_report.num_turns if ev_report else None,
                    "tool_call_count": ev_report.tool_call_count if ev_report else None,
                    "required_files_read_count": len(ev_report.required_files_read) if ev_report else None,
                    "required_files_expected_count": len(workspace.manifest["required_files"]),
                    "optional_files_read": list(ev_report.optional_files_read) if ev_report else [],
                    "usage": ev_report.usage if ev_report else None,
                    "validation_warnings": list(val_report.warnings),
                    "ranking_conflicts": list(val_report.ranking_conflicts),
                }
                if face_hand:
                    metrics["required_files_read"] = list(ev_report.required_files_read)
                _write_json_overwrite(workspace.judge_results / "response_raw.json", raw_payload)
                _write_json_overwrite(workspace.judge_results / "response_validated.json", parsed)
                _write_json_overwrite(workspace.judge_results / "metrics.json", metrics)
                self._put_cached(cache_key, {
                    "validated_response": parsed, "raw_response": raw_payload,
                    "session_sha256": ev_report.session_sha256 if ev_report else None,
                    "metrics": metrics,
                })
                return GroupEvaluationResult(
                    status="ok",
                    error=None,
                    cache_key=cache_key,
                    cache_hit=False,
                    attempts=attempt,
                    latency_s=time.perf_counter() - started,
                    model=self.cfg.model,
                    effort=self.cfg.reasoning_effort,
                    session_sha256=ev_report.session_sha256 if ev_report else None,
                    usage=total_usage or None,
                    raw_response=raw_payload,
                    validated_response=parsed,
                    compiled_scores=compiled_scores,
                    compiled_rankings=compiled_rankings,
                    event_report=ev_report,
                    validation_report=val_report,
                    metrics=metrics,
                )
            except (BackendError, ValueError, TypeError, KeyError, OverflowError, AttributeError) as exc:
                if not visual_finalized:
                    toks_err = int((exc.usage or {}).get("total_tokens", 0) or 0) if isinstance(exc, BackendError) else 0
                    code_err = exc.code if isinstance(exc, BackendError) else f"{type(exc).__name__}: {exc}"
                    self._finish_request(visual_req_id, status="failed", tokens=toks_err, error=code_err)
                    visual_finalized = True
                if stage == "visual" and isinstance(exc, BackendError):
                    account("visual", attempt, exc.usage, time.monotonic()-visual_started, error=exc.code)
                if not isinstance(exc, BackendError) and (stage in {"visual", "receipt", "compilation"} or "API key" in str(exc)):
                    raise
                # A verified but unusable score can be replaced. Transport, permissions,
                # session provenance, evaluator and integrity errors always stop the run.
                replaceable = ((stage in {"response", "repaired_response"} and isinstance(exc, ValueError))
                               or (stage == "repair" and isinstance(exc, BackendError)
                                   and exc.code in {"numeric_repair_timeout", "numeric_repair_invalid"}))
                last_error = exc.code if isinstance(exc, BackendError) else f"{type(exc).__name__}: {exc}"
                attempt_history.append({"attempt": attempt, "error": last_error})
                last_metrics = {  # Include failed sessions in the accounting.
                    "status": "invalid",
                    "failure_stage": stage,
                    "replaceable": replaceable,
                    "error": last_error,
                    "group_id": workspace.group_id,
                    "policy_version": workspace.policy_version,
                    "model": self.cfg.model,
                    "reasoning_effort": self.cfg.reasoning_effort,
                    "cache_key": cache_key,
                    "attempts": attempt,
                    "attempt_history": attempt_history,
                    "sessions":sessions, "total_usage":total_usage,
                    "total_latency_s": round(time.perf_counter() - started, 3),
                }

                _write_json_overwrite(workspace.judge_results/f"failure_attempt_{attempt:02d}.json",last_metrics)
                if stage in {"repair", "repaired_response"}:
                    break
                if isinstance(exc, BackendError) and not exc.retryable and not exc.code.startswith(
                        ("cli_missing_required_images", "cli_incomplete_session", "cli_invalid_response_payload")):
                    break
        # Preserve failed raw output and failure reason; never cache or pass into optimizer.
        _write_json_overwrite(workspace.judge_results / "response_raw.json", {
            "failed": True,
            "error": last_error,
            "raw_payload": last_raw,
        })
        _write_json_overwrite(workspace.judge_results / "metrics.json", last_metrics)
        return GroupEvaluationResult(
            status="invalid",
            error=last_error or "group_evaluation_failed",
            cache_key=cache_key,
            cache_hit=False,
            attempts=attempt,
            latency_s=time.perf_counter() - started,
            model=self.cfg.model,
            effort=self.cfg.reasoning_effort,
            session_sha256=None,
            usage=total_usage or None,
            raw_response=last_raw,
            validated_response=None,
            compiled_scores=None,
            compiled_rankings=None,
            event_report=None,
            validation_report=None,
            metrics=last_metrics,
        )
