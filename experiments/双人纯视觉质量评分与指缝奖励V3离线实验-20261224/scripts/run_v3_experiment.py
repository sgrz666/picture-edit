#!/usr/bin/env python3
"""Unified, signature-safe V3 offline evaluation runner for Gemini (B1, C1, D1, S2) and Glimmer (B2, C2, D2, S2).

P0 Safety Guarantees (verified in Gate 1 remediation):
1. 6-gate validity check (`evaluate_stage1_job_validity` / `evaluate_stage2_job_validity`):
   Requires returncode==0, complete image reads (0 tool errors), zero-leakage pass, JSON parse,
   strict JSON Schema match, and bidirectional consistency. Failures are saved as `status="invalid"`,
   `record_state="invalid"`, `eligibility.status="invalid_scorer"`, NEVER reused as valid.
2. Per-arm isolated Stage 2 ranking with MANDATORY eliminate-before-board filtering:
   - `S2_{layout}_{arm}` (e.g., `S2_3x3_B1`, `S2_3x3_C1`, `S2_3x3_D1`) uses ONLY the valid surviving
     candidates from that exact arm's Stage 1 results.
   - Missing Stage 1 results are NEVER defaulted to surviving.
   - D1/D2 physically omit eliminated, held_uncertain, invalid, and not_run candidates BEFORE creating
     the Stage 2 comparison board.
   - Fewer than 4 surviving candidates IMMEDIATELY skips Stage 2 (NEVER falls back to an older ranking).
3. Immutable evaluation signature (`eval_signature_sha256`):
   Covers model, protocol_version, arm, elimination_policy, prompt_sha256, schema_sha256, all input
   image SHA256s, ordered candidate_ids, and Stage 2 board layout + SHA256.
   - Resume reuses an existing file ONLY if its signature matches 100% AND it passes all 6 validity gates.
   - If an existing file has a DIFFERENT signature, writes to a fresh signature-isolated directory
     (`results_sig_<sig12>/...`) without overwriting or reusing stale records.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import v3_protocol as proto
import prepare_v3_dataset as prep

DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
AGY_PROXY = Path("/home/shangguanrz/.local/agy-proxy/bin/agy")
CODEX_GLIMMER = Path("/data/shangguanrz/tools/glimmer-20261222/glimmer_codex_local.sh")
GEMINI_MODEL = "gemini-helium-high"
GLIMMER_MODEL = "glimmer-1.5-30B-Q8_0"

DENIED_TOOLS = [
    "run_command", "write_file", "edit_file", "search_web", "invoke_subagent",
    "define_subagent", "manage_subagents", "run_workflow", "schedule", "swarm",
    "send_message", "manage_task", "ask_question", "browser_click_element",
    "browser_drag_pixel_to_pixel", "browser_get_dom", "browser_get_network_request",
    "browser_input", "browser_list_network_requests", "browser_mouse_down",
    "browser_mouse_up", "browser_move_mouse", "browser_press_key",
    "browser_refresh_page", "browser_resize_window", "browser_scroll", "browser_wait",
]

QUOTA_LOCK = threading.Lock()
QUOTA_UNTIL = 0.0


def parse_quota_wait_seconds(stderr_text: str) -> float | None:
    if "RESOURCE_EXHAUSTED" not in stderr_text and "quota reached" not in stderr_text.lower() and "429" not in stderr_text:
        return None
    m = re.search(r"Resets in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", stderr_text)
    if m and any(m.groups()):
        h = int(m.group(1) or 0)
        mi = int(m.group(2) or 0)
        s = int(m.group(3) or 0)
        return float(h * 3600 + mi * 60 + s + 60)
    return 900.0


def wait_if_quota_paused() -> None:
    while True:
        with QUOTA_LOCK:
            rem = QUOTA_UNTIL - time.monotonic()
        if rem <= 0:
            return
        time.sleep(min(60.0, rem))


def trigger_quota_pause(wait_s: float) -> None:
    global QUOTA_UNTIL
    with QUOTA_LOCK:
        target = time.monotonic() + wait_s
        if target > QUOTA_UNTIL:
            QUOTA_UNTIL = target
            print(f"[QUOTA] Quota reached; pausing Gemini workers for {int(wait_s)}s...", flush=True)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sanitized_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if re.search(r"API_KEY|PASSWORD|SECRET|ACCESS_TOKEN|CREDENTIAL", k, re.I):
            continue
        env[k] = v
    return env


def model_id_for_family(model_family: str) -> str:
    return GEMINI_MODEL if model_family == "gemini" else GLIMMER_MODEL


def elimination_policy_for_arm(arm: str) -> str:
    if arm.startswith("D"):
        return "v3_exclude_whole_body_eliminated_held_invalid_and_missing"
    return "v3_exclude_invalid_and_missing_only"


def resolve_resume_or_target_path(
    out_path: Path,
    *,
    eval_signature_sha256: str,
    validity_checker: Callable[[Mapping[str, Any]], tuple[bool, list[str]]],
    allow_reuse: bool = True,
) -> tuple[dict[str, Any] | None, Path]:
    """Check whether an existing record can be safely reused under P0-3 signature rules.

    Returns (reusable_record_or_None, target_write_path):
    - If `out_path` does not exist -> (None, out_path)
    - If `out_path` exists AND signature matches 100% AND passes validity_checker -> (existing, out_path)
    - If `out_path` exists AND signature matches 100% BUT failed validity -> archive invalid copy, re-run into out_path
    - If `out_path` exists AND signature DIFFERS -> NEVER reuse & NEVER overwrite; route to signature-isolated sibling dir!
    """
    if not out_path.exists():
        return None, out_path

    try:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception:
        existing = {}

    existing_sig = existing.get("eval_signature_sha256")
    if existing_sig == eval_signature_sha256:
        if allow_reuse:
            ok, _ = validity_checker(existing)
            if ok:
                return existing, out_path
        # Same signature, previously invalid -> archive failed attempt so history is preserved, then re-run
        arch = out_path.with_name(f"{out_path.stem}.invalid_{int(time.time())}.json")
        shutil.copy2(out_path, arch)
        return None, out_path

    # Signature mismatch! Route to fresh signature-isolated directory (never reuse, never clobber)
    sig12 = eval_signature_sha256[:12]
    # Insert sig suffix onto the arm directory (parent.parent)
    arm_dir = out_path.parent.parent
    task_dir_name = out_path.parent.name
    new_path = arm_dir.parent / f"{arm_dir.name}__sig_{sig12}" / task_dir_name / out_path.name
    if new_path.exists() and allow_reuse:
        try:
            ex2 = json.loads(new_path.read_text(encoding="utf-8"))
        except Exception:
            ex2 = {}
        if ex2.get("eval_signature_sha256") == eval_signature_sha256:
            ok2, _ = validity_checker(ex2)
            if ok2:
                return ex2, new_path
    return None, new_path


def determine_surviving_candidates_for_arm(
    *,
    res_root: Path,
    source_arm: str,
    variant: str,
    tm_anon: Mapping[str, Any],
) -> dict[str, Any]:
    """Inspect Stage 1 records for `source_arm` and determine surviving candidates strictly.

    NEVER treats missing (`not_run`) or `invalid` candidates as surviving!
    """
    anon_tid = tm_anon["anon_task_id"]
    all_cids = list(tm_anon["read_order"])
    surviving: list[str] = []
    excluded_reasons: dict[str, str] = {}
    per_cid_state: dict[str, str] = {}

    for cid in all_cids:
        p = res_root / source_arm / anon_tid / f"{cid}_run1.json"
        if not p.exists():
            excluded_reasons[cid] = "not_run_stage1_missing"
            per_cid_state[cid] = "not_run"
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        ok, errs = proto.evaluate_stage1_job_validity(
            rec, variant=variant, anon_task_id=anon_tid, candidate_id=cid, require_leakage_audit=True
        )
        if not ok:
            excluded_reasons[cid] = f"invalid_stage1:{';'.join(errs[:2])}"
            per_cid_state[cid] = "invalid"
            continue
        elig = proto.classify_candidate_eligibility(rec.get("parsed"), variant=variant, protocol_valid=True)
        if not elig["participates"]:
            excluded_reasons[cid] = f"{elig['status']}:{elig.get('reason', '')}"
            per_cid_state[cid] = elig["status"]
            continue
        surviving.append(cid)
        per_cid_state[cid] = "evaluated"

    return {
        "source_arm": source_arm,
        "variant": variant,
        "all_cids": all_cids,
        "surviving_cids": surviving,
        "excluded_before_stage2": excluded_reasons,
        "per_cid_state": per_cid_state,
    }


def build_stage1_payload(
    *,
    arm: str,
    variant: str,
    model_family: str,
    tm_anon: Mapping[str, Any],
    cid: str,
    file_list: Sequence[tuple[str, str]],
    staged_descs: list[tuple[str, str]],
    extra_forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Build Stage 1 prompt + schema + immutable signature and verify zero leakage."""
    anon_tid = tm_anon["anon_task_id"]
    cand = tm_anon["candidates"][cid]
    schema_obj = proto.build_stage1_schema(variant=variant, anon_task_id=anon_tid, candidate_id=cid)
    prompt = proto.build_stage1_prompt(
        variant=variant,
        anon_task_id=anon_tid,
        candidate_id=cid,
        person_mapping=tm_anon.get("person_mapping", []),
        image_descriptions=staged_descs,
        missing_regions=cand.get("missing_regions") or None,
        include_schema_text=(model_family == "glimmer"),
        schema_obj=schema_obj if model_family == "glimmer" else None,
        use_read_file=(model_family == "gemini"),
    )
    ok, violations = proto.audit_payload_leakage(
        stage="stage1",
        anon_task_id=anon_tid,
        prompt_text=prompt,
        schema_obj=schema_obj,
        image_items=staged_descs,
        extra_forbidden_tokens=extra_forbidden_tokens,
    )
    if not ok:
        raise RuntimeError(f"V3 zero-leakage gate FAILED for {anon_tid}/{cid} ({variant}): {violations}")

    img_shas = [(k, proto.sha256_file_if_exists(p)) for k, p in file_list]
    sig = proto.compute_eval_signature(
        stage="stage1",
        model=model_id_for_family(model_family),
        protocol_version=proto.schema_version_for_variant(variant),
        arm=arm,
        elimination_policy=elimination_policy_for_arm(arm),
        prompt_text=prompt,
        schema_obj=schema_obj,
        input_images_sha256=img_shas,
        candidate_ids_ordered=[cid],
        board_layout="none",
        board_sha256=None,
    )
    return {
        "prompt": prompt,
        "prompt_sha256": sig["prompt_sha256"],
        "schema": schema_obj,
        "schema_sha256": sig["schema_sha256"],
        "eval_signature": sig,
        "eval_signature_sha256": sig["eval_signature_sha256"],
        "image_descriptions": staged_descs,
        "leakage_audit_passed": True,
        "leakage_violations": [],
    }


def build_stage2_payload(
    *,
    arm_name: str,
    source_arm: str,
    model_family: str,
    anon_task_id: str,
    dimension: str,
    candidate_ids: Sequence[str],
    board_real_path: str | Path,
    board_path_for_prompt: str,
    board_layout: str,
    extra_forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Build Stage 2 prompt + schema + immutable signature and verify zero leakage."""
    schema_obj = proto.build_stage2_schema(
        anon_task_id=anon_task_id, dimension=dimension, candidate_ids=candidate_ids
    )
    prompt = proto.build_stage2_prompt(
        anon_task_id=anon_task_id,
        dimension=dimension,
        candidate_ids=candidate_ids,
        board_path=board_path_for_prompt,
        board_layout=board_layout,
        include_schema_text=(model_family == "glimmer"),
        schema_obj=schema_obj if model_family == "glimmer" else None,
        use_read_file=(model_family == "gemini"),
    )
    ok, violations = proto.audit_payload_leakage(
        stage="stage2",
        anon_task_id=anon_task_id,
        prompt_text=prompt,
        schema_obj=schema_obj,
        image_items=[(f"stage2_{board_layout}", board_path_for_prompt)],
        extra_forbidden_tokens=extra_forbidden_tokens,
    )
    if not ok:
        raise RuntimeError(f"V3 Stage 2 zero-leakage gate FAILED for {anon_task_id}/{dimension}: {violations}")

    b_sha = proto.sha256_file_if_exists(board_real_path)
    sig = proto.compute_eval_signature(
        stage="stage2",
        model=model_id_for_family(model_family),
        protocol_version="rl_reward_v3_stage2_rank",
        arm=arm_name,
        elimination_policy=elimination_policy_for_arm(source_arm),
        prompt_text=prompt,
        schema_obj=schema_obj,
        input_images_sha256=[(f"stage2_{board_layout}", b_sha)],
        candidate_ids_ordered=list(candidate_ids),
        board_layout=board_layout,
        board_sha256=b_sha,
    )
    return {
        "prompt": prompt,
        "prompt_sha256": sig["prompt_sha256"],
        "schema": schema_obj,
        "schema_sha256": sig["schema_sha256"],
        "eval_signature": sig,
        "eval_signature_sha256": sig["eval_signature_sha256"],
        "board_path": str(board_real_path),
        "board_sha256": b_sha,
        "board_layout": board_layout,
        "leakage_audit_passed": True,
        "leakage_violations": [],
    }


def run_gemini_isolated(
    *,
    image_paths: list[tuple[str, str]],
    payload_builder,
    timeout_s: int = 360,
) -> dict[str, Any]:
    """Run one completely isolated Gemini CLI session in a fresh temp directory."""
    iso_root = Path(tempfile.mkdtemp(prefix="v3-gem-", dir="/tmp")).resolve()
    ws = iso_root / "ws"
    ws.mkdir()
    try:
        staged_descs: list[tuple[str, str]] = []
        expected_paths: set[str] = set()
        for key, src_p in image_paths:
            dst = ws / f"{key}.png"
            shutil.copy2(src_p, dst)
            abs_p = dst.resolve().as_posix()
            staged_descs.append((abs_p, proto.IMAGE_DESC_MAP_V3.get(key, key)))
            expected_paths.add(abs_p)

        built = payload_builder(staged_descs)
        prompt = built["prompt"]
        schema_obj = built["schema"]

        schema_path = iso_root / "schema.json"
        schema_path.write_text(json.dumps(schema_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        ws_posix = ws.resolve().as_posix()
        settings = {
            "toolPermission": "request-review",
            "permissions": {
                "allow": [f"read_file({ws_posix}/**)", f"view_file({ws_posix}/**)"],
                "deny": DENIED_TOOLS,
            },
        }
        settings_path = iso_root / "settings.json"
        settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")

        args = [
            str(AGY_PROXY),
            "-p", prompt,
            "--model", GEMINI_MODEL,
            "--settings", str(settings_path),
            "--output-format", "stream-json",
            "--json-schema", str(schema_path),
            "--print-timeout", f"{timeout_s}s",
            "--disable-slash-commands",
            "--sandbox",
        ]
        t0 = time.monotonic()
        proc = subprocess.run(
            args, cwd=ws, env=sanitized_env(), stdin=subprocess.DEVNULL,
            capture_output=True, timeout=timeout_s + 30, check=False,
        )
        elapsed_s = round(time.monotonic() - t0, 3)

        events = []
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except ValueError:
                pass

        res_ev = next((e.get("result") for e in reversed(events) if e.get("event") == "result"), None)
        usage = (res_ev or {}).get("usage")
        read_files: set[str] = set()
        tool_errors = 0
        for e in events:
            step = e.get("step_update") or {}
            if step.get("step_type") == "tool":
                info = step.get("tool_info") or {}
                if info.get("error"):
                    tool_errors += 1
                params_s = json.dumps(info.get("parameters") or {}, ensure_ascii=False)
                for p in expected_paths:
                    if p in params_s or Path(p).name in params_s:
                        read_files.add(p)

        payload = None
        raw_text = ""
        if res_ev:
            if res_ev.get("structured_output") is not None:
                payload = res_ev["structured_output"]
                raw_text = json.dumps(payload, ensure_ascii=False)
            elif isinstance(res_ev.get("response"), str):
                raw_text = res_ev["response"]
                try:
                    payload = proto.extract_json_object(raw_text)
                except Exception:
                    payload = None

        return {
            "backend": "gemini_cli",
            "model": GEMINI_MODEL,
            "returncode": proc.returncode,
            "elapsed_s": elapsed_s,
            "usage": usage,
            "conversation_id": (res_ev or {}).get("conversation_id"),
            "status_raw": (res_ev or {}).get("status"),
            "num_turns": (res_ev or {}).get("num_turns"),
            "expected_images": len(expected_paths),
            "verified_read_images": len(read_files),
            "tool_errors": tool_errors,
            "prompt_sha256": built["prompt_sha256"],
            "schema_sha256": built["schema_sha256"],
            "prompt_text": prompt,
            "leakage_audit_passed": built["leakage_audit_passed"],
            "extra_review_sessions": 0,
            "raw_text": raw_text,
            "parsed": payload,
            "stderr_tail": proc.stderr.decode("utf-8", errors="replace")[-500:],
        }
    finally:
        shutil.rmtree(iso_root, ignore_errors=True)


def run_glimmer_codex(
    *,
    image_paths: list[tuple[str, str]],
    built_payload: Mapping[str, Any],
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Run one ephemeral Glimmer+Codex session with direct `-i` anonymized image attachments."""
    iso_root = Path(tempfile.mkdtemp(prefix="v3-glm-", dir="/tmp")).resolve()
    ws = iso_root / "ws"
    ws.mkdir()
    out_file = iso_root / "out.txt"
    try:
        args = ["bash", str(CODEX_GLIMMER), "--json", "-o", str(out_file)]
        for key, img_p in image_paths:
            dst = ws / f"{key}.png"
            shutil.copy2(img_p, dst)
            args += ["-i", str(dst)]
        args += ["--", built_payload["prompt"]]

        t0 = time.monotonic()
        proc = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True,
            timeout=timeout_s + 30, check=False,
        )
        elapsed_s = round(time.monotonic() - t0, 3)

        usage_total = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0}
        thread_id = None
        agent_texts = []
        for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "thread.started":
                thread_id = ev.get("thread_id")
            elif ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                u = ev["usage"]
                for k in usage_total:
                    usage_total[k] += int(u.get(k) or 0)
            elif ev.get("type") == "item.completed":
                it = ev.get("item") or {}
                if it.get("type") == "agent_message" and isinstance(it.get("text"), str):
                    agent_texts.append(it["text"])

        usage_total["total_tokens"] = usage_total["input_tokens"] + usage_total["output_tokens"]
        raw_text = out_file.read_text(encoding="utf-8", errors="replace").strip() if out_file.exists() else ""
        if not raw_text and agent_texts:
            raw_text = agent_texts[-1].strip()

        parsed = None
        parse_error = None
        if raw_text:
            try:
                parsed = proto.extract_json_object(raw_text)
            except Exception as exc:
                parse_error = repr(exc)

        return {
            "backend": "glimmer_codex_cli",
            "model": GLIMMER_MODEL,
            "returncode": proc.returncode,
            "elapsed_s": elapsed_s,
            "usage": usage_total,
            "thread_id": thread_id,
            "attached_images": len(image_paths),
            "prompt_sha256": built_payload["prompt_sha256"],
            "schema_sha256": built_payload["schema_sha256"],
            "prompt_text": built_payload["prompt"],
            "leakage_audit_passed": built_payload["leakage_audit_passed"],
            "extra_review_sessions": 0,
            "raw_text": raw_text,
            "parsed": parsed,
            "parse_error": parse_error,
            "stderr_tail": proc.stderr.decode("utf-8", errors="replace")[-500:],
        }
    finally:
        shutil.rmtree(iso_root, ignore_errors=True)


def execute_stage1_job(
    *,
    model_family: str,
    arm: str,
    variant: str,
    tm_anon: Mapping[str, Any],
    cid: str,
    out_path: Path,
    extra_forbidden_tokens: Sequence[str],
    dry_run: bool = False,
    runner_override: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    anon_tid = tm_anon["anon_task_id"]
    cand = tm_anon["candidates"][cid]
    file_list: list[tuple[str, str]] = [tuple(x) for x in cand["input_files"]]

    # Build canonical pre-call payload & immutable signature FIRST (before checking resume!)
    canonical_descs = [
        (f"/tmp/v3-iso/ws/{k}.png" if model_family == "gemini" else f"{k}.png", proto.IMAGE_DESC_MAP_V3.get(k, k))
        for k, _ in file_list
    ]
    canonical_built = build_stage1_payload(
        arm=arm, variant=variant, model_family=model_family,
        tm_anon=tm_anon, cid=cid, file_list=file_list,
        staged_descs=canonical_descs, extra_forbidden_tokens=extra_forbidden_tokens,
    )
    sig_sha = canonical_built["eval_signature_sha256"]

    if dry_run:
        record = {
            "arm": arm,
            "variant": variant,
            "model_family": model_family,
            "anon_task_id": anon_tid,
            "candidate_id": cid,
            "status": "dry_run_ok",
            "record_state": "dry_run",
            "n_images": len(file_list),
            "sent_image_keys": [k for k, _ in file_list],
            "missing_regions": cand.get("missing_regions", {}),
            "leakage_audit_passed": canonical_built["leakage_audit_passed"],
            "extra_review_sessions": 0,
            "eval_signature_sha256": sig_sha,
            "eval_signature": canonical_built["eval_signature"],
            "prompt_sha256": canonical_built["prompt_sha256"],
            "schema_sha256": canonical_built["schema_sha256"],
            "prompt_text": canonical_built["prompt"],
            "schema": canonical_built["schema"],
        }
        atomic_write_json(out_path, record)
        return record

    reused, target_path = resolve_resume_or_target_path(
        out_path,
        eval_signature_sha256=sig_sha,
        validity_checker=lambda rec: proto.evaluate_stage1_job_validity(
            rec, variant=variant, anon_task_id=anon_tid, candidate_id=cid, require_leakage_audit=True
        ),
    )
    if reused is not None:
        return reused

    best_res = None
    for attempt in range(1, 5):
        if runner_override is not None:
            res = runner_override(file_list=file_list, built_payload=canonical_built)
        elif model_family == "gemini":
            wait_if_quota_paused()
            def _builder(staged_descs):
                return build_stage1_payload(
                    arm=arm, variant=variant, model_family="gemini",
                    tm_anon=tm_anon, cid=cid, file_list=file_list,
                    staged_descs=staged_descs, extra_forbidden_tokens=extra_forbidden_tokens,
                )
            res = run_gemini_isolated(image_paths=file_list, payload_builder=_builder, timeout_s=360)
        else:
            res = run_glimmer_codex(image_paths=file_list, built_payload=canonical_built, timeout_s=480)

        res.setdefault("n_images", len(file_list))
        res.setdefault("leakage_audit_passed", True)
        valid, errs = proto.evaluate_stage1_job_validity(
            res, variant=variant, anon_task_id=anon_tid, candidate_id=cid, require_leakage_audit=True
        )
        res["protocol_valid"] = valid
        res["validation_errors"] = errs
        res["attempt"] = attempt

        if valid:
            res["status"] = "ok"
            res["record_state"] = "evaluated"
            res["eligibility"] = proto.classify_candidate_eligibility(
                res.get("parsed"), variant=variant, protocol_valid=True
            )
            if res["eligibility"]["eliminated"]:
                res["record_state"] = "eliminated"
            elif res["eligibility"]["held_uncertain"]:
                res["record_state"] = "hold_uncertain"
            best_res = res
            break

        q_wait = parse_quota_wait_seconds(res.get("stderr_tail", "")) if model_family == "gemini" else None
        if q_wait is not None:
            trigger_quota_pause(q_wait)
            wait_if_quota_paused()
            continue

        # Invalid scorer / transport / read / schema / logic failure -> NEVER mark status="ok"!
        res["status"] = "invalid"
        res["record_state"] = "invalid"
        res["eligibility"] = proto.classify_candidate_eligibility(
            res.get("parsed"), variant=variant, protocol_valid=False
        )
        best_res = res
        if attempt >= 2:
            break
        time.sleep(2)

    record = {
        "arm": arm,
        "variant": variant,
        "anon_task_id": anon_tid,
        "candidate_id": cid,
        "n_images": len(file_list),
        "sent_image_keys": [k for k, _ in file_list],
        "eval_signature_sha256": sig_sha,
        "eval_signature": canonical_built["eval_signature"],
        **best_res,
    }
    atomic_write_json(target_path, record)
    print(
        f"[{arm}] {anon_tid} {cid}: status={record['status']} state={record['record_state']} "
        f"valid={record['protocol_valid']} elig={(record.get('eligibility') or {}).get('status')} "
        f"errs={record['validation_errors'][:2]}",
        flush=True,
    )
    return record


def execute_stage2_job(
    *,
    model_family: str,
    source_arm: str,
    tm_anon: Mapping[str, Any],
    dim: str,
    board_layout: str,
    out_path: Path,
    extra_forbidden_tokens: Sequence[str],
    surviving_cids: Sequence[str],
    excluded_before_stage2: Mapping[str, str],
    dynamic_board_dir: Path,
    dry_run: bool = False,
    runner_override: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute Stage 2 ranking STRICTLY on `surviving_cids` with immutable signature checks.

    - Checks `len(surviving_cids) < 4` FIRST before inspecting any cached file!
    - Always builds a surviving-only board when `surviving_cids != read_order` (physically omitting
      eliminated / held / invalid / missing candidates BEFORE showing images to the model).
    """
    anon_tid = tm_anon["anon_task_id"]
    all_cids = list(tm_anon["read_order"])
    cids = list(surviving_cids)
    arm_name = f"S2_{board_layout}_{source_arm}"

    # P0-3: Check minimum candidate count FIRST before touching any historical file!
    if len(cids) < 4:
        skip_sig = proto.compute_eval_signature(
            stage="stage2_skipped",
            model=model_id_for_family(model_family),
            protocol_version="rl_reward_v3_stage2_rank",
            arm=arm_name,
            elimination_policy=elimination_policy_for_arm(source_arm),
            prompt_text=f"SKIPPED:{anon_tid}:{dim}:{cids}",
            schema_obj={"skipped": True, "n_surviving": len(cids)},
            input_images_sha256=[],
            candidate_ids_ordered=cids,
            board_layout=board_layout,
            board_sha256=None,
        )
        _, target_path = resolve_resume_or_target_path(
            out_path,
            eval_signature_sha256=skip_sig["eval_signature_sha256"],
            validity_checker=lambda rec: (rec.get("status") == "skipped_insufficient_candidates", []),
            allow_reuse=False,
        )
        record = {
            "arm": arm_name,
            "source_arm": source_arm,
            "anon_task_id": anon_tid,
            "dimension": dim,
            "board_layout": board_layout,
            "candidate_ids": cids,
            "excluded_before_stage2": dict(excluded_before_stage2),
            "status": "skipped_insufficient_candidates",
            "record_state": "skipped_insufficient_candidates",
            "protocol_valid": True,
            "validation_errors": [],
            "extra_review_sessions": 0,
            "eval_signature_sha256": skip_sig["eval_signature_sha256"],
            "eval_signature": skip_sig,
            "board_path": None,
            "board_sha256": None,
            "parsed": None,
        }
        atomic_write_json(target_path, record)
        return record

    # Physically construct surviving-only board whenever any candidate was excluded!
    if cids != all_cids:
        dynamic_board_dir.mkdir(parents=True, exist_ok=True)
        cid_tag = "_".join(cids)
        board_file = dynamic_board_dir / f"{dim.replace(':', '_')}_{board_layout}_{cid_tag}.png"
        bmeta = prep.build_surviving_stage2_board(tm_anon, dim, cids, board_file, layout=board_layout)
        board_path = bmeta["path"]
        is_filtered_board = True
    else:
        bkey = "stage2_boards_3x3" if board_layout == "3x3" else "stage2_boards_1x9"
        board_path = tm_anon[bkey][dim]["board_path"]
        is_filtered_board = False

    canonical_prompt_board = f"/tmp/v3-iso/ws/stage2_{board_layout}.png" if model_family == "gemini" else f"stage2_{board_layout}.png"
    canonical_built = build_stage2_payload(
        arm_name=arm_name, source_arm=source_arm, model_family=model_family,
        anon_task_id=anon_tid, dimension=dim, candidate_ids=cids,
        board_real_path=board_path, board_path_for_prompt=canonical_prompt_board,
        board_layout=board_layout, extra_forbidden_tokens=extra_forbidden_tokens,
    )
    sig_sha = canonical_built["eval_signature_sha256"]

    if dry_run:
        record = {
            "arm": arm_name,
            "source_arm": source_arm,
            "anon_task_id": anon_tid,
            "dimension": dim,
            "board_layout": board_layout,
            "board_path": str(board_path),
            "board_sha256": canonical_built["board_sha256"],
            "is_filtered_board": is_filtered_board,
            "candidate_ids": cids,
            "excluded_before_stage2": dict(excluded_before_stage2),
            "status": "dry_run_ok",
            "record_state": "dry_run",
            "leakage_audit_passed": canonical_built["leakage_audit_passed"],
            "extra_review_sessions": 0,
            "eval_signature_sha256": sig_sha,
            "eval_signature": canonical_built["eval_signature"],
            "prompt_sha256": canonical_built["prompt_sha256"],
            "schema_sha256": canonical_built["schema_sha256"],
            "prompt_text": canonical_built["prompt"],
            "schema": canonical_built["schema"],
        }
        atomic_write_json(out_path, record)
        return record

    reused, target_path = resolve_resume_or_target_path(
        out_path,
        eval_signature_sha256=sig_sha,
        validity_checker=lambda rec: proto.evaluate_stage2_job_validity(
            rec, anon_task_id=anon_tid, dimension=dim, candidate_ids=cids, require_leakage_audit=True
        ),
    )
    if reused is not None:
        return reused

    best_res = None
    for attempt in range(1, 5):
        if runner_override is not None:
            res = runner_override(board_path=board_path, built_payload=canonical_built)
        elif model_family == "gemini":
            wait_if_quota_paused()
            def _builder(staged_descs):
                return build_stage2_payload(
                    arm_name=arm_name, source_arm=source_arm, model_family="gemini",
                    anon_task_id=anon_tid, dimension=dim, candidate_ids=cids,
                    board_real_path=board_path, board_path_for_prompt=staged_descs[0][0],
                    board_layout=board_layout, extra_forbidden_tokens=extra_forbidden_tokens,
                )
            res = run_gemini_isolated(
                image_paths=[(f"stage2_{board_layout}", str(board_path))],
                payload_builder=_builder, timeout_s=240,
            )
        else:
            res = run_glimmer_codex(
                image_paths=[(f"stage2_{board_layout}", str(board_path))],
                built_payload=canonical_built, timeout_s=300,
            )

        res.setdefault("n_images", 1)
        res.setdefault("leakage_audit_passed", True)
        valid, errs = proto.evaluate_stage2_job_validity(
            res, anon_task_id=anon_tid, dimension=dim, candidate_ids=cids, require_leakage_audit=True
        )
        res["protocol_valid"] = valid
        res["validation_errors"] = errs
        res["attempt"] = attempt

        if valid:
            res["compiled"] = proto.compile_stage2_rank_rewards(
                res["parsed"]["rank_groups"], res["parsed"]["excluded"], cids
            )
            res["status"] = "ok"
            res["record_state"] = "evaluated"
            best_res = res
            break

        q_wait = parse_quota_wait_seconds(res.get("stderr_tail", "")) if model_family == "gemini" else None
        if q_wait is not None:
            trigger_quota_pause(q_wait)
            wait_if_quota_paused()
            continue
        res["status"] = "invalid"
        res["record_state"] = "invalid"
        best_res = res
        if attempt >= 2:
            break
        time.sleep(2)

    record = {
        "arm": arm_name,
        "source_arm": source_arm,
        "anon_task_id": anon_tid,
        "dimension": dim,
        "board_layout": board_layout,
        "board_path": str(board_path),
        "board_sha256": canonical_built["board_sha256"],
        "is_filtered_board": is_filtered_board,
        "candidate_ids": cids,
        "excluded_before_stage2": dict(excluded_before_stage2),
        "eval_signature_sha256": sig_sha,
        "eval_signature": canonical_built["eval_signature"],
        **best_res,
    }
    atomic_write_json(target_path, record)
    print(
        f"[{arm_name}] {anon_tid} {dim}: status={record['status']} valid={record['protocol_valid']} "
        f"n_cids={len(cids)} filtered={is_filtered_board}",
        flush=True,
    )
    return record


def _parse_simulated_eliminations(items: Sequence[str] | None) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for item in items or []:
        if ":" not in item:
            continue
        tid, cstr = item.split(":", 1)
        out[tid.strip()] = {c.strip() for c in cstr.split(",") if c.strip()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run V3 pure-visual offline evaluation (with mandatory per-arm Stage 2 isolation & signature checks).")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--model", choices=["gemini", "glimmer"], required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--stages", nargs="+", default=["B", "C", "D", "S2_3x3", "S2_1x9"],
        help="Subset of: B, C, D, S2_3x3, S2_1x9",
    )
    ap.add_argument(
        "--stage2-variants", nargs="+", default=["B", "C", "D"],
        help="Which Stage 1 variants to build isolated Stage 2 rankings for (default: B C D).",
    )
    ap.add_argument("--tasks", nargs="+", default=None, help="Optional subset of anonymized task IDs (e.g. Task_001)")
    ap.add_argument("--cids", nargs="+", default=None, help="Optional subset of candidate IDs (e.g. C01 C04)")
    ap.add_argument("--dry-run", action="store_true", help="Dump prompts/schemas/signatures & verify zero leakage without calling any model.")
    ap.add_argument(
        "--dry-run-simulate-eliminated", nargs="*", default=None,
        help="Dry-run only: simulate eliminated candidates for D arm, e.g. Task_001:C02,C05",
    )
    args = ap.parse_args()

    idx = json.loads((args.out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    priv_path = args.out_root / "private/task_anonymization_map.json"
    priv_map = json.loads(priv_path.read_text(encoding="utf-8"))["by_anon_id"] if priv_path.exists() else {}

    manifests = [json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8")) for t in idx["tasks"]]
    if args.tasks:
        manifests = [m for m in manifests if m["anon_task_id"] in set(args.tasks)]

    res_root = args.out_root / ("dry_run_audit" if args.dry_run else "results")
    workers = 1 if (args.model == "glimmer" or args.dry_run) else max(1, args.workers)
    sim_elim = _parse_simulated_eliminations(args.dry_run_simulate_eliminated)

    def _forbidden_for(anon_tid: str) -> list[str]:
        p = priv_map.get(anon_tid) or {}
        return proto.extract_prompt_forbidden_fragments(
            original_task_id=p.get("orig_task_id"),
            original_prompt=p.get("original_prompt"),
            gesture_tags=p.get("gesture_tags"),
        )

    def _run_pool(callables):
        if workers == 1:
            for fn in callables:
                fn()
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(fn) for fn in callables]
                for fut in as_completed(futs):
                    fut.result()

    suffix = "1" if args.model == "gemini" else "2"
    for stg in args.stages:
        if stg in ("B", "C", "D"):
            arm = f"{stg}{suffix}"
            print(f"=== {'[DRY-RUN] ' if args.dry_run else ''}Running {arm} (variant={stg}, model={args.model}) ===", flush=True)
            jobs = []
            for tm in manifests:
                forb = _forbidden_for(tm["anon_task_id"])
                for cid in tm["read_order"]:
                    if args.cids and cid not in set(args.cids):
                        continue
                    out_p = res_root / arm / tm["anon_task_id"] / f"{cid}_run1.json"
                    jobs.append(lambda tm=tm, cid=cid, out_p=out_p, forb=forb, arm=arm, stg=stg: execute_stage1_job(
                        model_family=args.model, arm=arm, variant=stg, tm_anon=tm, cid=cid,
                        out_path=out_p, extra_forbidden_tokens=forb, dry_run=args.dry_run,
                    ))
            _run_pool(jobs)
        elif stg in ("S2_3x3", "S2_1x9"):
            layout = "3x3" if stg == "S2_3x3" else "1x9"
            for var in args.stage2_variants:
                source_arm = f"{var}{suffix}"
                arm_name = f"S2_{layout}_{source_arm}"
                print(f"=== {'[DRY-RUN] ' if args.dry_run else ''}Running {arm_name} (isolated per-arm Stage 2) ===", flush=True)
                jobs = []
                for tm in manifests:
                    anon_tid = tm["anon_task_id"]
                    forb = _forbidden_for(anon_tid)
                    if args.dry_run:
                        excl_set = sim_elim.get(anon_tid, set()) if var == "D" else set()
                        surv = [c for c in tm["read_order"] if c not in excl_set]
                        excl_map = {c: "dry_run_simulated_whole_body_eliminated" for c in tm["read_order"] if c in excl_set}
                    else:
                        det = determine_surviving_candidates_for_arm(
                            res_root=res_root, source_arm=source_arm, variant=var, tm_anon=tm
                        )
                        surv = det["surviving_cids"]
                        excl_map = det["excluded_before_stage2"]

                    for dim in proto.ALL_STAGE2_DIMS:
                        out_p = res_root / arm_name / anon_tid / f"{dim.replace(':', '_')}_run1.json"
                        board_dir = res_root / "_filtered_boards" / arm_name / anon_tid
                        jobs.append(lambda tm=tm, dim=dim, out_p=out_p, forb=forb, layout=layout, source_arm=source_arm, surv=surv, excl_map=excl_map, board_dir=board_dir: execute_stage2_job(
                            model_family=args.model, source_arm=source_arm, tm_anon=tm, dim=dim,
                            board_layout=layout, out_path=out_p, extra_forbidden_tokens=forb,
                            surviving_cids=surv, excluded_before_stage2=excl_map,
                            dynamic_board_dir=board_dir, dry_run=args.dry_run,
                        ))
                _run_pool(jobs)
        else:
            raise ValueError(f"Unknown stage: {stg!r}")

    print(f"=== DONE model={args.model} stages={args.stages} dry_run={args.dry_run} ===", flush=True)


if __name__ == "__main__":
    main()
