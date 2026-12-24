#!/usr/bin/env python3
"""Unified, resumable V3 pure-visual offline evaluation runner for Gemini (B1, C1, D1, S2) and Glimmer (B2, C2, D2, S2).

Key V3 guarantees:
1. A1 (V2 C1 Gemini) and A2 (V2 C2 Glimmer) are reused from V2 archives — NEVER re-called.
2. Hard zero-leakage gate (`proto.audit_payload_leakage`) runs before EVERY single model invocation;
   any trace of editing prompt, target skeleton B, gesture tags, or original task ID aborts immediately.
3. Same-session severe review (D1/D2) executes inside the single Stage 1 session (`extra_review_sessions = 0`).
4. Supports `--dry-run` to inspect exact prompts, schemas, staged image lists, and leakage audit results
   with ZERO external API calls (required for Gate 1 review).
5. Supports both Stage 2 compact `3x3` and horizontal `1x9` boards, plus optional `--stage2-exclude-eliminated`
   to physically omit Stage 1 D1/D2 whole-body eliminated candidates from Stage 2 boards.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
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
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import v3_protocol as proto
import prepare_v3_dataset as prep

DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
AGY_PROXY = Path("/home/shangguanrz/.local/agy-proxy/bin/agy")
CODEX_GLIMMER = Path("/data/shangguanrz/tools/glimmer-20261222/glimmer_codex_local.sh")
GEMINI_MODEL = "gemini-helium-high"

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


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_stage1_payload(
    *,
    variant: str,
    model_family: str,
    tm_anon: Mapping[str, Any],
    cid: str,
    staged_descs: list[tuple[str, str]],
    extra_forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Build Stage 1 prompt + schema and strictly verify zero leakage."""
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
    return {
        "prompt": prompt,
        "prompt_sha256": _sha256_text(prompt),
        "schema": schema_obj,
        "image_descriptions": staged_descs,
        "leakage_audit_passed": True,
        "leakage_violations": [],
    }


def build_stage2_payload(
    *,
    model_family: str,
    anon_task_id: str,
    dimension: str,
    candidate_ids: Sequence[str],
    board_path_for_prompt: str,
    board_layout: str,
    extra_forbidden_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Build Stage 2 prompt + schema and strictly verify zero leakage."""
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
    return {
        "prompt": prompt,
        "prompt_sha256": _sha256_text(prompt),
        "schema": schema_obj,
        "board_path": board_path_for_prompt,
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
        # Stage images under strictly anonymized names so `-i` paths never leak anything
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
            "model": "glimmer-1.5-30B-Q8_0",
            "returncode": proc.returncode,
            "elapsed_s": elapsed_s,
            "usage": usage_total,
            "thread_id": thread_id,
            "attached_images": len(image_paths),
            "prompt_sha256": built_payload["prompt_sha256"],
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
) -> dict[str, Any]:
    if not dry_run and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok" and existing.get("parsed") is not None:
            return existing

    anon_tid = tm_anon["anon_task_id"]
    cand = tm_anon["candidates"][cid]
    file_list: list[tuple[str, str]] = [tuple(x) for x in cand["input_files"]]

    if dry_run:
        staged_descs = [(f"/tmp/v3-iso/ws/{k}.png", proto.IMAGE_DESC_MAP_V3.get(k, k)) for k, _ in file_list]
        built = build_stage1_payload(
            variant=variant,
            model_family=model_family,
            tm_anon=tm_anon,
            cid=cid,
            staged_descs=staged_descs,
            extra_forbidden_tokens=extra_forbidden_tokens,
        )
        record = {
            "arm": arm,
            "variant": variant,
            "model_family": model_family,
            "anon_task_id": anon_tid,
            "candidate_id": cid,
            "status": "dry_run_ok",
            "n_images": len(file_list),
            "sent_image_keys": [k for k, _ in file_list],
            "missing_regions": cand.get("missing_regions", {}),
            "leakage_audit_passed": built["leakage_audit_passed"],
            "extra_review_sessions": 0,
            "prompt_sha256": built["prompt_sha256"],
            "prompt_text": built["prompt"],
            "schema": built["schema"],
        }
        atomic_write_json(out_path, record)
        return record

    best_res = None
    for attempt in range(1, 5):
        if model_family == "gemini":
            wait_if_quota_paused()
            def _builder(staged_descs):
                return build_stage1_payload(
                    variant=variant,
                    model_family="gemini",
                    tm_anon=tm_anon,
                    cid=cid,
                    staged_descs=staged_descs,
                    extra_forbidden_tokens=extra_forbidden_tokens,
                )
            res = run_gemini_isolated(image_paths=file_list, payload_builder=_builder, timeout_s=360)
        else:
            descs = [(f"{k}.png", proto.IMAGE_DESC_MAP_V3.get(k, k)) for k, _ in file_list]
            built = build_stage1_payload(
                variant=variant,
                model_family="glimmer",
                tm_anon=tm_anon,
                cid=cid,
                staged_descs=descs,
                extra_forbidden_tokens=extra_forbidden_tokens,
            )
            res = run_glimmer_codex(image_paths=file_list, built_payload=built, timeout_s=480)

        parsed = res.get("parsed")
        if parsed is not None:
            valid, errs = proto.validate_stage1_response(
                parsed, variant=variant, anon_task_id=anon_tid, candidate_id=cid
            )
            res["protocol_valid"] = valid
            res["validation_errors"] = errs
            res["eligibility"] = proto.classify_candidate_eligibility(parsed, variant=variant)
            res["status"] = "ok"
            res["attempt"] = attempt
            best_res = res
            break

        q_wait = parse_quota_wait_seconds(res.get("stderr_tail", "")) if model_family == "gemini" else None
        if q_wait is not None:
            trigger_quota_pause(q_wait)
            wait_if_quota_paused()
            continue
        res["protocol_valid"] = False
        res["validation_errors"] = [res.get("parse_error") or "no_json_parsed"]
        res["status"] = "error"
        res["attempt"] = attempt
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
        **best_res,
    }
    atomic_write_json(out_path, record)
    print(
        f"[{arm}] {anon_tid} {cid}: status={record['status']} valid={record['protocol_valid']} "
        f"elig={(record.get('eligibility') or {}).get('status')} t={record.get('elapsed_s')}s "
        f"tok={(record.get('usage') or {}).get('total_tokens')} errs={record['validation_errors'][:2]}",
        flush=True,
    )
    return record


def execute_stage2_job(
    *,
    model_family: str,
    tm_anon: Mapping[str, Any],
    dim: str,
    board_layout: str,
    out_path: Path,
    extra_forbidden_tokens: Sequence[str],
    surviving_cids: Sequence[str] | None = None,
    dynamic_board_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not dry_run and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok" and existing.get("parsed") is not None:
            return existing

    anon_tid = tm_anon["anon_task_id"]
    all_cids = list(tm_anon["read_order"])
    cids = list(surviving_cids) if surviving_cids is not None else all_cids

    if surviving_cids is not None and len(cids) < 4:
        record = {
            "arm": f"S2_{board_layout}_{model_family}",
            "anon_task_id": anon_tid,
            "dimension": dim,
            "board_layout": board_layout,
            "candidate_ids": cids,
            "status": "skipped_insufficient_candidates",
            "protocol_valid": True,
            "validation_errors": [],
            "extra_review_sessions": 0,
            "parsed": None,
        }
        atomic_write_json(out_path, record)
        return record

    if surviving_cids is not None and set(cids) != set(all_cids) and dynamic_board_dir is not None:
        dynamic_board_dir.mkdir(parents=True, exist_ok=True)
        board_file = dynamic_board_dir / f"{dim.replace(':', '_')}_{board_layout}_surviving.png"
        prep.build_surviving_stage2_board(tm_anon, dim, cids, board_file, layout=board_layout)
        board_path = str(board_file)
    else:
        bkey = "stage2_boards_3x3" if board_layout == "3x3" else "stage2_boards_1x9"
        board_path = tm_anon[bkey][dim]["board_path"]

    arm_name = f"S2_{board_layout}_{model_family}"
    if dry_run:
        staged_name = f"/tmp/v3-iso/ws/stage2_{board_layout}.png" if model_family == "gemini" else f"stage2_{board_layout}.png"
        built = build_stage2_payload(
            model_family=model_family,
            anon_task_id=anon_tid,
            dimension=dim,
            candidate_ids=cids,
            board_path_for_prompt=staged_name,
            board_layout=board_layout,
            extra_forbidden_tokens=extra_forbidden_tokens,
        )
        record = {
            "arm": arm_name,
            "anon_task_id": anon_tid,
            "dimension": dim,
            "board_layout": board_layout,
            "candidate_ids": cids,
            "status": "dry_run_ok",
            "leakage_audit_passed": built["leakage_audit_passed"],
            "extra_review_sessions": 0,
            "prompt_sha256": built["prompt_sha256"],
            "prompt_text": built["prompt"],
            "schema": built["schema"],
        }
        atomic_write_json(out_path, record)
        return record

    best_res = None
    for attempt in range(1, 5):
        if model_family == "gemini":
            wait_if_quota_paused()
            def _builder(staged_descs):
                return build_stage2_payload(
                    model_family="gemini",
                    anon_task_id=anon_tid,
                    dimension=dim,
                    candidate_ids=cids,
                    board_path_for_prompt=staged_descs[0][0],
                    board_layout=board_layout,
                    extra_forbidden_tokens=extra_forbidden_tokens,
                )
            res = run_gemini_isolated(
                image_paths=[(f"stage2_{board_layout}", board_path)],
                payload_builder=_builder,
                timeout_s=240,
            )
        else:
            built = build_stage2_payload(
                model_family="glimmer",
                anon_task_id=anon_tid,
                dimension=dim,
                candidate_ids=cids,
                board_path_for_prompt=f"stage2_{board_layout}.png",
                board_layout=board_layout,
                extra_forbidden_tokens=extra_forbidden_tokens,
            )
            res = run_glimmer_codex(
                image_paths=[(f"stage2_{board_layout}", board_path)],
                built_payload=built,
                timeout_s=300,
            )

        parsed = res.get("parsed")
        if parsed is not None:
            valid, errs = proto.validate_stage2_response(
                parsed, anon_task_id=anon_tid, dimension=dim, candidate_ids=cids
            )
            res["protocol_valid"] = valid
            res["validation_errors"] = errs
            if valid:
                res["compiled"] = proto.compile_stage2_rank_rewards(parsed["rank_groups"], parsed["excluded"], cids)
            res["status"] = "ok"
            res["attempt"] = attempt
            best_res = res
            break

        q_wait = parse_quota_wait_seconds(res.get("stderr_tail", "")) if model_family == "gemini" else None
        if q_wait is not None:
            trigger_quota_pause(q_wait)
            wait_if_quota_paused()
            continue
        res["protocol_valid"] = False
        res["validation_errors"] = [res.get("parse_error") or "no_json_parsed"]
        res["status"] = "error"
        res["attempt"] = attempt
        best_res = res
        if attempt >= 2:
            break
        time.sleep(2)

    record = {
        "arm": arm_name,
        "anon_task_id": anon_tid,
        "dimension": dim,
        "board_layout": board_layout,
        "candidate_ids": cids,
        **best_res,
    }
    atomic_write_json(out_path, record)
    tiers = len((record.get("parsed") or {}).get("rank_groups") or [])
    print(
        f"[{arm_name}] {anon_tid} {dim}: status={record['status']} valid={record['protocol_valid']} "
        f"tiers={tiers} t={record.get('elapsed_s')}s tok={(record.get('usage') or {}).get('total_tokens')}",
        flush=True,
    )
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Run V3 pure-visual offline evaluation (or dry-run zero-leakage audit).")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--model", choices=["gemini", "glimmer"], required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--stages", nargs="+", default=["B", "C", "D", "S2_3x3", "S2_1x9"],
        help="Subset of: B, C, D, S2_3x3, S2_1x9",
    )
    ap.add_argument("--tasks", nargs="+", default=None, help="Optional subset of anonymized task IDs (e.g. Task_001)")
    ap.add_argument("--cids", nargs="+", default=None, help="Optional subset of candidate IDs (e.g. C01 C04)")
    ap.add_argument("--dry-run", action="store_true", help="Dump prompts/schemas & verify zero leakage without calling any model.")
    ap.add_argument("--stage2-exclude-eliminated", action="store_true",
                    help="Build surviving-only Stage 2 boards excluding candidates eliminated by D1/D2.")
    args = ap.parse_args()

    idx = json.loads((args.out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    priv_path = args.out_root / "private/task_anonymization_map.json"
    priv_map = json.loads(priv_path.read_text(encoding="utf-8"))["by_anon_id"] if priv_path.exists() else {}

    manifests = [json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8")) for t in idx["tasks"]]
    if args.tasks:
        manifests = [m for m in manifests if m["anon_task_id"] in set(args.tasks)]

    res_root = args.out_root / ("dry_run_audit" if args.dry_run else "results")
    workers = 1 if (args.model == "glimmer" or args.dry_run) else max(1, args.workers)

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
            arm_name = f"S2_{layout}_{args.model}"
            print(f"=== {'[DRY-RUN] ' if args.dry_run else ''}Running {arm_name} (layout={layout}) ===", flush=True)
            jobs = []
            for tm in manifests:
                anon_tid = tm["anon_task_id"]
                forb = _forbidden_for(anon_tid)
                surviving = None
                if args.stage2_exclude_eliminated and not args.dry_run:
                    d_arm = f"D{suffix}"
                    surviving = []
                    for cid in tm["read_order"]:
                        dp = res_root / d_arm / anon_tid / f"{cid}_run1.json"
                        if dp.exists():
                            drec = json.loads(dp.read_text(encoding="utf-8"))
                            elig = proto.classify_candidate_eligibility(drec.get("parsed"), variant="D")
                            if elig["participates"]:
                                surviving.append(cid)
                        else:
                            surviving.append(cid)
                for dim in proto.ALL_STAGE2_DIMS:
                    out_p = res_root / arm_name / anon_tid / f"{dim.replace(':', '_')}_run1.json"
                    jobs.append(lambda tm=tm, dim=dim, out_p=out_p, forb=forb, layout=layout, surviving=surviving: execute_stage2_job(
                        model_family=args.model, tm_anon=tm, dim=dim, board_layout=layout,
                        out_path=out_p, extra_forbidden_tokens=forb,
                        surviving_cids=surviving,
                        dynamic_board_dir=(res_root / "_surviving_boards" / tm["anon_task_id"]) if surviving is not None else None,
                        dry_run=args.dry_run,
                    ))
            _run_pool(jobs)
        else:
            raise ValueError(f"Unknown stage: {stg!r}")

    print(f"=== DONE model={args.model} stages={args.stages} dry_run={args.dry_run} ===", flush=True)


if __name__ == "__main__":
    main()
