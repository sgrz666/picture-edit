"""Serial isolated AC4 runner (Arms A & C, Q2-Q4 Pilot supplement, ZERO image deletion/movement)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

from ac4_common import (
    AC4_ARM_LABELS,
    DEFAULT_WORKSPACE_STORE,
    DENIED_TOOLS,
    EXPECTED_CLI_SHA256,
    EXPECTED_CLI_VERSION,
    GLOBAL_SEED,
    MODEL_ID,
    PARENT_EXP_ROOT,
    RUN_ROOT,
    assert_no_secrets,
    materialize_immutable_image,
    sha256_file,
    sha256_json,
    sha256_text,
    write_json,
)
from ac4_prompts import build_ac4_prompt
from ac4_validator import validate_ac4_events


def sanitized_env() -> dict[str, str]:
    """Strip all API keys, secrets, tokens, and credentials from child process env."""
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        if re.search(r"API_KEY|PASSWORD|SECRET|ACCESS_TOKEN|CREDENTIAL|HF_TOKEN", k, re.I):
            continue
        env[k] = v
    return env


def resolve_agy_cli() -> dict[str, str]:
    exe = shutil.which("agy")
    if not exe:
        raise RuntimeError("agy executable not found on PATH")
    exe_path = Path(exe).resolve()
    ver_proc = subprocess.run(
        [str(exe_path), "--version"],
        env=sanitized_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=True,
    )
    return {
        "executable_name": exe_path.name,
        "executable_path": str(exe_path),
        "version": ver_proc.stdout.strip(),
        "sha256": sha256_file(exe_path),
    }


def capture_agy_usage(exe_path: str) -> dict[str, Any]:
    proc = subprocess.run(
        [exe_path, "usage"],
        env=sanitized_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    rows = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if parts:
            rows.append(parts)
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "returncode": proc.returncode,
        "parsed_rows": rows,
        "raw_stdout": proc.stdout.strip(),
    }


def build_task_settings(allowed_abs_posix_paths: list[str]) -> dict[str, Any]:
    allow_rules: list[str] = []
    for p in allowed_abs_posix_paths:
        allow_rules.append(f"read_file({p})")
        allow_rules.append(f"view_file({p})")
    return {
        "toolPermission": "request-review",
        "permissions": {
            "allow": allow_rules,
            "deny": list(DENIED_TOOLS),
        },
    }


def _opaque_token(run_signature: str, anon_id: str, question_id: str, arm: str) -> str:
    return sha256_text(f"{GLOBAL_SEED}|ac4_ws_token|{run_signature}|{anon_id}|{question_id}|{arm}")[:10]


def stage_persistent_workspace(
    *,
    ws_parent_dir: Path,
    canonical_root: Path,
    run_signature: str,
    anon_id: str,
    question_id: str,
    arm: str,
    asset_meta: dict[str, Any],
    prompts_entry: dict[str, str],
) -> dict[str, Any]:
    """Materialize an immutable, persistent, isolated workspace (NEVER deletes or moves any image)."""
    image_source = "q3_overlay_image" if question_id == "q3" else "image"
    src_subdir = "q3_overlay" if question_id == "q3" else "orig"
    src_prefix = f"{anon_id}_q3ov" if question_id == "q3" else f"{anon_id}_orig"
    src_dir = canonical_root / anon_id / src_subdir
    src_meta = asset_meta[image_source]

    token = _opaque_token(run_signature, anon_id, question_id, arm)
    # The recovery profile keeps the per-task token only once. Long repeated
    # directory/file tokens caused the model to omit part of the absolute path.
    compact = asset_meta.get("path_profile") == "compact-v1"
    task_dir = (ws_parent_dir / (token if compact else f"t_{token}")).resolve()
    ws_dir = task_dir if compact else task_dir / "ws"
    if task_dir.parent != ws_parent_dir.resolve() or ws_dir.resolve() != ws_dir:
        raise ValueError("Task directory escaped its isolated parent")
    ws_dir.mkdir(parents=True, exist_ok=True)

    stem = "img" if compact else f"v_{token}"
    full_rel = f"{stem}_full.png"
    dst_full = ws_dir / full_rel
    materialize_immutable_image(src_dir / f"{src_prefix}_full.png", dst_full, src_meta["full_png_sha256"])

    file_hashes: dict[str, str] = {full_rel: src_meta["full_png_sha256"]}
    allowed_window_files: dict[str, int] = {}
    window_abs_paths: dict[int, str] = {}

    if arm == "C":
        for wid in range(1, 10):
            w_rel = f"{stem}_w{wid}.png"
            dst_w = ws_dir / w_rel
            exp_sha = src_meta["window_sha256"][str(wid)]
            materialize_immutable_image(src_dir / f"{src_prefix}_w{wid}.png", dst_w, exp_sha)
            file_hashes[w_rel] = exp_sha
            allowed_window_files[w_rel] = wid
            window_abs_paths[wid] = dst_w.as_posix()

    allowed_abs_paths = [dst_full.as_posix()] + [window_abs_paths[w] for w in sorted(window_abs_paths.keys())]
    settings = build_task_settings(allowed_abs_paths)
    settings_path = task_dir.with_suffix(".json") if compact else task_dir / "settings.json"
    if compact and settings_path.exists():
        if settings_path.is_symlink() or json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Isolated read permissions changed")
    else:
        write_json(settings_path, settings)

    prompt_text = build_ac4_prompt(
        arm=arm,
        system_prompt=prompts_entry["system_prompt"],
        question_prompt=prompts_entry[f"{question_id}_prompt"],
        full_image_path=dst_full.as_posix(),
        window_paths=window_abs_paths if arm == "C" else None,
    )
    if compact:
        boundary = "\n[Question]\n"
        instruction, sep, question = prompt_text.rpartition(boundary)
        if not sep or question != prompts_entry[f"{question_id}_prompt"]:
            raise ValueError("Cannot identify the official question boundary")
        prompt_text = (instruction.rstrip() + "\nFor every read_file call, copy the listed absolute Path "
                       "exactly, including all directories. Never shorten or reconstruct it.\n"
                       + sep + question)
    assert_no_secrets(prompt_text, context=f"prompt_{anon_id}_{question_id}_{arm}")

    return {
        "task_dir": task_dir,
        "ws_dir": ws_dir,
        "settings_path": settings_path,
        "settings": settings,
        "image_source": image_source,
        "source_image_raw_sha256": src_meta["raw_sha256"],
        "full_rel": full_rel,
        "full_png_sha256": src_meta["full_png_sha256"],
        "allowed_window_files": allowed_window_files,
        "file_hashes": file_hashes,
        "prompt_text": prompt_text,
        "prompt_sha256": sha256_text(prompt_text),
    }


def verify_workspace_unchanged(ws_dir: Path, expected_hashes: dict[str, str]) -> None:
    actual_files = sorted(p.relative_to(ws_dir).as_posix() for p in ws_dir.rglob("*") if p.is_file())
    if actual_files != sorted(expected_hashes.keys()):
        raise RuntimeError(f"Workspace file set mutated during CLI run: {actual_files}")
    for rel, exp_sha in expected_hashes.items():
        if sha256_file(ws_dir / rel) != exp_sha:
            raise RuntimeError(f"Workspace file modified during CLI run: {rel}")


def is_quota_or_transient_error(returncode: int, stderr_text: str, events: list[dict[str, Any]]) -> str | None:
    low = (stderr_text or "").lower()
    if any(w in low for w in ("quota", "rate limit", "resource_exhausted", "429", "limit reached")):
        return "quota_exhausted"
    if returncode != 0 and not any(e.get("event") == "result" for e in events):
        if any(w in low for w in ("timeout", "timed out", "connection", "unavailable", "eof", "503", "502")):
            return "transient_network_error"
    return None


def parse_stream_json(stdout_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError("Non-object JSON line in stream-json output")
        events.append(obj)
    return events


def export_preflight_eight_samples(
    *,
    run_dir: Path,
    ws_store: Path,
    split_manifest: dict[str, Any],
    pilot_prompts: dict[str, Any],
    run_signature: str,
) -> dict[str, Any]:
    """Generate 8 complete desensitized A/C prompt + permission samples (Q1-Q4) WITHOUT deleting any image."""
    sample_anon = split_manifest["pilot_16_anon_ids"][0]
    asset_meta = split_manifest["pilot_assets"][sample_anon]
    prompts_entry = pilot_prompts[sample_anon]
    preflight_ws_parent = ws_store / "r20261226_s1" / "preflight"
    canonical_root = ws_store / "canonical_assets"

    samples: dict[str, Any] = {
        "sample_anon_id": sample_anon,
        "workspace_policy": "persistent_immutable_no_delete",
        "questions": {},
    }
    for q in ("q1", "q2", "q3", "q4"):
        q_block: dict[str, Any] = {}
        for arm in ("A", "C"):
            staged = stage_persistent_workspace(
                ws_parent_dir=preflight_ws_parent,
                canonical_root=canonical_root,
                run_signature=f"preflight_{run_signature}",
                anon_id=sample_anon,
                question_id=q,
                arm=arm,
                asset_meta=asset_meta,
                prompts_entry=prompts_entry,
            )
            ws_posix = staged["ws_dir"].as_posix()
            prompt_sanitized = staged["prompt_text"].replace(ws_posix, "<ISOLATED_WORKSPACE>")
            settings_sanitized = json.loads(
                json.dumps(staged["settings"], ensure_ascii=False).replace(ws_posix, "<ISOLATED_WORKSPACE>")
            )
            q_block[arm] = {
                "arm_label": AC4_ARM_LABELS[arm],
                "question_id": q,
                "image_source": staged["image_source"],
                "full_png_sha256": staged["full_png_sha256"],
                "workspace_files": sorted(staged["file_hashes"].keys()),
                "prompt_template_sha256": sha256_text(prompt_sanitized),
                "prompt_sanitized": prompt_sanitized,
                "settings_sanitized": settings_sanitized,
            }
        # Verify Q3 uses overlay and differs from Q1/Q2/Q4 original image SHA256.
        samples["questions"][q] = q_block

    assert samples["questions"]["q3"]["A"]["full_png_sha256"] != samples["questions"]["q1"]["A"]["full_png_sha256"]
    assert samples["questions"]["q2"]["A"]["full_png_sha256"] == samples["questions"]["q1"]["A"]["full_png_sha256"]
    assert samples["questions"]["q4"]["A"]["full_png_sha256"] == samples["questions"]["q1"]["A"]["full_png_sha256"]

    out_path = run_dir / "report" / "ac4_preflight_samples.json"
    write_json(out_path, samples)
    return samples


def build_merged_pilot_predictions(run_dir: Path) -> int:
    """Merge 32 read-only reused Q1 records + 96 new Q2-Q4 records into pilot_ac4_merged_predictions.jsonl."""
    reused_idx = json.loads((run_dir / "output" / "pilot_q1_reused_index.json").read_text(encoding="utf-8"))
    old_preds_raw = [
        json.loads(line)
        for line in (PARENT_EXP_ROOT / "output" / "pilot_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reused_lookup = {(r["anon_id"], r["arm"]): r for r in reused_idx["records"]}
    reused_q1: list[dict[str, Any]] = []
    for r in old_preds_raw:
        if r["question_id"] == "q1" and r["arm"] in ("A", "C"):
            idx_e = reused_lookup[(r["anon_id"], r["arm"])]
            reused_q1.append({
                **r,
                "arm_label": AC4_ARM_LABELS[r["arm"]],
                "source": "reused_pilot_q1",
                "image_source": "image",
                "source_event_log_relpath": idx_e["source_event_log_relpath"],
                "source_event_log_sha256": idx_e["source_event_log_sha256"],
            })
    assert len(reused_q1) == 32

    new_pred_path = run_dir / "output" / "pilot_ac4_new_predictions.jsonl"
    new_recs = (
        [json.loads(l) for l in new_pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if new_pred_path.exists()
        else []
    )
    merged = reused_q1 + new_recs
    merged_path = run_dir / "output" / "pilot_ac4_merged_predictions.jsonl"
    with merged_path.open("w", encoding="utf-8") as mf:
        for rec in merged:
            assert_no_secrets(rec, context="merged_prediction")
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(merged)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage 1 AC4 Pilot Q2-Q4 supplement (96 agy sessions).")
    parser.add_argument("--run-dir", type=Path, default=RUN_ROOT)
    parser.add_argument("--workspace-store", type=Path, default=DEFAULT_WORKSPACE_STORE)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-tasks", type=int, default=96, help="Stage 1 cap: exactly 96 new Q2-Q4 sessions.")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    ws_store = args.workspace_store.resolve()
    data_dir = run_dir / "data"
    out_dir = run_dir / "output"
    events_dir = run_dir / "logs" / "events"
    out_dir.mkdir(parents=True, exist_ok=True)
    events_dir.mkdir(parents=True, exist_ok=True)

    split_manifest = json.loads((data_dir / "ac4_split_manifest_public.json").read_text(encoding="utf-8"))
    pilot_prompts = json.loads((data_dir / "ac4_pilot_prompts_public.json").read_text(encoding="utf-8"))
    schedule_doc = json.loads((data_dir / "ac4_pilot_schedule_public.json").read_text(encoding="utf-8"))
    reused_idx = json.loads((out_dir / "pilot_q1_reused_index.json").read_text(encoding="utf-8"))

    # Compute code signature across AC4 scripts so config drift is always caught.
    scripts_dir = run_dir / "scripts"
    code_hashes = {
        p.name: sha256_file(p)
        for p in sorted(scripts_dir.glob("*.py"))
    }
    run_signature = "ac4_stage1_pilot_20261226"

    preflight = export_preflight_eight_samples(
        run_dir=run_dir,
        ws_store=ws_store,
        split_manifest=split_manifest,
        pilot_prompts=pilot_prompts,
        run_signature=run_signature,
    )
    if args.preflight_only:
        print("Exported 8 preflight A/C samples (Q1-Q4) with zero image deletions.")
        return

    cli_info = resolve_agy_cli()
    if cli_info["version"] != EXPECTED_CLI_VERSION or cli_info["sha256"] != EXPECTED_CLI_SHA256:
        raise RuntimeError(
            f"CLI drift detected! expected {EXPECTED_CLI_VERSION} ({EXPECTED_CLI_SHA256}), "
            f"got {cli_info['version']} ({cli_info['sha256']}). Pausing per spec."
        )

    template_hashes = {
        q: {arm: preflight["questions"][q][arm]["prompt_template_sha256"] for arm in ("A", "C")}
        for q in ("q1", "q2", "q3", "q4")
    }
    config_payload = {
        "run_signature": run_signature,
        "stage": "stage1_pilot_16_q234_supplement",
        "seed": GLOBAL_SEED,
        "dataset_repo": split_manifest["dataset_repo"],
        "frozen_revision": split_manifest["frozen_revision"],
        "model": MODEL_ID,
        "reasoning_tier": "high",
        "cloud_backend_internal_version": "not_exposed_by_agy_cli",
        "cli_version": cli_info["version"],
        "cli_sha256": cli_info["sha256"],
        "prompt_template_sha256": template_hashes,
        "code_sha256": code_hashes,
        "timeout_seconds": args.timeout,
        "cli_flags": [
            "--model", MODEL_ID,
            "--output-format", "stream-json",
            "--disable-slash-commands",
            "--sandbox",
            "--settings", "<per_task_settings.json>",
            "--print-timeout", f"{args.timeout}s",
        ],
    }
    config_sha256 = sha256_json(config_payload)
    config_payload["config_sha256"] = config_sha256

    new_pred_path = out_dir / "pilot_ac4_new_predictions.jsonl"
    run_meta_path = out_dir / "pilot_ac4_run_metadata.json"

    # Track ALL prior sessions (32 reused Q1 + any completed new Q2-Q4) to guarantee 100% session uniqueness.
    seen_sessions: set[str] = {r["session_sha256"] for r in reused_idx["records"]}
    completed_keys: set[tuple[str, str, str, str]] = set()
    existing_meta: dict[str, Any] | None = None

    if new_pred_path.exists():
        if not args.resume:
            raise FileExistsError(f"{new_pred_path} already exists. Pass --resume to continue pending tasks.")
        if run_meta_path.exists():
            existing_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
            if existing_meta.get("config_sha256") != config_sha256:
                raise RuntimeError("Config drift detected on --resume! Refuse to mix incompatible runs.")
        for line in new_pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            completed_keys.add((rec["run_signature"], rec["anon_id"], rec["question_id"], rec["arm"]))
            if rec.get("session_sha256"):
                seen_sessions.add(rec["session_sha256"])

    tasks = schedule_doc["tasks"]
    assert len(tasks) == 96

    usage_before = capture_agy_usage(cli_info["executable_path"])
    batch_t0 = time.monotonic()

    run_meta = existing_meta or {
        **config_payload,
        "batch_started_utc": datetime.now(timezone.utc).isoformat(),
        "usage_snapshots": [],
        "status": "RUNNING",
        "pause_reason": None,
        "reused_q1_count": 32,
        "new_tasks_total": len(tasks),
        "new_tasks_completed": len(completed_keys),
        "interrupted_count": 0,
    }
    run_meta["usage_snapshots"].append({"phase": "before_batch", **usage_before})
    write_json(run_meta_path, run_meta)

    ws_parent = ws_store / "r20261226_s1" / "runs"
    canonical_root = ws_store / "canonical_assets"
    executed_this_call = 0
    pause_reason: str | None = None

    try:
        for task in tasks:
            seq_idx = task["execution_seq"]
            aid = task["anon_id"]
            qid = task["question_id"]
            arm = task["arm"]
            unique_key = (run_signature, aid, qid, arm)
            if unique_key in completed_keys:
                continue
            if executed_this_call >= args.max_tasks:
                pause_reason = f"reached_max_tasks_cap:{args.max_tasks}"
                break

            run_id = f"ac4_p1_{seq_idx:02d}_{aid}_{qid}_{arm}"
            staged = stage_persistent_workspace(
                ws_parent_dir=ws_parent,
                canonical_root=canonical_root,
                run_signature=run_signature,
                anon_id=aid,
                question_id=qid,
                arm=arm,
                asset_meta=split_manifest["pilot_assets"][aid],
                prompts_entry=pilot_prompts[aid],
            )

            t0 = time.monotonic()
            cmd = [
                cli_info["executable_path"],
                "-p", staged["prompt_text"],
                "--model", MODEL_ID,
                "--output-format", "stream-json",
                "--disable-slash-commands",
                "--sandbox",
                "--settings", str(staged["settings_path"]),
                "--print-timeout", f"{args.timeout}s",
            ]
            proc = subprocess.run(
                cmd,
                cwd=staged["ws_dir"],
                env=sanitized_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=args.timeout + 30,
                check=False,
            )
            wall_s = round(time.monotonic() - t0, 3)
            # NEVER delete or move workspace images — verify immutability in place!
            verify_workspace_unchanged(staged["ws_dir"], staged["file_hashes"])

            try:
                raw_events = parse_stream_json(proc.stdout)
            except ValueError:
                raw_events = []

            quota_err = is_quota_or_transient_error(proc.returncode, proc.stderr, raw_events)
            if quota_err is not None:
                run_meta["interrupted_count"] = int(run_meta.get("interrupted_count", 0)) + 1
                pause_reason = f"{quota_err}_at_{run_id}_rc_{proc.returncode}"
                print(f"[PAUSE] {pause_reason} (task left pending for --resume)", flush=True)
                break

            outcome = validate_ac4_events(
                raw_events,
                arm=arm,
                question_id=qid,
                expected_model=MODEL_ID,
                workspace_root=staged["ws_dir"],
                full_filename=staged["full_rel"],
                allowed_window_files=staged["allowed_window_files"],
                prior_session_sha256s=seen_sessions,
            )

            ev_log_path = events_dir / f"{run_id}.jsonl"
            with ev_log_path.open("w", encoding="utf-8") as ef:
                for ev_rec in outcome.desensitized_events:
                    assert_no_secrets(ev_rec, context=ev_log_path.name)
                    ef.write(json.dumps(ev_rec, ensure_ascii=False) + "\n")

            if outcome.conversation_id_sha256:
                seen_sessions.add(outcome.conversation_id_sha256)

            record = {
                "run_id": run_id,
                "run_signature": run_signature,
                "source": "ac4_pilot_stage1",
                "execution_seq": seq_idx,
                "anon_id": aid,
                "question_id": qid,
                "arm": arm,
                "arm_label": AC4_ARM_LABELS[arm],
                "image_source": staged["image_source"],
                "source_image_sha256": staged["source_image_raw_sha256"],
                "full_png_sha256": staged["full_png_sha256"],
                "session_sha256": outcome.conversation_id_sha256,
                "model": outcome.model or MODEL_ID,
                "cli_version": cli_info["version"],
                "cli_sha256": cli_info["sha256"],
                "config_sha256": config_sha256,
                "prompt_sha256": staged["prompt_sha256"],
                "read_events": outcome.read_events,
                "observed_windows": outcome.observed_windows,
                "sequential_verified": outcome.sequential_verified,
                "final_answer": outcome.final_answer,
                "chosen_reason": outcome.chosen_reason,
                "option_analysis": outcome.option_analysis,
                "is_valid": outcome.is_valid,
                "failure_reason": outcome.failure_reason,
                "parse_error": outcome.parse_error,
                "duration_seconds": outcome.duration_seconds if outcome.duration_seconds is not None else wall_s,
                "wall_seconds": wall_s,
                "usage": outcome.usage,
                "event_log_relpath": f"logs/events/{run_id}.jsonl",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            assert_no_secrets(record, context=run_id)
            with new_pred_path.open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(record, ensure_ascii=False) + "\n")
                pf.flush()

            completed_keys.add(unique_key)
            executed_this_call += 1

            print(
                f"[{len(completed_keys):02d}/96] {run_id} | img={staged['image_source']} | "
                f"ans={record['final_answer']} | valid={record['is_valid']} | seq={record['sequential_verified']} | "
                f"wins={record['observed_windows']} | wall={wall_s:.2f}s | fail={record['failure_reason']}",
                flush=True,
            )

            if outcome.security_violation:
                pause_reason = f"SECURITY_VIOLATION:{run_id}:{outcome.failure_reason}"
                print(f"[HALT] {pause_reason}", file=sys.stderr, flush=True)
                break
            if outcome.pause_batch:
                pause_reason = f"PROTOCOL_PAUSE:{run_id}:{outcome.failure_reason}"
                print(f"[PAUSE] {pause_reason}", file=sys.stderr, flush=True)
                break
    finally:
        usage_after = capture_agy_usage(cli_info["executable_path"])
        run_meta["usage_snapshots"].append({"phase": "after_batch", **usage_after})
        run_meta["new_tasks_completed"] = len(completed_keys)
        run_meta["last_invocation_wall_seconds"] = round(time.monotonic() - batch_t0, 3)
        run_meta["batch_finished_utc"] = datetime.now(timezone.utc).isoformat()
        run_meta["pause_reason"] = pause_reason
        if pause_reason is None and len(completed_keys) == len(tasks):
            run_meta["status"] = "COMPLETED"
        elif pause_reason and pause_reason.startswith("SECURITY_VIOLATION"):
            run_meta["status"] = "HALTED_SECURITY"
        else:
            run_meta["status"] = "PAUSED"
        write_json(run_meta_path, run_meta)
        merged_count = build_merged_pilot_predictions(run_dir)
        print(f"Merged predictions updated: {merged_count} total records.")

    if pause_reason:
        sys.exit(2)


if __name__ == "__main__":
    main()
