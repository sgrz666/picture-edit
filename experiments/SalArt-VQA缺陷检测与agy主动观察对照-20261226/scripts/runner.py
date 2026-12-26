"""Serial isolated Pilot runner using agy subscription CLI only (zero paid API keys)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from common import (
    ARM_LABELS,
    DENIED_TOOLS,
    EXPECTED_CLI_VERSION,
    EXPERIMENT_ROOT,
    GLOBAL_SEED,
    MODEL_ID,
    assert_no_secrets,
    sha256_file,
    sha256_json,
    sha256_text,
    write_json,
)
from prompts import build_prompt
from validator import validate_session_events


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
    version = ver_proc.stdout.strip()
    return {
        "executable_name": exe_path.name,
        "executable_path": str(exe_path),
        "version": version,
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


def _random_token(anon_id: str, arm: str, seed: int = GLOBAL_SEED) -> str:
    """Deterministic opaque token for workspace filenames (carries zero class/arm info)."""
    return sha256_text(f"{seed}|ws_token|{anon_id}|{arm}")[:10]


def stage_isolated_workspace(
    *,
    anon_id: str,
    arm: str,
    pilot_item: dict[str, Any],
    source_image_dir: Path,
    system_prompt: str,
    q1_prompt: str,
) -> dict[str, Any]:
    """Create a fresh isolated temp workspace outside the git repo with randomly named files."""
    iso_root = Path(tempfile.mkdtemp(prefix="vqa_iso_")).resolve()
    ws_dir = iso_root / "ws"
    ws_dir.mkdir(parents=True, exist_ok=True)

    token = _random_token(anon_id, arm)
    full_rel = f"img_{token}_full.png"
    src_full = source_image_dir / f"{anon_id}_full.png"
    dst_full = ws_dir / full_rel
    shutil.copy2(src_full, dst_full)

    file_hashes: dict[str, str] = {full_rel: sha256_file(dst_full)}
    if file_hashes[full_rel] != pilot_item["full_png_sha256"]:
        raise RuntimeError(f"Full PNG digest mismatch for {anon_id}")

    allowed_window_files: dict[str, int] = {}
    window_abs_paths: dict[int, str] = {}

    fixed_windows = list(pilot_item["arm_b_fixed_windows"])
    if arm == "B":
        target_windows = fixed_windows
    elif arm == "C":
        target_windows = list(range(1, 10))
    else:
        target_windows = []

    for wid in target_windows:
        w_rel = f"img_{token}_w{wid}.png"
        src_w = source_image_dir / f"{anon_id}_w{wid}.png"
        dst_w = ws_dir / w_rel
        shutil.copy2(src_w, dst_w)
        h = sha256_file(dst_w)
        if h != pilot_item["window_sha256"][str(wid)]:
            raise RuntimeError(f"Window {wid} PNG digest mismatch for {anon_id}")
        file_hashes[w_rel] = h
        allowed_window_files[w_rel] = wid
        window_abs_paths[wid] = dst_w.as_posix()

    allowed_abs_paths = [dst_full.as_posix()] + [window_abs_paths[w] for w in target_windows]
    settings = build_task_settings(allowed_abs_paths)
    settings_path = iso_root / "settings.json"
    write_json(settings_path, settings)

    prompt_text = build_prompt(
        arm=arm,
        system_prompt=system_prompt,
        question_prompt=q1_prompt,
        full_image_path=dst_full.as_posix(),
        window_paths=window_abs_paths if target_windows else None,
        fixed_windows=fixed_windows if arm == "B" else None,
    )
    assert_no_secrets(prompt_text, context="task_prompt")

    # Anti-leakage guard: verify prompt & workspace filenames never mention class/arm/row_id/dataset.
    for forbidden in ("SalArt", "salart_", "clean_reference", "paired_generated", "artifact_type", "Arm A", "Arm B", "Arm C", "只看整图", "固定选区", "自主选区"):
        if forbidden.lower() in prompt_text.lower():
            raise RuntimeError(f"Prompt leakage detected: {forbidden!r}")

    return {
        "iso_root": iso_root,
        "ws_dir": ws_dir,
        "settings_path": settings_path,
        "settings": settings,
        "full_rel": full_rel,
        "allowed_window_files": allowed_window_files,
        "file_hashes": file_hashes,
        "prompt_text": prompt_text,
        "prompt_sha256": sha256_text(prompt_text),
        "fixed_windows": fixed_windows if arm == "B" else None,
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


def export_pre_pilot_samples(exp_dir: Path, public_manifest: dict[str, Any]) -> dict[str, Any]:
    """Generate sanitized pre-pilot review artifacts: sample workspace layouts, full 3-arm prompts, and permission config."""
    first_item = public_manifest["pilot"][0]
    anon_id = first_item["anon_id"]
    src_dir = exp_dir / "data" / "pilot_images" / anon_id
    sys_p = public_manifest["official_q1_system_prompt"]
    q1_p = public_manifest["official_q1_prompt"]

    samples: dict[str, Any] = {"sample_anon_id": anon_id, "arms": {}}
    for arm in ("A", "B", "C"):
        staged = stage_isolated_workspace(
            anon_id=anon_id,
            arm=arm,
            pilot_item=first_item,
            source_image_dir=src_dir,
            system_prompt=sys_p,
            q1_prompt=q1_p,
        )
        ws_posix = staged["ws_dir"].as_posix()
        try:
            prompt_sanitized = staged["prompt_text"].replace(ws_posix, "<ISOLATED_WORKSPACE>")
            settings_sanitized = json.loads(
                json.dumps(staged["settings"], ensure_ascii=False).replace(ws_posix, "<ISOLATED_WORKSPACE>")
            )
            samples["arms"][arm] = {
                "arm_label": ARM_LABELS[arm],
                "workspace_files": sorted(staged["file_hashes"].keys()),
                "prompt_template_sha256": sha256_text(prompt_sanitized),
                "prompt_sanitized": prompt_sanitized,
                "settings_sanitized": settings_sanitized,
            }
        finally:
            shutil.rmtree(staged["iso_root"], ignore_errors=True)

    out_path = exp_dir / "report" / "pre_pilot_review_samples.json"
    write_json(out_path, samples)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute SalArt-VQA 16-image 3-arm Pilot via agy CLI.")
    parser.add_argument("--exp-dir", type=Path, default=EXPERIMENT_ROOT)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-tasks", type=int, default=48, help="Safety cap; Pilot has exactly 48 tasks.")
    parser.add_argument("--dry-run-samples-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume pending tasks without rerunning answered tasks.")
    args = parser.parse_args()

    exp_dir = args.exp_dir.resolve()
    manifest_path = exp_dir / "data" / "split_manifest_public.json"
    public_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Always refresh sanitized pre-pilot review samples.
    pre_samples = export_pre_pilot_samples(exp_dir, public_manifest)
    if args.dry_run_samples_only:
        print("Exported pre-pilot review samples only (no agy invocations).")
        return

    cli_info = resolve_agy_cli()
    if cli_info["version"] != EXPECTED_CLI_VERSION:
        raise RuntimeError(
            f"CLI version drift detected: expected {EXPECTED_CLI_VERSION}, got {cli_info['version']}. Pausing per spec."
        )

    # Freeze batch configuration metadata.
    prompt_hashes = {arm: pre_samples["arms"][arm]["prompt_template_sha256"] for arm in ("A", "B", "C")}
    config_payload = {
        "stage": "pilot",
        "seed": GLOBAL_SEED,
        "dataset_repo": public_manifest["dataset_repo"],
        "frozen_revision": public_manifest["frozen_revision"],
        "model": MODEL_ID,
        "reasoning_tier": "high",
        "cli_version": cli_info["version"],
        "cli_sha256": cli_info["sha256"],
        "official_q1_system_prompt_sha256": public_manifest["official_q1_system_prompt_sha256"],
        "official_q1_prompt_sha256": public_manifest["official_q1_prompt_sha256"],
        "arm_prompt_template_sha256": prompt_hashes,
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

    out_dir = exp_dir / "output"
    events_dir = exp_dir / "logs" / "events"
    out_dir.mkdir(parents=True, exist_ok=True)
    events_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "pilot_predictions.jsonl"
    run_meta_path = out_dir / "pilot_run_metadata.json"

    completed_keys: set[tuple[str, str]] = set()
    existing_meta: dict[str, Any] | None = None
    if pred_path.exists():
        if not args.resume:
            raise FileExistsError(f"{pred_path} already exists. Pass --resume to continue pending tasks safely.")
        if run_meta_path.exists():
            existing_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
            if existing_meta.get("config_sha256") != config_sha256:
                raise RuntimeError(
                    "Frozen config_sha256 mismatch on --resume! Refuse to mix different CLI/prompt/model versions."
                )
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            completed_keys.add((rec["anon_id"], rec["arm"]))

    # Build the exact 48-task serial schedule: 16 images in manifest order, 3 arms adjacently in randomized order.
    schedule: list[tuple[int, dict[str, Any], str]] = []
    run_seq = 0
    for item in public_manifest["pilot"]:
        for arm in item["arm_execution_order"]:
            run_seq += 1
            schedule.append((run_seq, item, arm))
    assert len(schedule) == 48

    usage_before = capture_agy_usage(cli_info["executable_path"])
    batch_started_utc = datetime.now(timezone.utc).isoformat()
    batch_t0 = time.monotonic()

    run_meta = existing_meta or {
        **config_payload,
        "batch_started_utc": batch_started_utc,
        "usage_snapshots": [],
        "status": "RUNNING",
        "pause_reason": None,
        "tasks_total": len(schedule),
        "tasks_completed": len(completed_keys),
    }
    run_meta["usage_snapshots"].append({"phase": "before_batch", **usage_before})
    write_json(run_meta_path, run_meta)

    sys_p = public_manifest["official_q1_system_prompt"]
    q1_p = public_manifest["official_q1_prompt"]
    executed_this_invocation = 0
    pause_reason: str | None = None

    try:
        for seq_idx, item, arm in schedule:
            anon_id = item["anon_id"]
            if (anon_id, arm) in completed_keys:
                continue
            if executed_this_invocation >= args.max_tasks:
                pause_reason = f"reached_max_tasks_cap:{args.max_tasks}"
                break

            run_id = f"pilot_{seq_idx:02d}_{anon_id}_{arm}"
            src_dir = exp_dir / "data" / "pilot_images" / anon_id
            staged = stage_isolated_workspace(
                anon_id=anon_id,
                arm=arm,
                pilot_item=item,
                source_image_dir=src_dir,
                system_prompt=sys_p,
                q1_prompt=q1_p,
            )

            t0 = time.monotonic()
            try:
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
                verify_workspace_unchanged(staged["ws_dir"], staged["file_hashes"])

                try:
                    raw_events = parse_stream_json(proc.stdout)
                except ValueError:
                    raw_events = []

                quota_err = is_quota_or_transient_error(proc.returncode, proc.stderr, raw_events)
                if quota_err is not None:
                    pause_reason = f"{quota_err}_at_{run_id}_rc_{proc.returncode}"
                    print(f"[PAUSE] {pause_reason}", flush=True)
                    break

                outcome = validate_session_events(
                    raw_events,
                    arm=arm,
                    question_id="q1",
                    expected_model=MODEL_ID,
                    workspace_root=staged["ws_dir"],
                    full_filename=staged["full_rel"],
                    allowed_window_files=staged["allowed_window_files"],
                    expected_fixed_windows=staged["fixed_windows"],
                )
            finally:
                shutil.rmtree(staged["iso_root"], ignore_errors=True)

            # Save desensitized event log for this run.
            ev_log_path = events_dir / f"{run_id}.jsonl"
            with ev_log_path.open("w", encoding="utf-8") as ef:
                for ev_rec in outcome.desensitized_events:
                    assert_no_secrets(ev_rec, context=ev_log_path.name)
                    ef.write(json.dumps(ev_rec, ensure_ascii=False) + "\n")

            record = {
                "run_id": run_id,
                "execution_seq": seq_idx,
                "anon_id": anon_id,
                "question_id": "q1",
                "arm": arm,
                "arm_label": ARM_LABELS[arm],
                "session_sha256": outcome.conversation_id_sha256,
                "model": outcome.model or MODEL_ID,
                "cli_version": cli_info["version"],
                "cli_sha256": cli_info["sha256"],
                "config_sha256": config_sha256,
                "prompt_sha256": staged["prompt_sha256"],
                "expected_fixed_windows": staged["fixed_windows"],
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
            with pred_path.open("a", encoding="utf-8") as pf:
                pf.write(json.dumps(record, ensure_ascii=False) + "\n")
                pf.flush()

            completed_keys.add((anon_id, arm))
            executed_this_invocation += 1

            print(
                f"[{len(completed_keys):02d}/48] {run_id} | ans={record['final_answer']} | "
                f"valid={record['is_valid']} | seq={record['sequential_verified']} | "
                f"wins={record['observed_windows']} | dur={record['duration_seconds']:.2f}s | "
                f"fail={record['failure_reason']}",
                flush=True,
            )

            # Strict stop rules from spec Sections 4 & 6.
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
        run_meta["tasks_completed"] = len(completed_keys)
        run_meta["last_invocation_wall_seconds"] = round(time.monotonic() - batch_t0, 3)
        run_meta["batch_finished_utc"] = datetime.now(timezone.utc).isoformat()
        run_meta["pause_reason"] = pause_reason
        if pause_reason is None and len(completed_keys) == len(schedule):
            run_meta["status"] = "COMPLETED"
        elif pause_reason and pause_reason.startswith("SECURITY_VIOLATION"):
            run_meta["status"] = "HALTED_SECURITY"
        else:
            run_meta["status"] = "PAUSED"
        write_json(run_meta_path, run_meta)

    if pause_reason:
        sys.exit(2)


if __name__ == "__main__":
    main()
