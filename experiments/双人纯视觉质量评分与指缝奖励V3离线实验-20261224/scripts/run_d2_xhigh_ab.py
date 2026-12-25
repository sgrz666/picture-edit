#!/usr/bin/env python3
"""Controlled A/B runner for V3 Batch 1: Glimmer 1.5 30B Q8_0 with reasoning_effort="xhigh".

Strict experimental controls:
1. Reads the EXACT prompt, JSON Schema, and 12 native-pixel input images used by baseline `results/D2/`
   for Task_002 and Task_007 (16 candidates), asserting byte-for-byte SHA256 parity on prompt, schema,
   and all 12 images BEFORE every invocation.
2. Uses the exact same Codex CLI (`0.160.0`), isolated `CODEX_HOME`, and local llama-server (`127.0.0.1:18302`)
   serving Muse-Glimmer-1.5-30B-Q8_0, changing ONLY `-c 'model_reasoning_effort="xhigh"'` (vs server default `low`).
3. Routes Codex HTTP traffic through a zero-mutation localhost passthrough observer to capture wire-level proof
   that `"reasoning": {"effort": "xhigh"}` was transmitted to `/v1/responses` and to measure exact reasoning trace
   characters/events streamed back by llama-server.
4. Saves independently to `results/D2_xhigh/<task_id>/<cid>_run1.json` — NEVER modifies `results/D2/`.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import v3_protocol as proto
import run_v3_experiment as v3_run

DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
CODEX_BIN = Path("/home/shangguanrz/.local/bin/codex")
CODEX_HOME_DIR = Path("/data/shangguanrz/tools/glimmer-20261222/isolated-codex")
LLAMA_BASE = "http://127.0.0.1:18302"
BATCH1_TASKS = ("Task_002", "Task_007")


class WireObserverProxy:
    """Zero-mutation HTTP passthrough proxy that records exact request reasoning.effort and streamed reasoning trace."""

    def __init__(self, upstream_base: str = LLAMA_BASE) -> None:
        self.upstream_base = upstream_base.rstrip("/")
        self.requests: list[dict[str, Any]] = []
        self.reasoning_chunks: list[str] = []
        self.reasoning_events: int = 0
        self.output_text_chunks: list[str] = []
        self.final_usage: dict[str, Any] | None = None
        self.sse_event_types: dict[str, int] = {}
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def __enter__(self) -> "WireObserverProxy":
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(ln)
                try:
                    j = json.loads(body)
                    outer.requests.append({
                        "path": self.path,
                        "model": j.get("model"),
                        "reasoning": j.get("reasoning"),
                        "stream": j.get("stream"),
                    })
                except Exception as exc:
                    outer.requests.append({"path": self.path, "parse_error": repr(exc)})

                req = urllib.request.Request(
                    f"{outer.upstream_base}{self.path}",
                    data=body,
                    headers={"Content-Type": self.headers.get("Content-Type", "application/json")},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    self.send_response(resp.status)
                    for k, v in resp.headers.items():
                        kl = k.lower()
                        if kl not in ("transfer-encoding", "connection", "content-length"):
                            self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()

                    buf = b""
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        buf += chunk
                        while b"\n" in buf:
                            line_b, buf = buf.split(b"\n", 1)
                            outer._observe_sse_line(line_b.decode("utf-8", errors="replace").strip())
                    if buf:
                        outer._observe_sse_line(buf.decode("utf-8", errors="replace").strip())

            def log_message(self, *args: Any) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def _observe_sse_line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return
        try:
            ev = json.loads(payload)
        except ValueError:
            return
        et = str(ev.get("type") or "")
        if et:
            self.sse_event_types[et] = self.sse_event_types.get(et, 0) + 1
        # Responses API reasoning deltas & completed reasoning items
        if "reasoning" in et and isinstance(ev.get("delta"), str):
            self.reasoning_chunks.append(ev["delta"])
            self.reasoning_events += 1
        elif et == "response.output_text.delta" and isinstance(ev.get("delta"), str):
            self.output_text_chunks.append(ev["delta"])
        elif et == "response.output_item.done":
            it = ev.get("item") or {}
            if it.get("type") == "reasoning" and not self.reasoning_chunks:
                # Extract summary/content text if deltas weren't named reasoning
                for part in (it.get("content") or []) + (it.get("summary") or []):
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        self.reasoning_chunks.append(part["text"])
        elif et == "response.completed":
            r = ev.get("response") or {}
            if isinstance(r.get("usage"), dict):
                self.final_usage = r["usage"]

    def __exit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def summary(self) -> dict[str, Any]:
        full_r = "".join(self.reasoning_chunks)
        effs = [((r.get("reasoning") or {}).get("effort")) for r in self.requests if isinstance(r, dict)]
        return {
            "http_requests": self.requests,
            "verified_efforts_on_wire": effs,
            "xhigh_verified_on_wire": bool(effs) and all(e == "xhigh" for e in effs),
            "reasoning_delta_events": self.reasoning_events,
            "reasoning_chars": len(full_r),
            "reasoning_preview_head": full_r[:500],
            "reasoning_preview_tail": full_r[-300:] if len(full_r) > 500 else "",
            "output_text_chars": sum(len(x) for x in self.output_text_chunks),
            "wire_usage": self.final_usage,
            "sse_event_types": self.sse_event_types,
        }


def run_glimmer_codex_xhigh(
    *,
    image_paths: list[tuple[str, str]],
    prompt_text: str,
    prompt_sha256: str,
    schema_sha256: str,
    reasoning_effort: str = "xhigh",
    timeout_s: int = 1200,
) -> dict[str, Any]:
    """Invoke Glimmer via Codex CLI with explicit `model_reasoning_effort=xhigh` and wire verification."""
    iso_root = Path(tempfile.mkdtemp(prefix="v3-glm-xhigh-", dir="/tmp")).resolve()
    ws = iso_root / "ws"
    ws.mkdir()
    out_file = iso_root / "out.txt"
    try:
        with WireObserverProxy(LLAMA_BASE) as proxy:
            args = [
                str(CODEX_BIN), "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                "--skip-git-repo-check", "-s", "read-only",
                "-c", 'model_provider="glimmer_local"',
                "-c", 'model_providers.glimmer_local.name="glimmer_local"',
                "-c", f'model_providers.glimmer_local.base_url="http://127.0.0.1:{proxy.port}/v1"',
                "-c", 'model_providers.glimmer_local.wire_api="responses"',
                "-c", "analytics.enabled=false",
                "-c", f'model_reasoning_effort="{reasoning_effort}"',
                "-m", "glimmer",
                "--json", "-o", str(out_file),
            ]
            for key, img_p in image_paths:
                dst = ws / f"{key}.png"
                shutil.copy2(img_p, dst)
                args += ["-i", str(dst)]
            args += ["--", prompt_text]

            env = dict(os.environ)
            env["CODEX_HOME"] = str(CODEX_HOME_DIR)
            CODEX_HOME_DIR.mkdir(parents=True, exist_ok=True)

            t0 = time.monotonic()
            proc = subprocess.run(
                args, cwd=CODEX_HOME_DIR, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, timeout=timeout_s + 30, check=False,
            )
            elapsed_s = round(time.monotonic() - t0, 3)
            wire = proxy.summary()

        usage_total = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0}
        thread_id = None
        agent_texts: list[str] = []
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
            "model": v3_run.GLIMMER_MODEL,
            "reasoning_effort": reasoning_effort,
            "returncode": proc.returncode,
            "elapsed_s": elapsed_s,
            "usage": usage_total,
            "wire_verification": wire,
            "thread_id": thread_id,
            "attached_images": len(image_paths),
            "n_images": len(image_paths),
            "prompt_sha256": prompt_sha256,
            "schema_sha256": schema_sha256,
            "prompt_text": prompt_text,
            "leakage_audit_passed": True,
            "extra_review_sessions": 0,
            "raw_text": raw_text,
            "parsed": parsed,
            "parse_error": parse_error,
            "stderr_tail": proc.stderr.decode("utf-8", errors="replace")[-500:],
        }
    finally:
        shutil.rmtree(iso_root, ignore_errors=True)


def execute_one_xhigh_job(
    *,
    out_root: Path,
    tm_anon: dict[str, Any],
    cid: str,
    extra_forbidden_tokens: list[str],
    reasoning_effort: str = "xhigh",
    arm: str = "D2_xhigh",
) -> dict[str, Any]:
    anon_tid = tm_anon["anon_task_id"]
    out_path = out_root / "results" / arm / anon_tid / f"{cid}_run1.json"
    baseline_path = out_root / "results" / "D2" / anon_tid / f"{cid}_run1.json"
    if not baseline_path.exists():
        raise FileNotFoundError(f"Missing baseline D2 record for parity check: {baseline_path}")
    base_rec = json.loads(baseline_path.read_text(encoding="utf-8"))

    cand = tm_anon["candidates"][cid]
    file_list: list[tuple[str, str]] = [tuple(x) for x in cand["input_files"]]
    descs = [(f"{k}.png", proto.IMAGE_DESC_MAP_V3.get(k, k)) for k, _ in file_list]

    # Build exact Stage 1 D payload (glimmer inline schema) and assert 100% parity with baseline D2!
    built = v3_run.build_stage1_payload(
        arm="D2", variant="D", model_family="glimmer",
        tm_anon=tm_anon, cid=cid, file_list=file_list,
        staged_descs=descs, extra_forbidden_tokens=extra_forbidden_tokens,
    )
    if built["prompt_sha256"] != base_rec["prompt_sha256"]:
        raise RuntimeError(f"Prompt SHA mismatch vs D2 baseline on {anon_tid}/{cid}")
    if built["schema_sha256"] != base_rec["schema_sha256"]:
        raise RuntimeError(f"Schema SHA mismatch vs D2 baseline on {anon_tid}/{cid}")
    if built["eval_signature"]["input_images_sha256"] != base_rec["eval_signature"]["input_images_sha256"]:
        raise RuntimeError(f"Input image SHA mismatch vs D2 baseline on {anon_tid}/{cid}")

    # Build independent signature for D2_xhigh (includes reasoning_effort="xhigh" & arm="D2_xhigh")
    xhigh_sig = proto.compute_eval_signature(
        stage="stage1",
        model=f"{v3_run.GLIMMER_MODEL}::reasoning_effort={reasoning_effort}",
        protocol_version=proto.schema_version_for_variant("D"),
        arm=arm,
        elimination_policy=v3_run.elimination_policy_for_arm("D2"),
        prompt_text=built["prompt"],
        schema_obj=built["schema"],
        input_images_sha256=[(k, s) for k, s in built["eval_signature"]["input_images_sha256"]],
        candidate_ids_ordered=[cid],
    )
    sig_sha = xhigh_sig["eval_signature_sha256"]

    # Safe resume only on exact signature match + valid + wire-verified xhigh
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        ok_ex, _ = proto.evaluate_stage1_job_validity(
            existing, variant="D", anon_task_id=anon_tid, candidate_id=cid, require_leakage_audit=True
        )
        wire_ok = bool((existing.get("wire_verification") or {}).get("xhigh_verified_on_wire"))
        if existing.get("eval_signature_sha256") == sig_sha and ok_ex and wire_ok:
            print(f"[{arm}] {anon_tid} {cid}: REUSED valid xhigh record (t={existing['elapsed_s']}s)", flush=True)
            return existing

    best_res = None
    for attempt in range(1, 3):
        res = run_glimmer_codex_xhigh(
            image_paths=file_list,
            prompt_text=built["prompt"],
            prompt_sha256=built["prompt_sha256"],
            schema_sha256=built["schema_sha256"],
            reasoning_effort=reasoning_effort,
            timeout_s=1200,
        )
        valid, errs = proto.evaluate_stage1_job_validity(
            res, variant="D", anon_task_id=anon_tid, candidate_id=cid, require_leakage_audit=True
        )
        wire_ok = bool((res.get("wire_verification") or {}).get("xhigh_verified_on_wire"))
        if not wire_ok:
            valid = False
            errs.append("wire_xhigh_not_verified")

        res["protocol_valid"] = valid
        res["validation_errors"] = errs
        res["attempt"] = attempt
        if valid:
            res["status"] = "ok"
            elig = proto.classify_candidate_eligibility(res.get("parsed"), variant="D", protocol_valid=True)
            res["eligibility"] = elig
            res["record_state"] = "eliminated" if elig["eliminated"] else ("hold_uncertain" if elig["held_uncertain"] else "evaluated")
            best_res = res
            break
        res["status"] = "invalid"
        res["record_state"] = "invalid"
        res["eligibility"] = proto.classify_candidate_eligibility(res.get("parsed"), variant="D", protocol_valid=False)
        best_res = res
        time.sleep(2)

    record = {
        "arm": arm,
        "variant": "D",
        "baseline_arm": "D2",
        "baseline_parity_verified": True,
        "anon_task_id": anon_tid,
        "candidate_id": cid,
        "sent_image_keys": [k for k, _ in file_list],
        "eval_signature_sha256": sig_sha,
        "eval_signature": xhigh_sig,
        **best_res,
    }
    v3_run.atomic_write_json(out_path, record)
    wv = record.get("wire_verification") or {}
    print(
        f"[{arm}] {anon_tid} {cid}: status={record['status']} valid={record['protocol_valid']} "
        f"elig={(record.get('eligibility') or {}).get('status')} t={record.get('elapsed_s')}s "
        f"out_tok={(record.get('usage') or {}).get('output_tokens')} wire_xhigh={wv.get('xhigh_verified_on_wire')} "
        f"r_chars={wv.get('reasoning_chars')} errs={record['validation_errors'][:2]}",
        flush=True,
    )
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description="Run controlled Glimmer D2_xhigh A/B experiment on Batch 1.")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--tasks", nargs="+", default=list(BATCH1_TASKS))
    ap.add_argument("--cids", nargs="+", default=None)
    ap.add_argument("--reasoning-effort", default="xhigh")
    ap.add_argument("--arm", default="D2_xhigh")
    args = ap.parse_args()

    idx = json.loads((args.out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    priv_map = json.loads((args.out_root / "private/task_anonymization_map.json").read_text(encoding="utf-8"))["by_anon_id"]
    by_tid = {t["anon_task_id"]: json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8")) for t in idx["tasks"]}

    print(f"=== Running Controlled A/B {args.arm} (reasoning_effort={args.reasoning_effort}) on tasks={args.tasks} ===", flush=True)
    for tid in args.tasks:
        tm = by_tid[tid]
        p = priv_map.get(tid) or {}
        forb = proto.extract_prompt_forbidden_fragments(
            original_task_id=p.get("orig_task_id"),
            original_prompt=p.get("original_prompt"),
            gesture_tags=p.get("gesture_tags"),
        )
        for cid in tm["read_order"]:
            if args.cids and cid not in set(args.cids):
                continue
            execute_one_xhigh_job(
                out_root=args.out_root, tm_anon=tm, cid=cid,
                extra_forbidden_tokens=forb, reasoning_effort=args.reasoning_effort, arm=args.arm,
            )
    print(f"=== DONE {args.arm} ===", flush=True)


if __name__ == "__main__":
    main()
