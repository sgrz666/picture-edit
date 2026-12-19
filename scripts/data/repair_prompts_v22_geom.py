#!/usr/bin/env python3
"""SDPose-grounded geometric consistency repair tool (v2.2) for XHS dual-RL Q4_K_M prompts.

Workflow:
1. Audits all unique target B images in pairs.jsonl against SDPose-Wholebody 134-slot keypoints.
2. Dry-run by default: reports exact flagged targets/pairs and conflict breakdown.
3. With --apply:
   - Archives original prompt files to archive_pre_geom_v22/ before overwriting (never destroys originals).
   - Regenerates each flagged unique target B image via Q4_K_M (v2.1 server spec: GPU mmproj, 1024 min tokens,
     thinking off, stop=['\\n']) with injected factual SDPose geometric anchors & low-evidence omission guidance.
   - Enforces BOTH v2.1 6-item text gates AND SDPose geometric consistency gate (high_count == 0).
   - Atomically propagates repaired description + Qwen V2 template + full provenance metadata to all pairs
     sharing that target_rgb_path.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)/q4km_prompts_v2/scripts")
if SCRIPTS_DIR.is_dir():
    sys.path.insert(0, str(SCRIPTS_DIR))
REPO_AUDIT_DIR = Path("/home/shangguanrz/project/pic-edit/scripts/audit")
if REPO_AUDIT_DIR.is_dir():
    sys.path.insert(0, str(REPO_AUDIT_DIR))

import sdpose_prompt_geom_audit as geom  # noqa: E402
if (Path(__file__).resolve().parent / "xhs_full_v2.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import xhs_full_v2 as mod  # noqa: E402

GEOM_CHECK_VERSION = "sdpose_geom_v22"
CONSERVATIVE_SUFFIX = (
    "\nIMPORTANT: Describe ONLY the hands with verified positions above. "
    "For any occluded or uncertain hand, state briefly that it is partially hidden or omit finger details altogether. "
    "Keep the output as ONE concise English paragraph of 60-150 words with zero gendered words and nothing after the final period."
)


def archive_original(pdir: Path, archive_root: Path, pair_id: str) -> None:
    dst = archive_root / pair_id / "prompt"
    if dst.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("hand_description.txt", "generation_prompt.txt", "prompt_meta.json"):
        src = pdir / fname
        if src.is_file():
            shutil.copy2(src, dst / fname)


def regenerate_with_geometry(
    port: int,
    b_path: Path,
    base_instruction: str,
    facts: dict,
    prior_conflicts: list[dict],
    retries: int = 8,
    max_tokens: int = 340,
    min_words: int = 50,
    max_words: int = 240,
    reject_medium: bool = False,
    log_prefix: str = "",
) -> tuple[str | None, int, bool, list[dict], dict | None]:
    """Call Q4_K_M with factual SDPose geometric anchors and verify BOTH v2.1 text + geometric consistency."""
    anchor_block = geom.build_geometry_anchor_block(facts, prior_conflicts=prior_conflicts)
    img_obj = mod.image_part(b_path)
    temps = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.25, 0.55]

    attempts: list[dict] = []
    for attempt in range(retries):
        temp = temps[min(attempt, len(temps) - 1)]
        seed = 201 + attempt
        # Escalate to stricter conservative omission reminder on attempts >= 5
        prompt_text = base_instruction + "\n\n" + anchor_block
        if attempt >= 4:
            prompt_text += CONSERVATIVE_SUFFIX

        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        img_obj,
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            "seed": seed,
            "temperature": temp,
            "top_p": 0.9,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.07,
            "max_tokens": max_tokens,
            "stop": ["\n"],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        body = mod.http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=180)
        dt = time.perf_counter() - t0
        choice = body["choices"][0]
        fin = choice.get("finish_reason", "")
        content = (choice["message"].get("content") or "").strip()
        plain = mod.extract_plain(content)
        raw_wc = len(plain.split())
        cleaned, bp_stripped = mod.strip_boilerplate(plain)
        wc = len(cleaned.split())

        text_rejs, gh = mod.validate_description(
            cleaned, finish_reason=fin, min_words=min_words, max_words=max_words
        )
        geom_res = geom.check_prompt_geometry(cleaned, facts)
        geom_rejs = []
        if geom_res["high_count"] > 0:
            geom_rejs.extend([f"geom_high:{c['code']}" for c in geom_res["conflicts"] if c["severity"] == "HIGH"])
        if reject_medium and geom_res["medium_count"] > 0:
            geom_rejs.extend([f"geom_med:{c['code']}" for c in geom_res["conflicts"] if c["severity"] == "MEDIUM"])

        all_rejs = text_rejs + geom_rejs
        status = "accepted" if not all_rejs else "rejected:" + ",".join(all_rejs)
        attempts.append({
            "attempt": attempt + 1,
            "seed": seed,
            "temp": temp,
            "conservative": attempt >= 4,
            "seconds": round(dt, 2),
            "finish_reason": fin,
            "raw_words": raw_wc,
            "words": wc,
            "boilerplate_stripped": bp_stripped,
            "gender_hits": gh,
            "geom_status": geom_res["status"],
            "status": status,
        })
        print(
            f"{log_prefix} try={attempt+1}/{retries} seed={seed} t={temp} "
            f"rw={raw_wc}->w={wc} {status} {dt:.2f}s",
            flush=True,
        )
        if status == "accepted":
            return cleaned, raw_wc, bp_stripped, attempts, geom_res

    return None, 0, False, attempts, None


def main():
    ap = argparse.ArgumentParser(description="Audit and geometry-grounded repair for XHS Q4_K_M prompts (v2.2).")
    ap.add_argument("--dataset-dir", type=Path, default=mod.DATASET)
    ap.add_argument("--results-dir", type=Path, default=mod.RESULTS)
    ap.add_argument("--audit-json", type=Path, default=None, help="Optional precomputed audit JSON to avoid re-scanning")
    ap.add_argument("--include-med", action="store_true", help="Also repair MEDIUM-severity conflicts")
    ap.add_argument("--port", type=int, default=0, help="Existing llama-server port; 0 = auto-start & stop")
    ap.add_argument("--gpu", type=int, default=1, help="GPU index if auto-starting llama-server")
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=340)
    ap.add_argument("--limit", type=int, default=0, help="Max unique targets to repair (0 = all)")
    ap.add_argument("--apply", action="store_true", help="Actually archive originals and write repaired prompts")
    args = ap.parse_args()

    instruction = mod.Q4_INSTRUCTION.read_text(encoding="utf-8").strip()
    template = mod.two_reference_template()
    instr_sha = hashlib.sha256((instruction + "\n").encode("utf-8")).hexdigest()
    tmpl_sha = hashlib.sha256((template + "\n").encode("utf-8")).hexdigest()

    if args.audit_json is not None and args.audit_json.is_file():
        audit_data = json.loads(args.audit_json.read_text(encoding="utf-8"))
        flagged = audit_data["flagged_targets"]
    else:
        audit_data = geom.run_dataset_audit(args.dataset_dir, args.results_dir)
        flagged = audit_data["flagged_targets"]

    targets_to_fix = [
        item for item in flagged
        if item["high_count"] > 0 or (args.include_med and item["medium_count"] > 0)
    ]
    if args.limit > 0:
        targets_to_fix = targets_to_fix[: args.limit]

    total_pairs_affected = sum(x["pair_count"] for x in targets_to_fix)
    print(f"=== GEOM REPAIR v2.2 SUMMARY (apply={args.apply}, include_med={args.include_med}) ===")
    print(f"Targets to repair: {len(targets_to_fix)} (covering {total_pairs_affected} pairs)")
    code_cnt = collections.Counter()
    for item in targets_to_fix:
        for cf in item["conflicts"]:
            code_cnt[f"{cf['severity']}:{cf['code']}"] += 1
    print(f"Conflict breakdown: {dict(code_cnt.most_common())}")

    if not args.apply or not targets_to_fix:
        return

    # Load all pairs grouped by target_rgb_path for full metadata preservation
    rows = [json.loads(l) for l in (args.dataset_dir / "pairs" / "pairs.jsonl").open(encoding="utf-8") if l.strip()]
    by_target: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_target[r["target_rgb_path"]].append(r)

    archive_root = mod.OUT_DIR / "archive_pre_geom_v22"
    archive_root.mkdir(parents=True, exist_ok=True)

    port = args.port
    proc = log = None
    if port == 0:
        port = mod.pick_free_port(18985)
        proc, log = mod.start_server(port, mod.OUT_DIR / "logs" / "server_geom_v22.log", args.gpu)

    try:
        health = mod.http_json(f"http://127.0.0.1:{port}/health", timeout=10)
        print(f"Q4KM_SERVER port={port} health={health}", flush=True)

        ok_targets = fail_targets = ok_pairs = 0
        t_start = time.perf_counter()

        for ti, item in enumerate(targets_to_fix, start=1):
            tpath = item["target_rgb_path"]
            kpp = Path(item["keypoints_json"])
            recs = by_target.get(tpath, [])
            if not recs or not kpp.is_file():
                fail_targets += 1
                continue
            lead_pid = recs[0]["pair_id"]
            b_path = Path(tpath)
            kp_data = json.loads(kpp.read_text(encoding="utf-8"))
            facts = geom.extract_pose_facts(kp_data)
            if facts is None:
                fail_targets += 1
                continue

            desc, raw_wc, bp_stripped, attempts, geom_after = regenerate_with_geometry(
                port=port,
                b_path=b_path,
                base_instruction=instruction,
                facts=facts,
                prior_conflicts=item["conflicts"],
                retries=args.retries,
                max_tokens=args.max_tokens,
                reject_medium=args.include_med,
                log_prefix=f"[GEOM_FIX {ti}/{len(targets_to_fix)}] {lead_pid} (pairs={len(recs)})",
            )
            if desc is None:
                fail_targets += 1
                print(f"[GEOM_FIX {ti}/{len(targets_to_fix)}] FAILED {lead_pid}", flush=True)
                continue

            t_sha = hashlib.sha256(b_path.read_bytes()).hexdigest()
            kp_sha = hashlib.sha256(kpp.read_bytes()).hexdigest()
            prompt = template.replace("{hand_interaction_description}", desc)
            p_sha = hashlib.sha256((prompt + "\n").encode("utf-8")).hexdigest()

            for r_idx, r in enumerate(recs):
                pid = r["pair_id"]
                pdir = args.results_dir / pid / "prompt"
                pdir.mkdir(parents=True, exist_ok=True)
                archive_original(pdir, archive_root, pid)

                meta = {
                    "pair_id": pid,
                    "note_id": r.get("note_id", ""),
                    "source_tag": r.get("source_tag", ""),
                    "model": mod.MODEL_TAG,
                    "inference_mode": mod.INFERENCE_MODE + "_geom_v22",
                    "target_rgb_path": str(b_path),
                    "target_sha256": t_sha,
                    "q4km_instruction_sha256": instr_sha,
                    "qwen_template_sha256": tmpl_sha,
                    "raw_words": raw_wc if r_idx == 0 else len(desc.split()),
                    "boilerplate_stripped": bp_stripped if r_idx == 0 else False,
                    "hand_description_words": len(desc.split()),
                    "prompt_words": len(prompt.split()),
                    "prompt_sha256": p_sha,
                    "cache_hit": r_idx > 0,
                    "reused_from_pair_id": None if r_idx == 0 else lead_pid,
                    "geom_check_version": GEOM_CHECK_VERSION,
                    "geom_repaired_v22": True,
                    "geom_status": geom_after["status"] if geom_after else "PASS",
                    "geom_conflicts_before": [
                        {"severity": c["severity"], "code": c["code"], "person": c["person"], "hand": c["hand"]}
                        for c in item["conflicts"]
                    ],
                    "geom_conflicts_after": geom_after["conflicts"] if geom_after else [],
                    "keypoints_json": str(kpp),
                    "keypoints_sha256": kp_sha,
                    "attempts": attempts if r_idx == 0 else [],
                }
                mod.atomic_write(pdir / "hand_description.txt", desc + "\n")
                mod.atomic_write(pdir / "generation_prompt.txt", prompt + "\n")
                mod.atomic_write(pdir / "prompt_meta.json", json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
                fl = pdir / "FAILED.txt"
                if fl.is_file():
                    fl.unlink()

            ok_targets += 1
            ok_pairs += len(recs)
            if ok_targets % 20 == 0:
                elapsed = time.perf_counter() - t_start
                print(
                    f"PROGRESS repaired_targets={ok_targets}/{len(targets_to_fix)} "
                    f"repaired_pairs={ok_pairs} failed={fail_targets} elapsed={elapsed/60:.1f}m",
                    flush=True,
                )

        elapsed = time.perf_counter() - t_start
        print(
            f"GEOM_REPAIR_DONE ok_targets={ok_targets} ok_pairs={ok_pairs} "
            f"fail_targets={fail_targets} elapsed={elapsed/60:.2f}m",
            flush=True,
        )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
            if log is not None:
                log.close()
            print("Q4KM_SERVER_STOPPED", flush=True)


if __name__ == "__main__":
    main()
