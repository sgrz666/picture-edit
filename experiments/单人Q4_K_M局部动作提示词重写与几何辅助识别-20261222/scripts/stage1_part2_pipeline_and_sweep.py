#!/usr/bin/env python3
"""Stage 1 Part 2: Full Pipelines (Q0-Q4, G0, G1) + Visual Token Budget Sweep (1024/512/256).

Reuses completed Group 1 (face_F0_F5.json) & Group 2 (hand_H0_H5.json) without re-running them.
Empirically selected optimal local components from Group 1 & Group 2:
- Face: F4 (1.8x Head ROI Structured JSON -> 16/16 teeth, 16/16 lips, 16/16 eyes, 16/16 turn, 16/16 pitch)
- Hand: H5_nl (2.2x Context Crop + Short Natural Language + SDPose Geometry) & H4 (Interaction ROI NL)
        (strictly outperforms 9-field Hand JSON H3/H5_json which suffered severe enum collapse)

Runs on GPU 0 (single shared Q4_K_M instance) + port 18302 (existing Glimmer 30B instance for G1).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import stage1_run_ablation as base

SERVER_EXP_ROOT = base.SERVER_EXP_ROOT
GLIMMER_DIR = Path("/data/shangguanrz/models/Muse-Glimmer-1.5-30B-Q8_0")
GLIMMER_ROOT = Path("/data/shangguanrz/tools/glimmer-20261222")
GLIMMER_BIN = GLIMMER_ROOT / "llama-b13595/llama-server"
GLIMMER_LIB = GLIMMER_ROOT / "llama-b13595"
GLIMMER_DRIVER_LIB = GLIMMER_ROOT / "driver/usr/lib/x86_64-linux-gnu"
CUDART_LIB = Path("/data/shangguanrz/tools/llama-cpp/b11617-cuda12.8/cudart-llama-b11617-bin-ubuntu-cuda-12.8-x64")


def start_glimmer_server(port: int, log_path: Path, gpu: int) -> tuple[subprocess.Popen, Any, float]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["LD_LIBRARY_PATH"] = ":".join([
        str(GLIMMER_DRIVER_LIB),
        str(GLIMMER_LIB),
        str(CUDART_LIB),
        env.get("LD_LIBRARY_PATH", ""),
    ])
    cmd = [
        str(GLIMMER_BIN),
        "-m", str(GLIMMER_DIR / "Muse-Glimmer-1.5-30B-Q8_0.gguf"),
        "--mmproj", str(GLIMMER_DIR / "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", "glimmer",
        "--no-webui",
        "-ngl", "999",
        "--parallel", "1",
        "-c", "16384",
        "--image-max-tokens", "4096",
        "--reasoning-effort", "low",
        "--jinja",
        "-t", "8",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"glimmer llama-server exited early:\n{log_path.read_text(errors='replace')[-2000:]}")
        try:
            if base.http_json(f"http://127.0.0.1:{port}/health", timeout=5, retries=1).get("status") == "ok":
                break
        except Exception:
            pass
        if time.perf_counter() - t0 > 300:
            raise TimeoutError("glimmer health timeout")
        time.sleep(0.5)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"GLIMMER_DEDICATED_READY port={port} gpu={gpu} load_s={load_s}", flush=True)
    return proc, log_f, load_s

# Strict leakage & prop/clothing cleaner for deterministic Q3/Q4/G1 Prompt Compiler
PROP_CLOTHING_CLEAN_PATTERNS = [
    (re.compile(r"\b(?:wearing\s+a\s+[^,.;]+?(?:glove|sleeve|cuff|sweater|jacket|coat|dress|shirt|hat|beanie|cap|scarf|bracelet|ring)[^,.;]*)", re.I), ""),
    (re.compile(r"\b(?:against\s+(?:a|the)\s+(?:clear\s+)?(?:blue\s+)?sky\s+background)\b", re.I), ""),
    (re.compile(r"\b(?:in\s+this\s+crop|in\s+the\s+crop|in\s+the\s+frame|of\s+the\s+frame)\b", re.I), ""),
    (re.compile(r"\b(?:black|white|red|blue|brown|grey|gray|pink|yellow|green|beige|striped|knit|lace|fleece|sheer|denim|wooden|stone)\s+(?:sweater|sleeve|sleeves|cuff|cuffs|jacket|coat|dress|skirt|pants|trousers|hat|beanie|cap|scarf|collar|top|shirt|fabric|garment|clothing|hair|foliage|background)\b", re.I), "clothing"),
]

OBJ_LEAK_RE = re.compile(
    r"\b(?:cup|tumbler|canister|flashlight|straw|bouquet|flowers?|stems?|leaves?|leaf|ginkgo|maple|seagull|book|pages|spine|railing|ledge|trunk|bark|bracelet|ring|bag|strap|earrings?|glasses|beanie|cap|hat|scarf|sweater|jacket|coat|dress|skirt|trousers|pants|sleeve|cuff|grass|forest|lake|dock|sky|building)\b",
    re.I,
)


def scrub_hand_nl_for_compiler(text: str, geom: dict[str, Any] | None, global_geom: dict[str, Any]) -> tuple[str, list[str]]:
    """Clean anatomical L/R, crop meta-phrases, and check impossible contacts against SDPose 2D lower bounds."""
    fixes: list[str] = []
    t = base.clean_nl_text(text, strip_anat=True)
    for pat, rep in PROP_CLOTHING_CLEAN_PATTERNS:
        t = pat.sub(rep, t)
    t = re.sub(r"\s+([,.;:])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()

    # Check SDPose 2D lower-bound impossible hand-face contact
    if geom and geom.get("far_from_face"):
        if re.search(r"\b(?:touch(?:ing|es)?|rest(?:ing|s)?\s+(?:against|on)|cupp(?:ing|s)?|press(?:ing|ed)?\s+against)\s+(?:the\s+)?(?:cheek|chin|jaw|jawline|face|forehead)\b", t, re.I):
            fixes.append(f"flagged_impossible_face_contact(d_face={geom.get('d_face_over_T')}T)")
    if global_geom.get("hands_far"):
        if re.search(r"\b(?:hands?\s+(?:are\s+)?(?:clasped|interlaced|interlocked|pressed\s+together))\b", t, re.I):
            fixes.append("flagged_impossible_hand_clasp")

    # Condense verbose NL to 1-2 crisp action sentences (<= 45 words) for clean prompt compilation
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
    kept = []
    wc = 0
    for s in sents:
        sw = len(s.split())
        if kept and wc + sw > 48:
            break
        kept.append(s)
        wc += sw
    out = " ".join(kept) if kept else t
    return out, fixes


def compile_hybrid_prompt(
    face_struct: dict[str, str],
    hand_nl_blocks: list[dict[str, Any]],
    interaction_nl: str | None,
    use_geom: bool,
    global_geom: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    face_ok, _, cons = base.check_and_reconcile_consistency(face_struct, [], global_geom)
    # Use raw face if not use_geom
    face_used = face_ok if use_geom else dict(face_struct)
    sents = [base.compile_face_sentence(face_used)]
    extra_fixes: list[str] = []

    if interaction_nl:
        cleaned_inter, fx = scrub_hand_nl_for_compiler(interaction_nl, None, global_geom)
        extra_fixes.extend(fx)
        if cleaned_inter:
            sents.append(cleaned_inter)

    for hb in hand_nl_blocks:
        if hb.get("covered_by_interaction"):
            continue
        raw_nl = hb["nl"]
        if use_geom:
            cleaned, fx = scrub_hand_nl_for_compiler(raw_nl, hb.get("geom"), global_geom)
            extra_fixes.extend(fx)
            g = hb.get("geom") or {}
            pos = g.get("screen_position", "center").replace("_", " ")
            if g.get("above_head"):
                prefix = f"At {pos} (raised above head): "
            else:
                prefix = f"At {pos}: "
            # Avoid duplicating if model already started with position
            if cleaned.lower().startswith("the hand"):
                sents.append(prefix + cleaned)
            else:
                sents.append(prefix + cleaned)
        else:
            sents.append(base.clean_nl_text(raw_nl, strip_anat=False))

    cons["fixes"] = cons.get("fixes", []) + extra_fixes
    if extra_fixes:
        cons["flags"] = cons.get("flags", []) + extra_fixes
        cons["needs_glimmer_review"] = True
        if "hand_geom_conflict" not in cons["escalation_reasons"]:
            cons["escalation_reasons"].append("hand_geom_conflict")

    final = " ".join(s for s in sents if s).strip()
    final = re.sub(r"\s{2,}", " ", final)
    return final, cons


def run_token_budget_sweep_nl_and_face(
    samples: list[dict[str, Any]],
    gpu: int,
    out_path: Path,
    logs_dir: Path,
) -> dict[str, Any]:
    """Sweep --image-min-tokens in [1024, 512, 256] on optimal local inputs: F4 (1.8x Face JSON) + primary Hand H2 (2.2x NL)."""
    sweep_results: dict[str, Any] = {}
    for min_tok in (1024, 512, 256):
        port = base.pick_free_port(18960)
        vram_before = base.gpu_mem_used_gb(gpu)
        proc, log_f, load_s = base.start_q4km_server(port, logs_dir / f"llama_sweep_{min_tok}.log", gpu, image_min_tokens=min_tok)
        vram_resident = base.gpu_mem_used_gb(gpu)
        peak_vram = vram_resident
        try:
            endpoint = f"http://127.0.0.1:{port}/v1"
            model_id = base.http_json(f"{endpoint}/models")["data"][0]["id"]
            face_rows = []
            hand_rows = []
            for s in samples:
                pid = s["pair_id"]
                f_res = base.call_vlm(endpoint, model_id, [Path(s["face_f2"]["path"])], base.PROMPT_FACE_JSON, schema=base.FACE_SCHEMA, gpu_monitor_idx=gpu)
                peak_vram = max(peak_vram, f_res["peak_vram_gb"])
                face_rows.append({"pair_id": pid, **f_res})

                rel_hands = [h for h in s["hands"] if not h["quality"]["suspected_false_crop"]]
                if rel_hands:
                    h0 = rel_hands[0]
                    h_res = base.call_vlm(endpoint, model_id, [Path(h0["h2"]["path"])], base.PROMPT_HAND_SINGLE_NL, schema=None, gpu_monitor_idx=gpu)
                    peak_vram = max(peak_vram, h_res["peak_vram_gb"])
                    hand_rows.append({"pair_id": pid, "hand_id": h0["hand_id"], **h_res})

            sweep_results[str(min_tok)] = {
                "image_min_tokens": min_tok,
                "load_s": load_s,
                "vram_before_gb": vram_before,
                "vram_resident_gb": vram_resident,
                "vram_peak_gb": peak_vram,
                "vram_delta_resident_gb": round(vram_resident - vram_before, 3),
                "vram_delta_peak_gb": round(peak_vram - vram_before, 3),
                "face_rows": face_rows,
                "hand_rows": hand_rows,
            }
            f_avg_s = sum(r["seconds_total"] for r in face_rows) / len(face_rows)
            f_avg_pt = sum(r["prompt_tokens"] or 0 for r in face_rows) / len(face_rows)
            h_avg_s = sum(r["seconds_total"] for r in hand_rows) / len(hand_rows)
            h_avg_pt = sum(r["prompt_tokens"] or 0 for r in hand_rows) / len(hand_rows)
            print(
                f"[SWEEP min_tok={min_tok}] face(F4): {f_avg_s:.2f}s / {f_avg_pt:.0f}pt | "
                f"hand(H2_NL): {h_avg_s:.2f}s / {h_avg_pt:.0f}pt | vram_delta={vram_resident-vram_before:.2f}GB (peak={peak_vram-vram_before:.2f}GB)",
                flush=True,
            )
        finally:
            base.stop_server(proc, log_f)
            time.sleep(2.0)

    base.atomic_write(out_path, json.dumps(sweep_results, ensure_ascii=False, indent=2) + "\n")
    return sweep_results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=SERVER_EXP_ROOT)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--glimmer-port", type=int, default=18302)
    args = ap.parse_args()

    exp_root: Path = args.exp_root
    res_dir = exp_root / "output/results"
    logs_dir = exp_root / "logs"

    stage0 = json.loads((exp_root / "data/stage0_rois_geom.json").read_text(encoding="utf-8"))
    samples: list[dict[str, Any]] = stage0["samples"]
    upstream = base.load_verified_upstream(samples, exp_root)
    face_results = json.loads((res_dir / "face_F0_F5.json").read_text(encoding="utf-8"))
    hand_results = json.loads((res_dir / "hand_H0_H5.json").read_text(encoding="utf-8"))
    print("[LOADED] stage0 + upstream + face_F0_F5 + hand_H0_H5 ready.", flush=True)

    # Start ONE shared Q4_K_M server on GPU 0 ONLY for the 8 Q4 geometry-grounded H3 interaction calls + VRAM measurement
    q4_port = base.pick_free_port(18950)
    vram_before = base.gpu_mem_used_gb(args.gpu)
    proc, log_f, q4_load_s = base.start_q4km_server(q4_port, logs_dir / "llama_stage1_part2_q4km.log", args.gpu, image_min_tokens=1024)
    vram_resident = base.gpu_mem_used_gb(args.gpu)
    peak_vram = vram_resident

    try:
        q4_ep = f"http://127.0.0.1:{q4_port}/v1"
        q4_model = base.http_json(f"{q4_ep}/models")["data"][0]["id"]

        # Run the 8 geometry-grounded H3 interaction calls for Q4
        q4_h3_geom_calls: dict[str, dict[str, Any]] = {}
        for s in samples:
            pid = s["pair_id"]
            rp = s["routing_plan_q4"]
            gg = s["global_geom"]
            for hc in rp["hand_calls"]:
                if hc["call_type"] == "h3_interaction":
                    h3_geom_note = (
                        f"\n\nVERIFIED 2D POSE CONTEXT: interaction type={hc['kind']}, "
                        f"hands_close={gg['hands_close']}, bystander_risk={gg['bystander_risk']}. "
                        "Describe ONLY the single main subject's clearly visible hands and face contact in viewer coordinates (image left/right); "
                        "omit any unseen/sleeved fingers, objects, clothing, or background."
                    )
                    r_inter = base.call_vlm(
                        q4_ep, q4_model, [Path(hc["roi_path"])],
                        base.PROMPT_HAND_INTERACTION_NL + h3_geom_note, schema=None, gpu_monitor_idx=args.gpu,
                    )
                    peak_vram = max(peak_vram, r_inter["peak_vram_gb"])
                    q4_h3_geom_calls[pid] = r_inter
                    print(f"[Q4 H3_geom {s['short_id']}] {hc['kind']} {r_inter['seconds_total']:.2f}s | {r_inter['cleaned'][:95]}", flush=True)
    finally:
        base.stop_server(proc, log_f)
        time.sleep(2.0)

    # --- Start dedicated isolated Glimmer 30B server on GPU 0 (zero contention with port 18302 + clean VRAM/latency) ---
    gl_port = base.pick_free_port(18970)
    gl_vram_before = base.gpu_mem_used_gb(args.gpu)
    gl_proc, gl_log, gl_load_s = start_glimmer_server(gl_port, logs_dir / "llama_stage1_glimmer_g1.log", args.gpu)
    gl_vram_resident = base.gpu_mem_used_gb(args.gpu)
    gl_peak_vram = gl_vram_resident

    try:
        gl_ep = f"http://127.0.0.1:{gl_port}/v1"
        gl_model = base.http_json(f"{gl_ep}/models")["data"][0]["id"]
        assert gl_model == "glimmer", f"Expected glimmer, got {gl_model}"
        print(f"\n[GLIMMER G1 READY] alias={gl_model} port={gl_port} vram_delta={gl_vram_resident-gl_vram_before:.2f}GB", flush=True)

        pipeline_results: dict[str, dict[str, Any]] = {g: {} for g in ("Q0", "Q1", "Q2", "Q3", "Q4", "G0", "G1")}
        q4_sha_cache: dict[str, dict[str, Any]] = {}

        for idx, s in enumerate(samples, start=1):
            pid, sid = s["pair_id"], s["short_id"]
            t_sha = s["target_sha256"]
            gg = s["global_geom"]
            rp = s["routing_plan_q4"]

            # Q0 & Q1: verified historical R1/R2 reuse
            pipeline_results["Q0"][pid] = {
                "pair_id": pid,
                "reused_from": "R1_整图重写",
                "final_prompt": upstream["q0"][pid]["text"],
                "seconds_total": upstream["q0"][pid]["meta"]["seconds_total"],
                "calls": 1,
                "retries": upstream["q0"][pid]["meta"]["n_attempts"] - 1,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
            pipeline_results["Q1"][pid] = {
                "pair_id": pid,
                "reused_from": "R2_局部增强重写",
                "final_prompt": upstream["q1"][pid]["text"],
                "seconds_total": upstream["q1"][pid]["meta"]["seconds_total"],
                "calls": 1,
                "retries": upstream["q1"][pid]["meta"]["n_attempts"] - 1,
                "prompt_tokens": None,
                "completion_tokens": None,
            }

            # G0: verified historical Glimmer full-image reuse
            g0_r = upstream["glimmer"][pid]
            g0_p = g0_r["parsed"]
            g0_face_compat = {
                "head_turn": "image_left" if g0_p["turn"] == "left" else ("image_right" if g0_p["turn"] == "right" else g0_p["turn"]),
                "head_pitch": g0_p["chin"],
                "head_tilt": "unknown",
                "gaze": "image_left" if g0_p["gaze"] == "left" else ("image_right" if g0_p["gaze"] == "right" else g0_p["gaze"]),
                "eye_image_left": "closed" if g0_p["eyes"] == "wink_left" else ("open" if g0_p["eyes"] == "wink_right" else g0_p["eyes"]),
                "eye_image_right": "closed" if g0_p["eyes"] == "wink_right" else ("open" if g0_p["eyes"] == "wink_left" else g0_p["eyes"]),
                "eyebrows": "unknown",
                "lips": "wide_open" if g0_p["lips"] == "wide" else g0_p["lips"],
                "mouth_corners": "unknown",
                "teeth": g0_p["teeth"],
                "expression": g0_p["expression"],
            }
            g0_compiled = base.compile_face_sentence(g0_face_compat) + " " + base.clean_nl_text(g0_p["hands"], strip_anat=False)
            pipeline_results["G0"][pid] = {
                "pair_id": pid,
                "reused_from": "glimmer.jsonl",
                "raw": g0_r["raw"],
                "parsed": g0_p,
                "final_prompt": g0_compiled.strip(),
                "seconds_total": g0_r["seconds"],
                "calls": 1,
                "retries": 0,
                "prompt_tokens": (g0_r.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": (g0_r.get("usage") or {}).get("completion_tokens"),
            }

            # Q2: Split Face (F4 1.8x JSON) + ALL detected hands (H2 2.2x NL), NO SDPose geometry assist
            f4_r = face_results["F4"][pid]
            h2_rs = hand_results["H2"][pid]["hands"]
            q2_blocks = [{"hand_id": x["hand_id"], "nl": x["cleaned"], "geom": None} for x in h2_rs]
            q2_prompt, _ = compile_hybrid_prompt(f4_r["parsed"], q2_blocks, interaction_nl=None, use_geom=False, global_geom=gg)
            pipeline_results["Q2"][pid] = {
                "pair_id": pid,
                "face_source": "F4_1.8x_json",
                "hand_source": "H2_2.2x_nl_all_hands",
                "face_struct": f4_r["parsed"],
                "hand_nls": [x["cleaned"] for x in h2_rs],
                "final_prompt": q2_prompt,
                "calls": 1 + len(h2_rs),
                "seconds_total": round(f4_r["seconds_total"] + sum(x["seconds_total"] for x in h2_rs), 3),
                "prompt_tokens": (f4_r["prompt_tokens"] or 0) + sum((x["prompt_tokens"] or 0) for x in h2_rs),
                "completion_tokens": (f4_r["completion_tokens"] or 0) + sum((x["completion_tokens"] or 0) for x in h2_rs),
                "retries": f4_r["retries"] + sum(x["retries"] for x in h2_rs),
            }

            # Q3: Split Face (F4 1.8x JSON + SDPose tilt calibration) + ALL detected hands (H5_nl 2.2x NL + SDPose geometry)
            h5n_rs = hand_results["H5_nl"][pid]["hands"]
            q3_blocks = [{"hand_id": x["hand_id"], "nl": x["cleaned"], "geom": x["geom"], "quality_tier": x["quality_tier"]} for x in h5n_rs]
            q3_prompt, q3_cons = compile_hybrid_prompt(f4_r["parsed"], q3_blocks, interaction_nl=None, use_geom=True, global_geom=gg)
            pipeline_results["Q3"][pid] = {
                "pair_id": pid,
                "face_source": "F4_1.8x_json_plus_sdpose_tilt",
                "hand_source": "H5_nl_all_hands_plus_sdpose",
                "face_struct": f4_r["parsed"],
                "hand_nls": [x["cleaned"] for x in h5n_rs],
                "consistency": q3_cons,
                "final_prompt": q3_prompt,
                "calls": 1 + len(h5n_rs),
                "seconds_total": round(f4_r["seconds_total"] + sum(x["seconds_total"] for x in h5n_rs), 3),
                "prompt_tokens": (f4_r["prompt_tokens"] or 0) + sum((x["prompt_tokens"] or 0) for x in h5n_rs),
                "completion_tokens": (f4_r["completion_tokens"] or 0) + sum((x["completion_tokens"] or 0) for x in h5n_rs),
                "retries": f4_r["retries"] + sum(x["retries"] for x in h5n_rs),
            }

            # Q4: Split + SDPose geometry + ON-DEMAND ROUTING (skip false crops, merge H3 interaction!) + Content-SHA cache
            if t_sha in q4_sha_cache:
                q4_rec = dict(q4_sha_cache[t_sha], pair_id=pid, cache_hit=True)
            else:
                q4_calls = 1
                q4_sec = f4_r["seconds_total"]
                q4_pt = f4_r["prompt_tokens"] or 0
                q4_ct = f4_r["completion_tokens"] or 0
                q4_ret = f4_r["retries"]
                inter_nl = None
                q4_blocks = []

                for hc in rp["hand_calls"]:
                    if hc["call_type"] == "h3_interaction":
                        ri = q4_h3_geom_calls[pid]
                        inter_nl = ri["cleaned"]
                        q4_calls += 1
                        q4_sec += ri["seconds_total"]
                        q4_pt += ri["prompt_tokens"] or 0
                        q4_ct += ri["completion_tokens"] or 0
                        q4_ret += ri["retries"]
                    else:
                        hid = hc["hand_ids"][0]
                        hm = next(x for x in h5n_rs if x["hand_id"] == hid)
                        q4_blocks.append({"hand_id": hid, "nl": hm["cleaned"], "geom": hm["geom"], "quality_tier": hm["quality_tier"]})
                        q4_calls += 1
                        q4_sec += hm["seconds_total"]
                        q4_pt += hm["prompt_tokens"] or 0
                        q4_ct += hm["completion_tokens"] or 0
                        q4_ret += hm["retries"]

                q4_prompt, q4_cons = compile_hybrid_prompt(f4_r["parsed"], q4_blocks, interaction_nl=inter_nl, use_geom=True, global_geom=gg)
                q4_rec = {
                    "pair_id": pid,
                    "target_sha256": t_sha,
                    "cache_hit": False,
                    "scenario": rp["scenario"],
                    "skipped_false_hand_ids": gg["skipped_false_hand_ids"],
                    "face_struct": f4_r["parsed"],
                    "hand_nls": [x["nl"] for x in q4_blocks],
                    "interaction_nl": inter_nl,
                    "consistency": q4_cons,
                    "final_prompt": q4_prompt,
                    "calls": q4_calls,
                    "seconds_total": round(q4_sec, 3),
                    "prompt_tokens": q4_pt,
                    "completion_tokens": q4_ct,
                    "retries": q4_ret,
                }
                q4_sha_cache[t_sha] = q4_rec
            pipeline_results["Q4"][pid] = q4_rec

            # G1: Glimmer 30B with IDENTICAL local ROI inputs & routing as Q4 (single F2 head ROI JSON + Q4 hand/H3 NL)
            f2_path = Path(s["face_f2"]["path"])
            gl_face = base.call_vlm(gl_ep, gl_model, [f2_path], base.PROMPT_FACE_JSON, schema=base.FACE_SCHEMA, is_glimmer=True, gpu_monitor_idx=args.gpu)
            gl_peak_vram = max(gl_peak_vram, gl_face["peak_vram_gb"])
            g1_calls = 1
            g1_sec = gl_face["seconds_total"]
            g1_pt = gl_face["prompt_tokens"] or 0
            g1_ct = gl_face["completion_tokens"] or 0
            g1_ret = gl_face["retries"]
            g1_inter_nl = None
            g1_blocks = []

            for hc in rp["hand_calls"]:
                if hc["call_type"] == "h3_interaction":
                    h3_geom_note = (
                        f"\n\nVERIFIED 2D POSE CONTEXT: interaction type={hc['kind']}, "
                        f"hands_close={gg['hands_close']}, bystander_risk={gg['bystander_risk']}. "
                        "Describe ONLY the single main subject's clearly visible hands and face contact in viewer coordinates (image left/right); "
                        "omit any unseen/sleeved fingers, objects, clothing, or background."
                    )
                    gl_inter = base.call_vlm(
                        gl_ep, gl_model, [Path(hc["roi_path"])],
                        base.PROMPT_HAND_INTERACTION_NL + h3_geom_note, schema=None, is_glimmer=True, gpu_monitor_idx=args.gpu,
                    )
                    gl_peak_vram = max(gl_peak_vram, gl_inter["peak_vram_gb"])
                    g1_inter_nl = gl_inter["cleaned"]
                    g1_calls += 1
                    g1_sec += gl_inter["seconds_total"]
                    g1_pt += gl_inter["prompt_tokens"] or 0
                    g1_ct += gl_inter["completion_tokens"] or 0
                    g1_ret += gl_inter["retries"]
                else:
                    hid = hc["hand_ids"][0]
                    h_obj = next(h for h in s["hands"] if h["hand_id"] == hid)
                    geom_ctx = base.build_hand_geom_context(h_obj, gg)
                    gl_h = base.call_vlm(
                        gl_ep, gl_model, [Path(hc["roi_path"])],
                        base.PROMPT_HAND_SINGLE_NL + "\n\n" + geom_ctx, schema=None, is_glimmer=True, gpu_monitor_idx=args.gpu,
                    )
                    gl_peak_vram = max(gl_peak_vram, gl_h["peak_vram_gb"])
                    g1_blocks.append({"hand_id": hid, "nl": gl_h["cleaned"], "geom": h_obj["geom"], "quality_tier": h_obj["quality"]["tier"]})
                    g1_calls += 1
                    g1_sec += gl_h["seconds_total"]
                    g1_pt += gl_h["prompt_tokens"] or 0
                    g1_ct += gl_h["completion_tokens"] or 0
                    g1_ret += gl_h["retries"]

            g1_prompt, g1_cons = compile_hybrid_prompt(gl_face["parsed"], g1_blocks, interaction_nl=g1_inter_nl, use_geom=True, global_geom=gg)
            pipeline_results["G1"][pid] = {
                "pair_id": pid,
                "scenario": rp["scenario"],
                "face_struct": gl_face["parsed"],
                "face_raw": gl_face["raw"],
                "hand_nls": [x["nl"] for x in g1_blocks],
                "interaction_nl": g1_inter_nl,
                "consistency": g1_cons,
                "final_prompt": g1_prompt,
                "calls": g1_calls,
                "seconds_total": round(g1_sec, 3),
                "prompt_tokens": g1_pt,
                "completion_tokens": g1_ct,
                "retries": g1_ret,
            }
            print(
                f"[PIPE {idx:02d}/16 {sid}] Q4: {q4_rec['calls']}c/{q4_rec['seconds_total']:.2f}s (esc={q4_rec['consistency']['needs_glimmer_review']}) | "
                f"G1: {g1_calls}c/{g1_sec:.2f}s (teeth={gl_face['parsed']['teeth']}, lips={gl_face['parsed']['lips']})",
                flush=True,
            )
    finally:
        base.stop_server(gl_proc, gl_log)
        time.sleep(2.0)

    base.atomic_write(res_dir / "pipeline_Q0_Q4_G0_G1.json", json.dumps(pipeline_results, ensure_ascii=False, indent=2) + "\n")

    runtime_cost = {
        "gpu_index": args.gpu,
        "q4km_load_s": q4_load_s,
        "vram_before_gb": vram_before,
        "vram_resident_gb": vram_resident,
        "vram_peak_gb": peak_vram,
        "vram_q4km_resident_delta_gb": round(vram_resident - vram_before, 3),
        "vram_q4km_peak_delta_gb": round(peak_vram - vram_before, 3),
        "glimmer_load_s": gl_load_s,
        "glimmer_vram_before_gb": gl_vram_before,
        "glimmer_vram_resident_gb": gl_vram_resident,
        "glimmer_vram_peak_gb": gl_peak_vram,
        "vram_glimmer_resident_delta_gb": round(gl_vram_resident - gl_vram_before, 3),
        "vram_glimmer_peak_delta_gb": round(gl_peak_vram - gl_vram_before, 3),
        "glimmer_model_size_gb": 31.65,
        "content_sha_cache_demo": {
            "unique_targets": len(q4_sha_cache),
            "total_pairs": len(samples),
        },
        "selected_optimal_local_config": {
            "face": "F4 (1.8x Head ROI Structured JSON + SDPose eye-line roll tilt calibration)",
            "hand": "H5_nl (2.2x Context Crop + Short Natural Language + SDPose Geometry) & H4_geom (H3 Interaction ROI NL)",
            "reason": "Empirical Group 1 & 2 results showed F4 achieved 16/16 teeth & 16/16 lips (vs F5 5/16 teeth due to 11/16 unknown), while H5_nl & H4 dramatically outperformed 9-field Hand JSON H3/H5_json which suffered enum collapse.",
        },
    }
    base.atomic_write(res_dir / "runtime_cost_main.json", json.dumps(runtime_cost, ensure_ascii=False, indent=2) + "\n")

    print("\n=== VISUAL TOKEN BUDGET SWEEP (1024 vs 512 vs 256) ===", flush=True)
    run_token_budget_sweep_nl_and_face(samples, args.gpu, res_dir / "token_budget_sweep.json", logs_dir)
    print("\nSTAGE1_PART2_DONE", flush=True)


if __name__ == "__main__":
    main()
