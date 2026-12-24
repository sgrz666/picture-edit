#!/usr/bin/env python3
"""Build Batch 1 Small-Scale Pilot Analysis Report (JSON + Markdown) and Standalone Interactive HTML Workbench.

Strictly read-only on `results/` — NEVER reads or falls back to `dry_run_audit/`.
Explicitly tags every candidate and arm with real execution status badges:
  - 🟢 实际模型送评 (evaluated / eliminated / hold_uncertain)
  - 🔴 评分调用失败 (invalid)
  - ⚪ 尚未执行 / 额度阻断 (not_run)
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import v3_protocol as proto

DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
BATCH1_TASKS = ("Task_002", "Task_007")


def encode_png_lossless(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def encode_hand_2x_nearest(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) <= 220:
        im = im.resize((im.width * 2, im.height * 2), Image.Resampling.NEAREST)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def encode_display_image(path: Path, max_side: int = 900, quality: int = 88) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_arm_batch1(
    *,
    out_root: Path,
    arm: str,
    tasks: Sequence[str],
    blind_ref: Mapping[str, Any],
) -> dict[str, Any]:
    """Analyze real Stage 1 D-variant results for one arm (D1 or D2) on Batch 1 tasks."""
    idx = json.loads((out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    by_tid = {t["anon_task_id"]: json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8")) for t in idx["tasks"]}
    ref_tasks = blind_ref.get("tasks") or {}

    per_task: dict[str, dict[str, Any]] = {}
    # Call & validity stats
    total_slots = 0
    run_count = valid_count = invalid_count = not_run_count = 0
    retry_attempts_extra = 0
    elapsed_list: list[float] = []
    tokens_list: list[int] = []
    read_complete_count = 0
    invalid_records: list[dict[str, Any]] = []

    # Finger separation metrics (strictly on valid evaluated/eliminated/held records)
    adh_tp = adh_fn = adh_null = 0
    cls_fp = cls_tn = cls_null = 0
    sep_fp = sep_tn = sep_null = 0  # natural_separated false adhesion check
    occ_null = occ_scored = 0       # unassessable_occluded behavior check

    # Whole-body deformity metrics
    wb_tp = wb_fn = wb_fp = wb_tn = wb_hold_on_def = wb_hold_on_norm = 0

    # Severe review stats
    sr_counts = {"confirmed": 0, "dismissed": 0, "uncertain": 0, "not_required": 0}
    discrepancies_hand: list[dict[str, Any]] = []
    discrepancies_body: list[dict[str, Any]] = []

    for tid in tasks:
        tm = by_tid[tid]
        ref_t = ref_tasks.get(tid) or {}
        per_task[tid] = {}
        for cid in tm["read_order"]:
            total_slots += 1
            p = out_root / "results" / arm / tid / f"{cid}_run1.json"
            if not p.exists():
                not_run_count += 1
                per_task[tid][cid] = {
                    "exec_badge": "not_run",
                    "status": "not_run",
                    "protocol_valid": None,
                    "eligibility": None,
                    "overall_naturalness": None,
                    "severe_review": None,
                    "hands": {},
                    "faces": {},
                }
                continue

            run_count += 1
            rec = json.loads(p.read_text(encoding="utf-8"))
            attempt = int(rec.get("attempt") or 1)
            if attempt > 1:
                retry_attempts_extra += (attempt - 1)
            ok, errs = proto.evaluate_stage1_job_validity(
                rec, variant="D", anon_task_id=tid, candidate_id=cid, require_leakage_audit=True
            )
            el = float(rec.get("elapsed_s") or 0.0)
            tok = int((rec.get("usage") or {}).get("total_tokens") or 0)
            elapsed_list.append(el)
            tokens_list.append(tok)

            backend = rec.get("backend")
            if backend == "gemini_cli":
                n_read = int(rec.get("verified_read_images") or 0)
                n_exp = int(rec.get("expected_images") or 0)
            else:
                n_read = int(rec.get("attached_images") or 0)
                n_exp = int(rec.get("n_images") or 0)
            if n_exp > 0 and n_read == n_exp and int(rec.get("tool_errors") or 0) == 0:
                read_complete_count += 1

            if not ok:
                invalid_count += 1
                invalid_records.append({
                    "task_id": tid, "candidate_id": cid, "returncode": rec.get("returncode"),
                    "read": f"{n_read}/{n_exp}", "errors": errs, "attempt": attempt,
                })
                per_task[tid][cid] = {
                    "exec_badge": "invalid",
                    "status": "invalid",
                    "protocol_valid": False,
                    "validation_errors": errs,
                    "elapsed_s": el,
                    "tokens": tok,
                    "read": f"{n_read}/{n_exp}",
                    "eligibility": proto.classify_candidate_eligibility(rec.get("parsed"), variant="D", protocol_valid=False),
                    "overall_naturalness": (rec.get("parsed") or {}).get("overall_naturalness") if isinstance(rec.get("parsed"), Mapping) else None,
                    "severe_review": (rec.get("parsed") or {}).get("severe_review") if isinstance(rec.get("parsed"), Mapping) else None,
                    "hands": {},
                    "faces": {},
                }
                continue

            valid_count += 1
            parsed = rec["parsed"]
            elig = proto.classify_candidate_eligibility(parsed, variant="D", protocol_valid=True)
            on = parsed["overall_naturalness"]
            sr = parsed["severe_review"]
            sr_items = parsed.get("severe_review_items") or []
            sr_counts[sr["status"]] = sr_counts.get(sr["status"], 0) + 1

            # Whole-body evaluation vs blind ref
            ref_wb = (ref_t.get("whole_body") or {}).get(cid)
            ref_wb_note = (ref_t.get("whole_body_notes") or {}).get(cid, "")
            if ref_wb and ref_wb != "unassessable_body":
                is_ref_def = (ref_wb == "confirmed_whole_body_deformity")
                pred_elim = bool(elig["eliminated"])
                pred_hold = bool(elig["held_uncertain"])
                if is_ref_def:
                    if pred_elim:
                        wb_tp += 1
                    elif pred_hold:
                        wb_hold_on_def += 1
                        discrepancies_body.append({
                            "task_id": tid, "candidate_id": cid, "type": "whole_body_hold_on_deformity",
                            "ref_label": ref_wb, "ref_note": ref_wb_note,
                            "pred_decision": on["decision"], "pred_score": on["score"],
                            "pred_evidence": on["evidence"], "severe_review": sr,
                        })
                    else:
                        wb_fn += 1
                        discrepancies_body.append({
                            "task_id": tid, "candidate_id": cid, "type": "whole_body_FN_missed_deformity",
                            "ref_label": ref_wb, "ref_note": ref_wb_note,
                            "pred_decision": on["decision"], "pred_score": on["score"],
                            "pred_evidence": on["evidence"], "severe_review": sr,
                        })
                else:
                    if pred_elim:
                        wb_fp += 1
                        discrepancies_body.append({
                            "task_id": tid, "candidate_id": cid, "type": "whole_body_FP_false_elimination",
                            "ref_label": ref_wb, "ref_note": ref_wb_note,
                            "pred_decision": on["decision"], "pred_score": on["score"],
                            "pred_evidence": on["evidence"], "severe_review": sr,
                        })
                    elif pred_hold:
                        wb_hold_on_norm += 1
                        discrepancies_body.append({
                            "task_id": tid, "candidate_id": cid, "type": "whole_body_hold_on_normal",
                            "ref_label": ref_wb, "ref_note": ref_wb_note,
                            "pred_decision": on["decision"], "pred_score": on["score"],
                            "pred_evidence": on["evidence"], "severe_review": sr,
                        })
                    else:
                        wb_tn += 1

            # Per-hand evaluation vs blind ref
            hands_map: dict[str, Any] = {}
            for h in parsed["hands"]:
                rid = h["region_id"]
                fs = h["attributes"]["finger_separation"]
                fs_ev = bool(fs["evaluable"]) and fs["score"] is not None
                fs_sc = fs["score"] if fs_ev else None
                pred_adh = fs_ev and int(fs_sc) <= 2
                ref_fs = (ref_t.get("finger_separation") or {}).get(f"{cid}_{rid}")
                ref_fn = (ref_t.get("finger_notes") or {}).get(f"{cid}_{rid}", "")

                match_status = "ok"
                if ref_fs in ("narrow_adhesion", "fused_fingers"):
                    if not fs_ev:
                        adh_null += 1
                        match_status = "FN_via_null"
                    elif pred_adh:
                        adh_tp += 1
                        match_status = "TP"
                    else:
                        adh_fn += 1
                        match_status = "FN_scored_normal"
                    if match_status != "TP":
                        discrepancies_hand.append({
                            "task_id": tid, "candidate_id": cid, "region_id": rid,
                            "discrepancy_type": match_status,
                            "ref_label": ref_fs, "ref_note": ref_fn,
                            "pred_hand_score": h["score"], "pred_error_type": h["diagnosis"]["error_type"],
                            "pred_severe": h["diagnosis"]["severe_defect"],
                            "pred_fs_evaluable": fs_ev, "pred_fs_score": fs_sc,
                            "pred_fs_evidence": fs["evidence"],
                        })
                elif ref_fs == "normal_closed_fingers":
                    if not fs_ev:
                        cls_null += 1
                        match_status = "null_on_closed"
                    elif pred_adh:
                        cls_fp += 1
                        match_status = "FP_closed_as_adhesion"
                        discrepancies_hand.append({
                            "task_id": tid, "candidate_id": cid, "region_id": rid,
                            "discrepancy_type": match_status,
                            "ref_label": ref_fs, "ref_note": ref_fn,
                            "pred_hand_score": h["score"], "pred_error_type": h["diagnosis"]["error_type"],
                            "pred_severe": h["diagnosis"]["severe_defect"],
                            "pred_fs_evaluable": fs_ev, "pred_fs_score": fs_sc,
                            "pred_fs_evidence": fs["evidence"],
                        })
                    else:
                        cls_tn += 1
                        match_status = "TN_closed"
                elif ref_fs == "natural_separated":
                    if not fs_ev:
                        sep_null += 1
                        match_status = "null_on_separated"
                    elif pred_adh:
                        sep_fp += 1
                        match_status = "FP_separated_as_adhesion"
                        discrepancies_hand.append({
                            "task_id": tid, "candidate_id": cid, "region_id": rid,
                            "discrepancy_type": match_status,
                            "ref_label": ref_fs, "ref_note": ref_fn,
                            "pred_hand_score": h["score"], "pred_error_type": h["diagnosis"]["error_type"],
                            "pred_severe": h["diagnosis"]["severe_defect"],
                            "pred_fs_evaluable": fs_ev, "pred_fs_score": fs_sc,
                            "pred_fs_evidence": fs["evidence"],
                        })
                    else:
                        sep_tn += 1
                        match_status = "TN_separated"
                elif ref_fs == "unassessable_occluded":
                    if not fs_ev:
                        occ_null += 1
                        match_status = "TN_occluded_null"
                    else:
                        occ_scored += 1
                        match_status = "scored_on_occluded"
                        if pred_adh:
                            discrepancies_hand.append({
                                "task_id": tid, "candidate_id": cid, "region_id": rid,
                                "discrepancy_type": "FP_adhesion_on_occluded",
                                "ref_label": ref_fs, "ref_note": ref_fn,
                                "pred_hand_score": h["score"], "pred_error_type": h["diagnosis"]["error_type"],
                                "pred_severe": h["diagnosis"]["severe_defect"],
                                "pred_fs_evaluable": fs_ev, "pred_fs_score": fs_sc,
                                "pred_fs_evidence": fs["evidence"],
                            })

                hands_map[rid] = {
                    "score": h["score"],
                    "evaluable": h["evaluable"],
                    "visibility": h["visibility"],
                    "severe_defect": h["diagnosis"]["severe_defect"],
                    "error_type": h["diagnosis"]["error_type"],
                    "finger_count": h["observation"].get("extended_long_finger_count"),
                    "finger_separation": fs,
                    "evidence": h["evidence"],
                    "ref_label": ref_fs,
                    "ref_note": ref_fn,
                    "match_status": match_status,
                }

            faces_map = {
                f["region_id"]: {
                    "score": f["score"], "severe_defect": f["diagnosis"]["severe_defect"],
                    "error_type": f["diagnosis"]["error_type"], "evidence": f["evidence"],
                }
                for f in parsed["faces"]
            }

            per_task[tid][cid] = {
                "exec_badge": "real_evaluated",
                "status": "ok",
                "protocol_valid": True,
                "attempt": attempt,
                "elapsed_s": el,
                "tokens": tok,
                "read": f"{n_read}/{n_exp}",
                "eval_signature_sha12": (rec.get("eval_signature_sha256") or "")[:12],
                "prompt_text": rec.get("prompt_text", ""),
                "eligibility": elig,
                "overall_naturalness": on,
                "severe_review": sr,
                "severe_review_items": sr_items,
                "ref_whole_body": ref_wb,
                "ref_whole_body_note": ref_wb_note,
                "hands": hands_map,
                "faces": faces_map,
            }

    adh_total = adh_tp + adh_fn + adh_null
    cls_total = cls_fp + cls_tn + cls_null
    wb_pos_total = wb_tp + wb_fn + wb_hold_on_def
    wb_neg_total = wb_fp + wb_tn + wb_hold_on_norm

    return {
        "arm": arm,
        "status": "not_run" if run_count == 0 else ("all_invalid" if valid_count == 0 else "evaluated"),
        "execution": {
            "total_slots": total_slots,
            "run_count": run_count,
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "not_run_count": not_run_count,
            "extra_retry_attempts": retry_attempts_extra,
            "read_complete_count": read_complete_count,
            "mean_elapsed_s": round(sum(elapsed_list) / len(elapsed_list), 2) if elapsed_list else None,
            "total_elapsed_s": round(sum(elapsed_list), 2) if elapsed_list else None,
            "mean_tokens": round(sum(tokens_list) / len(tokens_list)) if tokens_list else None,
            "total_tokens": sum(tokens_list) if tokens_list else None,
            "invalid_records": invalid_records,
        },
        "finger_separation_metrics": {
            "adhesion_or_fusion_recall": round(adh_tp / adh_total, 4) if adh_total else None,
            "adhesion_tp": adh_tp, "adhesion_fn": adh_fn, "adhesion_null": adh_null, "adhesion_total": adh_total,
            "normal_closed_fp_rate": round(cls_fp / cls_total, 4) if cls_total else None,
            "normal_closed_fp": cls_fp, "normal_closed_tn": cls_tn, "normal_closed_null": cls_null, "normal_closed_total": cls_total,
            "natural_separated_fp": sep_fp, "natural_separated_tn": sep_tn, "natural_separated_null": sep_null,
            "occluded_marked_null": occ_null, "occluded_scored": occ_scored,
        },
        "whole_body_metrics": {
            "deformity_recall": round(wb_tp / wb_pos_total, 4) if wb_pos_total else None,
            "false_elimination_rate": round(wb_fp / wb_neg_total, 4) if wb_neg_total else None,
            "tp": wb_tp, "fn": wb_fn, "hold_on_deformity": wb_hold_on_def, "pos_total": wb_pos_total,
            "fp": wb_fp, "tn": wb_tn, "hold_on_normal": wb_hold_on_norm, "neg_total": wb_neg_total,
        },
        "severe_review_status_counts": sr_counts,
        "discrepancies_whole_body": discrepancies_body,
        "discrepancies_hand": discrepancies_hand,
        "per_task": per_task,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>V3 首批 16 图小规模视觉评分实测工作台（Task_002 & Task_007）</title>
<style>
:root { --bg:#0b1120; --panel:#111827; --card:#182235; --border:#283548; --text:#e5e7eb; --muted:#94a3b8; --accent:#38bdf8; }
* { box-sizing:border-box; }
body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); font-size:13px; line-height:1.5; }
header { position:sticky; top:0; z-index:50; background:rgba(11,17,32,0.96); border-bottom:1px solid var(--border); padding:12px 20px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
header h1 { margin:0; font-size:16px; color:#f8fafc; }
.tabs { display:flex; gap:8px; flex-wrap:wrap; }
.tab-btn, .pill-btn { background:var(--card); color:var(--text); border:1px solid var(--border); padding:6px 12px; border-radius:7px; cursor:pointer; font-size:12.5px; }
.tab-btn.active { background:var(--accent); color:#06131f; border-color:var(--accent); font-weight:700; }
.pill-btn.active { background:#1d4ed8; border-color:#60a5fa; color:#fff; font-weight:600; }
main { padding:18px 20px 60px; max-width:1820px; margin:0 auto; }
.section { display:none; } .section.active { display:block; }
.card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:16px; }
.card h2 { margin:0 0 10px; font-size:14.5px; } .card h3 { margin:0 0 8px; font-size:13.5px; color:var(--accent); }
table { width:100%; border-collapse:collapse; font-size:12px; }
th, td { border:1px solid var(--border); padding:6px 8px; text-align:left; vertical-align:top; }
th { background:#162033; color:#cbd5e1; }
.num { text-align:right; font-variant-numeric:tabular-nums; }
.badge { display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:600; margin-right:4px; }
.b-real { background:rgba(34,197,94,0.2); color:#86efac; border:1px solid rgba(34,197,94,0.45); }
.b-notrun { background:rgba(148,163,184,0.18); color:#cbd5e1; border:1px solid rgba(148,163,184,0.35); }
.b-bad { background:rgba(239,68,68,0.22); color:#fca5a5; border:1px solid rgba(239,68,68,0.45); }
.b-warn { background:rgba(245,158,11,0.22); color:#fcd34d; border:1px solid rgba(245,158,11,0.45); }
.grid-4 { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; align-items:start; }
.img-box { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px; text-align:center; }
.img-box .cap { font-size:11.5px; color:var(--muted); margin-bottom:6px; font-weight:600; }
.img-box img { max-width:100%; height:auto; border-radius:4px; cursor:zoom-in; display:block; margin:0 auto; }
.hand-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }
.hand-card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px; }
.hand-card img { max-width:100%; max-height:200px; object-fit:contain; border-radius:4px; display:block; margin:6px auto; cursor:zoom-in; }
.prompt-box { background:#090f1d; border:1px solid var(--border); border-radius:8px; padding:10px; max-height:360px; overflow:auto; white-space:pre-wrap; font-family:Consolas,monospace; font-size:11.5px; }
#lb { position:fixed; inset:0; background:rgba(2,6,23,0.92); z-index:200; display:none; align-items:center; justify-content:center; flex-direction:column; padding:20px; }
#lb img { max-width:94vw; max-height:86vh; border-radius:6px; }
</style>
</head>
<body>
<header>
  <h1>V3 首批 16 图小规模视觉评分实测工作台（仅真实模型结果 · 绝不混入干跑模拟）</h1>
  <div class="tabs">
    <button class="tab-btn active" onclick="sw('sum',this)">实测总览与指标</button>
    <button class="tab-btn" onclick="sw('insp',this)">逐图并排审阅（16张）</button>
    <button class="tab-btn" onclick="sw('disc',this)">盲标不一致案例全清单</button>
  </div>
</header>
<main>
  <section id="tab-sum" class="section active"></section>
  <section id="tab-insp" class="section"></section>
  <section id="tab-disc" class="section"></section>
</main>
<div id="lb" onclick="this.style.display='none'"><img id="lbImg" /><div id="lbCap" style="margin-top:8px;color:#cbd5e1"></div></div>
<script>
const D = /*PAYLOAD*/;
let curT = D.tasks[0].anon_task_id, curC = D.tasks[0].read_order[0];
const esc = s => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const pct = v => v == null ? "N/A" : (v * 100).toFixed(1) + "%";
function lb(src, cap) { document.getElementById("lbImg").src = src; document.getElementById("lbCap").textContent = cap; document.getElementById("lb").style.display = "flex"; }
function sw(id, btn) {
  document.querySelectorAll(".tab-btn").forEach(b=>b.classList.remove("active")); btn.classList.add("active");
  document.querySelectorAll(".section").forEach(s=>s.classList.remove("active")); document.getElementById("tab-"+id).classList.add("active");
  if (id==="sum") rSum(); else if (id==="insp") rInsp(); else rDisc();
}
function badge(st) {
  if (st==="real_evaluated" || st==="evaluated") return '<span class="badge b-real">🟢 实际模型送评</span>';
  if (st==="invalid") return '<span class="badge b-bad">🔴 评分调用失败</span>';
  return '<span class="badge b-notrun">⚪ 尚未执行/额度阻断</span>';
}
function rSum() {
  let rows = "";
  for (const arm of ["D1", "D2"]) {
    const a = D.arms[arm], e = a.execution, fm = a.finger_separation_metrics, wm = a.whole_body_metrics;
    rows += `<tr>
      <td><b>${arm}</b> ${badge(a.status)}</td>
      <td class="num">${e.valid_count}/${e.total_slots} 有效 · ${e.invalid_count} 无效 · ${e.not_run_count} 未跑 · 重试+${e.extra_retry_attempts}</td>
      <td class="num">${e.read_complete_count}/${e.run_count} 完整读图</td>
      <td class="num">${pct(fm.adhesion_or_fusion_recall)} (TP:${fm.adhesion_tp} / FN:${fm.adhesion_fn} / Null:${fm.adhesion_null} / N:${fm.adhesion_total})</td>
      <td class="num">${pct(fm.normal_closed_fp_rate)} (FP:${fm.normal_closed_fp} / TN:${fm.normal_closed_tn} / Null:${fm.normal_closed_null} / N:${fm.normal_closed_total})</td>
      <td class="num">${pct(wm.deformity_recall)} (TP:${wm.tp}/${wm.pos_total}) · 误淘汰:${pct(wm.false_elimination_rate)} (FP:${wm.fp}/${wm.neg_total})</td>
      <td class="num">${e.mean_elapsed_s ?? 'N/A'}s/张 (总${e.total_elapsed_s ?? 'N/A'}s)<br>${e.mean_tokens != null ? e.mean_tokens.toLocaleString() : 'N/A'} tok/张</td>
    </tr>`;
  }
  document.getElementById("tab-sum").innerHTML = `<div class="card">
    <h2>首批 16 张候选（Task_002 + Task_007）真实视觉评分汇总</h2>
    <p style="color:#94a3b8;font-size:12px">锁定版本：<code>${esc(D.lock_manifest?.git_commit_locked || '24b41a03')}</code> ｜ 阶段二排名：关闭 ｜ B/C 对照：未运行 ｜ 干跑数据：严格隔离未混入。</p>
    <table><thead><tr><th>组别与真实状态</th><th>调用与校验</th><th>完整读图</th><th>指缝异常/融合召回</th><th>正常并指误判率</th><th>整图畸形识别 / 误淘汰</th><th>耗时 / Token</th></tr></thead><tbody>${rows}</tbody></table>
  </div>`;
}
function rInsp() {
  const t = D.tasks.find(x=>x.anon_task_id===curT), c = t.candidates[curC];
  const d1 = D.arms.D1.per_task[curT][curC], d2 = D.arms.D2.per_task[curT][curC];
  const tBtns = D.tasks.map(x=>`<button class="pill-btn ${x.anon_task_id===curT?'active':''}" onclick="curT='${x.anon_task_id}';curC='${x.read_order[0]}';rInsp()">${x.anon_task_id} (${esc(x.title_zh)})</button>`).join("");
  const cBtns = t.read_order.map(id=>`<button class="pill-btn ${id===curC?'active':''}" onclick="curC='${id}';rInsp()">${id}</button>`).join("");
  const handOrder = [["07_cand_p1_left_hand","p1:left_hand"],["08_cand_p1_right_hand","p1:right_hand"],["09_cand_p2_left_hand","p2:left_hand"],["10_cand_p2_right_hand","p2:right_hand"]];
  const handCards = handOrder.map(([sk,rid])=>{
    const h1 = d1.hands?.[rid], h2 = d2.hands?.[rid];
    const refL = (h2?.ref_label ?? h1?.ref_label ?? t.blind_ref?.finger_separation?.[`${curC}_${rid}`] ?? "—");
    const refN = (h2?.ref_note ?? h1?.ref_note ?? t.blind_ref?.finger_notes?.[`${curC}_${rid}`] ?? "");
    const fRow = (lbl, h) => h ? `<div><b>${lbl}</b>：总分=${h.score??'null'} · <code>${esc(h.error_type)}</code> · 指缝=<b>${h.finger_separation?.evaluable ? h.finger_separation.score : 'null'}</b> (${esc(h.match_status)})<br><span style="color:#94a3b8">${esc(h.finger_separation?.evidence||'')}</span></div>` : `<div><b>${lbl}</b>：⚪ 未执行</div>`;
    return `<div class="hand-card">
      <div><b>${rid}</b> · 盲标：<span class="badge b-warn">${esc(refL)}</span></div>
      ${c.hands_2x[sk] ? `<img src="${c.hands_2x[sk]}" onclick="lb(this.src,'${curT} ${curC} ${rid} (2x)')" />` : '<div style="padding:20px;color:#94a3b8">缺失</div>'}
      <div style="font-size:11.5px;color:#cbd5e1;margin-bottom:6px">盲标备注：${esc(refN || '—')}</div>
      ${fRow("D1 Gemini", h1)}<hr style="border:0;border-top:1px solid #283548;margin:6px 0">${fRow("D2 Glimmer", h2)}
    </div>`;
  }).join("");
  document.getElementById("tab-insp").innerHTML = `
    <div class="card"><div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px">${tBtns}</div><div style="display:flex;gap:8px;flex-wrap:wrap">${cBtns}</div></div>
    <div class="card">
      <h3>一、标准四图对照（目标 GT B 与目标骨架 B 仅供人工审查，绝未传给模型）</h3>
      <div class="grid-4">
        <div class="img-box"><div class="cap">1. Source A <span class="badge b-real">传入模型</span></div><img src="${t.source_img}" onclick="lb(this.src,'Source A')" /></div>
        <div class="img-box"><div class="cap">2. 目标 GT B <span class="badge b-warn">仅人工审查</span></div>${t.target_gt_img ? `<img src="${t.target_gt_img}" onclick="lb(this.src,'Target GT B')" />` : '缺失'}</div>
        <div class="img-box"><div class="cap">3. 目标骨架 B <span class="badge b-warn">仅人工审查</span></div>${t.target_pose_img ? `<img src="${t.target_pose_img}" onclick="lb(this.src,'Target Pose B')" />` : '缺失'}</div>
        <div class="img-box"><div class="cap">4. 生成完整图 (${curC}) <span class="badge b-real">传入模型</span></div><img src="${c.full_img}" onclick="lb(this.src,'Full ${curC}')" /></div>
      </div>
    </div>
    <div class="card">
      <h3>二、整图畸形判定与同一会话复核对照（盲标：<code>${esc(t.blind_ref?.whole_body?.[curC] || '—')}</code> ${esc(t.blind_ref?.whole_body_notes?.[curC] || '')}）</h3>
      <table><thead><tr><th>模型</th><th>执行状态</th><th>整体评分与决策</th><th>整图证据</th><th>同一会话 severe_review</th><th>耗时/Token/读图</th></tr></thead><tbody>
        ${[["D1 Gemini",d1],["D2 Glimmer",d2]].map(([lbl,r])=>`<tr>
          <td><b>${lbl}</b></td><td>${badge(r.exec_badge)}</td>
          <td>${r.overall_naturalness ? `${r.overall_naturalness.score} / <b>${esc(r.overall_naturalness.decision)}</b>` : '—'}</td>
          <td>${esc(r.overall_naturalness?.evidence || '—')}</td>
          <td>${r.severe_review ? `<span class="badge b-warn">${esc(r.severe_review.status)}</span> ${esc(r.severe_review.region)} / ${esc(r.severe_review.error_type)}<br>${esc(r.severe_review.evidence)}` : '—'}</td>
          <td>${r.elapsed_s ?? '—'}s / ${r.tokens ?? '—'} / ${esc(r.read || '—')}</td>
        </tr>`).join("")}
      </tbody></table>
    </div>
    <div class="card"><h3>三、四只手 2× 放大裁图、指缝评分与证据对照</h3><div class="hand-grid">${handCards}</div></div>
    <div class="card"><h3>四、实际发送给 D2 Glimmer 的完整提示词（签名 ${esc(d2.eval_signature_sha12 || '—')}）</h3><div class="prompt-box">${esc(d2.prompt_text || '未执行')}</div></div>`;
}
function rDisc() {
  const mkTable = (arm) => {
    const a = D.arms[arm];
    const bRows = (a.discrepancies_whole_body||[]).map(x=>`<tr><td>${x.task_id} · ${x.candidate_id}</td><td><span class="badge b-bad">${esc(x.type)}</span></td><td>${esc(x.ref_label)}<br><span style="color:#94a3b8">${esc(x.ref_note)}</span></td><td>score=${x.pred_score} (${esc(x.pred_decision)})<br>${esc(x.pred_evidence)}</td></tr>`).join("");
    const hRows = (a.discrepancies_hand||[]).map(x=>`<tr><td>${x.task_id} · ${x.candidate_id} · ${x.region_id}</td><td><span class="badge b-warn">${esc(x.discrepancy_type)}</span></td><td>${esc(x.ref_label)}<br><span style="color:#94a3b8">${esc(x.ref_note)}</span></td><td>手分=${x.pred_hand_score} / 指缝=${x.pred_fs_evaluable?x.pred_fs_score:'null'} / ${esc(x.pred_error_type)}<br>${esc(x.pred_fs_evidence)}</td></tr>`).join("");
    return `<div class="card"><h2>${arm} 与盲标不一致案例清单（${badge(a.status)}）</h2>
      <h3>整图判定不一致（${a.discrepancies_whole_body.length} 例）</h3>
      <table><thead><tr><th>样本</th><th>差异类型</th><th>盲标真值</th><th>模型判定与证据</th></tr></thead><tbody>${bRows||'<tr><td colspan="4">无</td></tr>'}</tbody></table>
      <h3 style="margin-top:12px">手部指缝不一致（${a.discrepancies_hand.length} 例）</h3>
      <table><thead><tr><th>样本</th><th>差异类型</th><th>盲标真值</th><th>模型判定与证据</th></tr></thead><tbody>${hRows||'<tr><td colspan="4">无</td></tr>'}</tbody></table>
    </div>`;
  };
  document.getElementById("tab-disc").innerHTML = mkTable("D2") + mkTable("D1");
}
rSum();
</script>
</body>
</html>
"""


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    lines = [
        "# V3 首批 16 图小规模视觉评分实测报告（Task_002 & Task_007）",
        "",
        f"- 锁定提交：`{summary['lock_manifest'].get('git_commit_locked', '24b41a03')}`",
        "- 范围：`Task_002`（8 张）+ `Task_007`（8 张）= 16 张候选、64 只手；仅运行阶段一完整 V3（`D`），不运行 B/C、不运行阶段二、不启动 RL 训练。",
        "- 数据纯净声明：所有指标均仅来自 `results/` 真实模型回包，**严格不读取 `dry_run_audit/`**。",
        "",
        "## 一、执行与核心指标汇总",
        "",
        "| 组别 | 真实状态 | 有效/总计 | 完整读图 | 重试 | 指缝粘连/融合召回 | 正常并指误判率 | 整图畸形识别率 | 正常整图误淘汰率 | 均耗时 / 均 Token |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("D1", "D2"):
        a = summary["arms"][arm]
        e = a["execution"]
        fm = a["finger_separation_metrics"]
        wm = a["whole_body_metrics"]
        badge = "🟢 实际模型送评" if a["status"] == "evaluated" else ("🔴 全部无效" if a["status"] == "all_invalid" else "⚪ 额度阻断未执行")
        adh = f"{fm['adhesion_or_fusion_recall']*100:.1f}% ({fm['adhesion_tp']}/{fm['adhesion_total']}, FN={fm['adhesion_fn']}, Null={fm['adhesion_null']})" if fm["adhesion_or_fusion_recall"] is not None else "N/A"
        cls = f"{fm['normal_closed_fp_rate']*100:.1f}% ({fm['normal_closed_fp']}/{fm['normal_closed_total']}, Null={fm['normal_closed_null']})" if fm["normal_closed_fp_rate"] is not None else "N/A"
        wbr = f"{wm['deformity_recall']*100:.1f}% ({wm['tp']}/{wm['pos_total']})" if wm["deformity_recall"] is not None else "N/A"
        wbf = f"{wm['false_elimination_rate']*100:.1f}% ({wm['fp']}/{wm['neg_total']})" if wm["false_elimination_rate"] is not None else "N/A"
        cost = f"{e['mean_elapsed_s']}s / {e['mean_tokens']:,}" if e["mean_elapsed_s"] is not None else "N/A"
        lines.append(
            f"| **{arm}** | {badge} | {e['valid_count']}/{e['total_slots']} (无效 {e['invalid_count']}) | {e['read_complete_count']}/{e['run_count']} | +{e['extra_retry_attempts']} | {adh} | {cls} | {wbr} | {wbf} | {cost} |"
        )

    d2 = summary["arms"]["D2"]
    lines += [
        "",
        "## 二、D1 Gemini 阻断说明",
        "",
        "- `gemini-helium-high` 首张冒烟测试返回 `RESOURCE_EXHAUSTED (code 429): Individual quota reached. Resets in 56h31m56s.`，按规范立即中止，未擅自切换模型。",
        "",
        f"## 三、D2 Glimmer 与盲标不一致案例全清单（整图 {len(d2['discrepancies_whole_body'])} 例，手部 {len(d2['discrepancies_hand'])} 例）",
        "",
        "### 3.1 整图判定不一致",
        "",
        "| 样本 | 差异类型 | 盲标真值 | D2 Glimmer 判定与证据 |",
        "|---|---|---|---|",
    ]
    if d2["discrepancies_whole_body"]:
        for x in d2["discrepancies_whole_body"]:
            lines.append(f"| `{x['task_id']} {x['candidate_id']}` | `{x['type']}` | `{x['ref_label']}`（{x['ref_note']}） | score={x['pred_score']} / `{x['pred_decision']}`：{x['pred_evidence']} |")
    else:
        lines.append("| 无 | — | — | — |")

    lines += [
        "",
        "### 3.2 手部指缝判定不一致",
        "",
        "| 样本 | 差异类型 | 盲标真值 | D2 Glimmer 判定与指缝证据 |",
        "|---|---|---|---|",
    ]
    if d2["discrepancies_hand"]:
        for x in d2["discrepancies_hand"]:
            fs_v = x["pred_fs_score"] if x["pred_fs_evaluable"] else "null"
            lines.append(f"| `{x['task_id']} {x['candidate_id']} {x['region_id']}` | `{x['discrepancy_type']}` | `{x['ref_label']}`（{x['ref_note']}） | 手分={x['pred_hand_score']} / 指缝=`{fs_v}` / `{x['pred_error_type']}`：{x['pred_fs_evidence']} |")
    else:
        lines.append("| 无 | — | — | — |")

    lines += [
        "",
        "## 四、全量实验前已登记的 4 项代码整改（未在首批测试期间修改协议）",
        "",
        "1. 签名结果下游读取统一：使用运行清单绑定 Stage 1 / Stage 2 与 `evaluate_v3_benchmark.py`，彻底消除 `__sig_*` 新目录与固定 `results/D1/` 脱节。",
        "2. 异常回包校验补强：强制 `parsed` 为 JSON dict、合法明确 `backend`、读图/附件数严格绑定本次输入清单与 SHA。",
        "3. `dismissed` 复核结论同样禁止保留严重低分（`score <= 1`），与 `uncertain` 统一口径。",
        "4. 主 HTML 工作台增加 🟢 实际送评 / 🟠 干跑模拟 / ⚪ 尚未执行 / 🔴 调用失败 状态徽章，禁止无提示回退展示干跑板。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--out-html", type=Path, default=None)
    args = ap.parse_args()

    blind_ref = json.loads((args.out_root / "data/v3_blind_visual_reference.json").read_text(encoding="utf-8"))
    lock_p = args.out_root / "pilot_batch1_lock_manifest.json"
    lock_man = json.loads(lock_p.read_text(encoding="utf-8")) if lock_p.exists() else {}
    idx = json.loads((args.out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    priv_map = json.loads((args.out_root / "private/task_anonymization_map.json").read_text(encoding="utf-8"))["by_anon_id"]

    arms_analysis = {
        "D1": analyze_arm_batch1(out_root=args.out_root, arm="D1", tasks=BATCH1_TASKS, blind_ref=blind_ref),
        "D2": analyze_arm_batch1(out_root=args.out_root, arm="D2", tasks=BATCH1_TASKS, blind_ref=blind_ref),
    }
    summary = {
        "schema": "v3_pilot_batch1_summary_v1",
        "tasks": list(BATCH1_TASKS),
        "lock_manifest": lock_man,
        "dry_run_mixed": False,
        "arms": {k: {fk: fv for fk, fv in v.items() if fk != "per_task"} for k, v in arms_analysis.items()},
    }
    eval_dir = args.out_root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "pilot_batch1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (eval_dir / "pilot_batch1_report.md").write_text(render_markdown_report(summary), encoding="utf-8")

    # Build lightweight standalone HTML workbench for the 16 Batch 1 candidates
    tasks_payload = []
    for tid in BATCH1_TASKS:
        t_entry = next(t for t in idx["tasks"] if t["anon_task_id"] == tid)
        tm = json.loads(Path(t_entry["manifest_path"]).read_text(encoding="utf-8"))
        priv = priv_map[tid]
        hr = priv.get("human_review_assets") or {}
        cands_out = {}
        for cid in tm["read_order"]:
            cm = tm["candidates"][cid]
            hands_2x = {}
            for sk in ("07_cand_p1_left_hand", "08_cand_p1_right_hand", "09_cand_p2_left_hand", "10_cand_p2_right_hand"):
                rm = cm["rois"].get(sk) or {}
                hands_2x[sk] = encode_hand_2x_nearest(Path(rm["path"])) if (rm.get("available") and rm.get("path") and Path(rm["path"]).exists()) else None
            cands_out[cid] = {
                "full_img": encode_display_image(Path(cm["full_path"]), max_side=880, quality=88),
                "hands_2x": hands_2x,
            }
        gt_p, pose_p = hr.get("target_gt_path"), hr.get("target_pose_path")
        tasks_payload.append({
            "anon_task_id": tid,
            "title_zh": priv.get("title_zh", tid),
            "read_order": tm["read_order"],
            "source_img": encode_display_image(Path(tm["references"]["source_path"]), max_side=780, quality=86),
            "target_gt_img": encode_display_image(Path(gt_p), max_side=780, quality=86) if (gt_p and Path(gt_p).exists()) else None,
            "target_pose_img": encode_display_image(Path(pose_p), max_side=780, quality=86) if (pose_p and Path(pose_p).exists()) else None,
            "blind_ref": (blind_ref.get("tasks") or {}).get(tid) or {},
            "candidates": cands_out,
        })

    payload = {"lock_manifest": lock_man, "arms": arms_analysis, "tasks": tasks_payload}
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    out_html = args.out_html or (eval_dir / "V3首批16图小规模测试工作台_D2_Glimmer.html")
    out_html.write_text(HTML_TEMPLATE.replace("/*PAYLOAD*/", blob), encoding="utf-8")
    print(f"[OK] Built Batch 1 report & HTML ({out_html.stat().st_size/1024/1024:.2f} MB): {out_html}", flush=True)


if __name__ == "__main__":
    main()
