#!/usr/bin/env python3
"""Build strict D2 (default low) vs D2_xhigh controlled A/B comparison report (JSON + Markdown + Interactive HTML).

Strictly read-only on `results/D2` and `results/D2_xhigh` — NEVER reads `dry_run_audit/`.
Covers:
  - Prompt/Schema/12-image SHA256 parity audit & wire-level `reasoning_effort=xhigh` verification
  - Hand, finger_separation, face, and overall_naturalness score distributions
  - Finger adhesion/fusion recall, normal closed-finger FP rate, whole-body deformity recall & false elimination rate
  - severe_review trigger rate & per-candidate score deltas (highlighting every changed score & every FP/FN)
  - Compute cost (latency, input/output/total tokens, wire reasoning characters)
  - Standalone Chinese interactive HTML workbench with original images, local 2x hand & face crops, side-by-side
    scores, raw critiques, reasoning trace preview, and change/error filters.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_pilot_batch1_report as b1

DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
BATCH1_TASKS = ("Task_002", "Task_007")


def collect_distributions_and_wire(out_root: Path, arm: str, tasks: Sequence[str]) -> dict[str, Any]:
    on_scores: Counter = Counter()
    hand_scores: Counter = Counter()
    fs_scores: Counter = Counter()
    face_scores: Counter = Counter()
    hand_errs: Counter = Counter()
    sr_statuses: Counter = Counter()
    wire_xhigh_ok = 0
    wire_r_chars: list[int] = []
    out_toks: list[int] = []
    in_toks: list[int] = []
    parity_ok = 0
    total = 0

    for tid in tasks:
        tdir = out_root / "results" / arm / tid
        if not tdir.exists():
            continue
        for p in sorted(tdir.glob("*_run1.json")):
            total += 1
            rec = json.loads(p.read_text(encoding="utf-8"))
            u = rec.get("usage") or {}
            out_toks.append(int(u.get("output_tokens") or 0))
            in_toks.append(int(u.get("input_tokens") or 0))
            wv = rec.get("wire_verification") or {}
            if wv.get("xhigh_verified_on_wire"):
                wire_xhigh_ok += 1
            if "reasoning_chars" in wv:
                wire_r_chars.append(int(wv["reasoning_chars"]))
            if rec.get("baseline_parity_verified"):
                parity_ok += 1
            parsed = rec.get("parsed")
            if not isinstance(parsed, Mapping) or not rec.get("protocol_valid"):
                continue
            on_scores[str(parsed["overall_naturalness"]["score"])] += 1
            sr_statuses[str(parsed["severe_review"]["status"])] += 1
            for h in parsed["hands"]:
                hand_scores[str(h["score"])] += 1
                fs = h["attributes"]["finger_separation"]
                fs_scores[str(fs["score"]) if fs["evaluable"] else "null"] += 1
                hand_errs[str(h["diagnosis"]["error_type"])] += 1
            for f in parsed["faces"]:
                face_scores[str(f["score"])] += 1

    return {
        "total_files": total,
        "parity_verified_count": parity_ok,
        "wire_xhigh_verified_count": wire_xhigh_ok,
        "mean_reasoning_chars": round(sum(wire_r_chars) / len(wire_r_chars), 1) if wire_r_chars else None,
        "total_reasoning_chars": sum(wire_r_chars) if wire_r_chars else None,
        "mean_input_tokens": round(sum(in_toks) / len(in_toks)) if in_toks else None,
        "mean_output_tokens": round(sum(out_toks) / len(out_toks)) if out_toks else None,
        "total_output_tokens": sum(out_toks) if out_toks else None,
        "overall_naturalness_dist": dict(sorted(on_scores.items())),
        "severe_review_dist": dict(sorted(sr_statuses.items())),
        "hand_score_dist": dict(sorted(hand_scores.items())),
        "finger_separation_dist": dict(sorted(fs_scores.items())),
        "hand_error_type_dist": dict(sorted(hand_errs.items())),
        "face_score_dist": dict(sorted(face_scores.items())),
    }


def compute_score_deltas(d2: Mapping[str, Any], xh: Mapping[str, Any], tasks: Sequence[str]) -> list[dict[str, Any]]:
    deltas: list[dict[str, Any]] = []
    for tid in tasks:
        for cid in sorted(d2["per_task"][tid].keys()):
            r1 = d2["per_task"][tid][cid]
            r2 = xh["per_task"][tid][cid]
            # Overall naturalness delta
            s1 = (r1.get("overall_naturalness") or {}).get("score")
            s2 = (r2.get("overall_naturalness") or {}).get("score")
            dec1 = (r1.get("overall_naturalness") or {}).get("decision")
            dec2 = (r2.get("overall_naturalness") or {}).get("decision")
            if s1 != s2 or dec1 != dec2:
                deltas.append({
                    "task_id": tid, "candidate_id": cid, "region": "whole_body", "metric": "overall_naturalness",
                    "ref_label": r1.get("ref_whole_body"),
                    "d2_val": f"{s1} ({dec1})", "xhigh_val": f"{s2} ({dec2})",
                    "d2_ev": (r1.get("overall_naturalness") or {}).get("evidence", ""),
                    "xhigh_ev": (r2.get("overall_naturalness") or {}).get("evidence", ""),
                })
            # Faces delta
            for rid in ("p1:face", "p2:face"):
                f1 = (r1.get("faces") or {}).get(rid) or {}
                f2 = (r2.get("faces") or {}).get(rid) or {}
                if f1.get("score") != f2.get("score"):
                    deltas.append({
                        "task_id": tid, "candidate_id": cid, "region": rid, "metric": "face_score",
                        "ref_label": "—", "d2_val": str(f1.get("score")), "xhigh_val": str(f2.get("score")),
                        "d2_ev": f1.get("evidence", ""), "xhigh_ev": f2.get("evidence", ""),
                    })
            # Hands & finger_separation delta
            for rid in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand"):
                h1 = (r1.get("hands") or {}).get(rid) or {}
                h2 = (r2.get("hands") or {}).get(rid) or {}
                if h1.get("score") != h2.get("score") or h1.get("error_type") != h2.get("error_type"):
                    deltas.append({
                        "task_id": tid, "candidate_id": cid, "region": rid, "metric": "hand_score",
                        "ref_label": h1.get("ref_label"),
                        "d2_val": f"{h1.get('score')} ({h1.get('error_type')})",
                        "xhigh_val": f"{h2.get('score')} ({h2.get('error_type')})",
                        "d2_ev": h1.get("evidence", ""), "xhigh_ev": h2.get("evidence", ""),
                    })
                fs1 = h1.get("finger_separation") or {}
                fs2 = h2.get("finger_separation") or {}
                v1 = fs1.get("score") if fs1.get("evaluable") else "null"
                v2 = fs2.get("score") if fs2.get("evaluable") else "null"
                if v1 != v2:
                    deltas.append({
                        "task_id": tid, "candidate_id": cid, "region": rid, "metric": "finger_separation",
                        "ref_label": h1.get("ref_label"),
                        "d2_val": str(v1), "xhigh_val": str(v2),
                        "d2_ev": fs1.get("evidence", ""), "xhigh_ev": fs2.get("evidence", ""),
                    })
    return deltas


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>V3 Glimmer 1.5 30B Q8_0 严格对照：默认 low vs reasoning_effort=xhigh（16图）</title>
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
main { padding:18px 20px 60px; max-width:1840px; margin:0 auto; }
.section { display:none; } .section.active { display:block; }
.card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:16px; }
.card h2 { margin:0 0 10px; font-size:14.5px; } .card h3 { margin:0 0 8px; font-size:13.5px; color:var(--accent); }
table { width:100%; border-collapse:collapse; font-size:12px; }
th, td { border:1px solid var(--border); padding:6px 8px; text-align:left; vertical-align:top; }
th { background:#162033; color:#cbd5e1; }
.num { text-align:right; font-variant-numeric:tabular-nums; }
.badge { display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:600; margin-right:4px; }
.b-good { background:rgba(34,197,94,0.2); color:#86efac; border:1px solid rgba(34,197,94,0.45); }
.b-bad { background:rgba(239,68,68,0.22); color:#fca5a5; border:1px solid rgba(239,68,68,0.45); }
.b-warn { background:rgba(245,158,11,0.22); color:#fcd34d; border:1px solid rgba(245,158,11,0.45); }
.b-info { background:rgba(56,189,248,0.18); color:#7dd3fc; border:1px solid rgba(56,189,248,0.45); }
.b-chg { background:rgba(168,85,247,0.26); color:#e9d5ff; border:1px solid rgba(168,85,247,0.55); }
.grid-4 { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; align-items:start; }
.grid-2 { display:grid; grid-template-columns:repeat(2,1fr); gap:12px; align-items:start; }
.img-box { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px; text-align:center; }
.img-box .cap { font-size:11.5px; color:var(--muted); margin-bottom:6px; font-weight:600; }
.img-box img { max-width:100%; height:auto; border-radius:4px; cursor:zoom-in; display:block; margin:0 auto; }
.hand-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }
.hand-card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px; }
.hand-card.changed { border-color:#a855f7; box-shadow:0 0 0 1px rgba(168,85,247,0.5); }
.hand-card img { max-width:100%; max-height:190px; object-fit:contain; border-radius:4px; display:block; margin:6px auto; cursor:zoom-in; }
.trace-box { background:#090f1d; border:1px solid var(--border); border-radius:8px; padding:10px; max-height:240px; overflow:auto; white-space:pre-wrap; font-family:Consolas,monospace; font-size:11.5px; color:#cbd5e1; }
#lb { position:fixed; inset:0; background:rgba(2,6,23,0.92); z-index:200; display:none; align-items:center; justify-content:center; flex-direction:column; padding:20px; }
#lb img { max-width:94vw; max-height:86vh; border-radius:6px; }
</style>
</head>
<body>
<header>
  <h1>V3 Glimmer 1.5 30B Q8_0 严格对照：D2（默认 low）vs D2_xhigh（reasoning_effort=xhigh）</h1>
  <div class="tabs">
    <button class="tab-btn active" onclick="sw('sum',this)">核心指标与分布对照</button>
    <button class="tab-btn" onclick="sw('insp',this)">逐图并排审阅（16张）</button>
    <button class="tab-btn" onclick="sw('chg',this)">全部评分变化（Δ）</button>
    <button class="tab-btn" onclick="sw('err',this)">误判与漏检全清单</button>
  </div>
</header>
<main>
  <section id="tab-sum" class="section active"></section>
  <section id="tab-insp" class="section"></section>
  <section id="tab-chg" class="section"></section>
  <section id="tab-err" class="section"></section>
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
  if (id==="sum") rSum(); else if (id==="insp") rInsp(); else if (id==="chg") rChg(); else rErr();
}
function rSum() {
  const mkRow = (arm, label) => {
    const a = D.arms[arm], e = a.execution, fm = a.finger_separation_metrics, wm = a.whole_body_metrics, d = D.distributions[arm];
    const srTrig = 16 - (d.severe_review_dist.not_required || 0);
    return `<tr>
      <td><b>${label}</b><br><span class="badge b-good">🟢 实际模型送评</span></td>
      <td class="num">${e.valid_count}/${e.total_slots} (无效${e.invalid_count}) · 重试+${e.extra_retry_attempts}</td>
      <td class="num">${pct(fm.adhesion_or_fusion_recall)}<br>(TP:${fm.adhesion_tp} / FN:${fm.adhesion_fn} / Null:${fm.adhesion_null})</td>
      <td class="num">${pct(fm.normal_closed_fp_rate)}<br>(FP:${fm.normal_closed_fp} / TN:${fm.normal_closed_tn} / Null:${fm.normal_closed_null})</td>
      <td class="num">${pct(wm.deformity_recall)} (${wm.tp}/${wm.pos_total})<br>误淘汰: ${pct(wm.false_elimination_rate)} (${wm.fp}/${wm.neg_total})</td>
      <td class="num">${srTrig}/16<br><code>${esc(JSON.stringify(d.severe_review_dist))}</code></td>
      <td class="num">${e.mean_elapsed_s}s/张 (总${e.total_elapsed_s}s)<br>均输出 ${d.mean_output_tokens} / 均总 ${e.mean_tokens.toLocaleString()} tok<br>${d.mean_reasoning_chars != null ? `思考字符 ${d.mean_reasoning_chars}/张` : '服务器默认 low'}</td>
    </tr>`;
  };
  const distRows = ["overall_naturalness_dist","hand_score_dist","finger_separation_dist","face_score_dist","hand_error_type_dist"].map(k =>
    `<tr><td><b>${k}</b></td><td><code>${esc(JSON.stringify(D.distributions.D2[k]))}</code></td><td><code>${esc(JSON.stringify(D.distributions.D2_xhigh[k]))}</code></td></tr>`
  ).join("");
  document.getElementById("tab-sum").innerHTML = `
    <div class="card">
      <h2>严格控制变量对照总表（Task_002 + Task_007，共 16 张候选 / 64 只手 / 32 张脸）</h2>
      <p style="color:#94a3b8;font-size:12px">
        严格一致校验：D2_xhigh 输入一致性通过 <b>${D.distributions.D2_xhigh.parity_verified_count}/16</b>（Prompt/Schema/12图 SHA256 与 D2 逐字节一致）｜
        Wire 抓包验证 <code>reasoning.effort="xhigh"</code> 生效：<b>${D.distributions.D2_xhigh.wire_xhigh_verified_count}/16</b>｜
        全部评分变化项：<b>${D.score_deltas.length}</b> 处。
      </p>
      <table><thead><tr><th>实验组</th><th>有效与重试</th><th>指缝粘连/融合召回</th><th>正常并指误判率</th><th>整图畸形召回 / 误淘汰</th><th>复核触发率</th><th>计算成本（耗时 / Token / 思考长度）</th></tr></thead>
      <tbody>${mkRow("D2","D2 基线 (server default low)")}${mkRow("D2_xhigh","D2_xhigh (reasoning_effort=xhigh)")}</tbody></table>
    </div>
    <div class="card">
      <h3>评分与缺陷类型分布对比</h3>
      <table><thead><tr><th>分布维度</th><th>D2 基线 (low)</th><th>D2_xhigh (xhigh)</th></tr></thead><tbody>${distRows}</tbody></table>
    </div>`;
}
function rInsp() {
  const t = D.tasks.find(x=>x.anon_task_id===curT), c = t.candidates[curC];
  const rL = D.arms.D2.per_task[curT][curC], rH = D.arms.D2_xhigh.per_task[curT][curC];
  const wire = D.wire_by_cand?.[curT]?.[curC] || {};
  const tBtns = D.tasks.map(x=>`<button class="pill-btn ${x.anon_task_id===curT?'active':''}" onclick="curT='${x.anon_task_id}';curC='${x.read_order[0]}';rInsp()">${x.anon_task_id} (${esc(x.title_zh)})</button>`).join("");
  const cBtns = t.read_order.map(id=>{
    const hasChg = D.score_deltas.some(d=>d.task_id===curT && d.candidate_id===id);
    return `<button class="pill-btn ${id===curC?'active':''}" onclick="curC='${id}';rInsp()">${id}${hasChg?' ✨':''}</button>`;
  }).join("");
  const handOrder = [["07_cand_p1_left_hand","p1:left_hand"],["08_cand_p1_right_hand","p1:right_hand"],["09_cand_p2_left_hand","p2:left_hand"],["10_cand_p2_right_hand","p2:right_hand"]];
  const handCards = handOrder.map(([sk,rid])=>{
    const h1 = rL.hands?.[rid] || {}, h2 = rH.hands?.[rid] || {};
    const fs1 = h1.finger_separation || {}, fs2 = h2.finger_separation || {};
    const v1 = fs1.evaluable ? fs1.score : 'null', v2 = fs2.evaluable ? fs2.score : 'null';
    const chg = (h1.score !== h2.score) || (v1 !== v2) || (h1.error_type !== h2.error_type);
    const refL = h1.ref_label || "—", refN = h1.ref_note || "";
    return `<div class="hand-card ${chg?'changed':''}">
      <div><b>${rid}</b> <span class="badge b-warn">盲标:${esc(refL)}</span> ${chg?'<span class="badge b-chg">评分变化</span>':''}</div>
      ${c.hands_2x[sk] ? `<img src="${c.hands_2x[sk]}" onclick="lb(this.src,'${curT} ${curC} ${rid} (2x)')" />` : '缺失'}
      <div style="font-size:11px;color:#94a3b8;margin-bottom:6px">盲标备注：${esc(refN||'—')}</div>
      <div><b>D2 (low)</b>：手分=<b>${h1.score??'null'}</b> · 指缝=<b>${v1}</b> · <code>${esc(h1.error_type)}</code> (${esc(h1.match_status)})<br><span style="color:#94a3b8">${esc(fs1.evidence||'')}</span></div>
      <hr style="border:0;border-top:1px solid #283548;margin:6px 0">
      <div><b>D2_xhigh</b>：手分=<b>${h2.score??'null'}</b> · 指缝=<b>${v2}</b> · <code>${esc(h2.error_type)}</code> (${esc(h2.match_status)})<br><span style="color:#94a3b8">${esc(fs2.evidence||'')}</span></div>
    </div>`;
  }).join("");
  const faceRows = ["p1:face","p2:face"].map(rid=>{
    const f1 = rL.faces?.[rid] || {}, f2 = rH.faces?.[rid] || {};
    const chg = f1.score !== f2.score;
    return `<tr><td><b>${rid}</b> ${chg?'<span class="badge b-chg">变化</span>':''}</td>
      <td>分=${f1.score} · ${esc(f1.evidence||'')}</td><td>分=${f2.score} · ${esc(f2.evidence||'')}</td></tr>`;
  }).join("");
  document.getElementById("tab-insp").innerHTML = `
    <div class="card"><div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px">${tBtns}</div><div style="display:flex;gap:8px;flex-wrap:wrap">${cBtns}</div></div>
    <div class="card">
      <h3>一、标准四图对照（目标 GT B 与骨架仅人工审查，两组输入图均严格一致且不含 GT/骨架）</h3>
      <div class="grid-4">
        <div class="img-box"><div class="cap">1. Source A</div><img src="${t.source_img}" onclick="lb(this.src,'Source A')" /></div>
        <div class="img-box"><div class="cap">2. 目标 GT B (仅人工)</div>${t.target_gt_img ? `<img src="${t.target_gt_img}" onclick="lb(this.src,'Target GT B')" />` : '缺失'}</div>
        <div class="img-box"><div class="cap">3. 目标骨架 B (仅人工)</div>${t.target_pose_img ? `<img src="${t.target_pose_img}" onclick="lb(this.src,'Target Pose B')" />` : '缺失'}</div>
        <div class="img-box"><div class="cap">4. 生成完整图 (${curC})</div><img src="${c.full_img}" onclick="lb(this.src,'Full ${curC}')" /></div>
      </div>
    </div>
    <div class="card">
      <h3>二、整图自然度与同一会话复核对照（盲标：<code>${esc(rL.ref_whole_body||'—')}</code> ${esc(rL.ref_whole_body_note||'')}）</h3>
      <table><thead><tr><th>实验组</th><th>整体评分与决策</th><th>整图证据</th><th>severe_review</th><th>耗时 / 输出Token / Wire 思考字符</th></tr></thead><tbody>
        <tr><td><b>D2 (low)</b></td><td>${rL.overall_naturalness?.score} / <b>${esc(rL.overall_naturalness?.decision)}</b></td><td>${esc(rL.overall_naturalness?.evidence)}</td><td><span class="badge b-info">${esc(rL.severe_review?.status)}</span> ${esc(rL.severe_review?.region)} · ${esc(rL.severe_review?.evidence)}</td><td>${rL.elapsed_s}s / ${rL.tokens} total</td></tr>
        <tr><td><b>D2_xhigh</b></td><td>${rH.overall_naturalness?.score} / <b>${esc(rH.overall_naturalness?.decision)}</b></td><td>${esc(rH.overall_naturalness?.evidence)}</td><td><span class="badge b-info">${esc(rH.severe_review?.status)}</span> ${esc(rH.severe_review?.region)} · ${esc(rH.severe_review?.evidence)}</td><td>${rH.elapsed_s}s / ${rH.tokens} total / wire xhigh=${wire.xhigh_verified_on_wire} (${wire.reasoning_chars||0} chars)</td></tr>
      </tbody></table>
    </div>
    <div class="card"><h3>三、四只手 2× 放大裁图与两组评分对照（紫色高亮为发生变化的手）</h3><div class="hand-grid">${handCards}</div></div>
    <div class="card">
      <h3>四、两张人脸评分与评语对照</h3>
      <div class="grid-2" style="margin-bottom:8px">
        <div class="img-box"><div class="cap">P1 源脸 vs 生成脸</div><div style="display:flex;gap:8px;justify-content:center">${c.faces['03_src_p1_face']?`<img style="max-height:140px" src="${c.faces['03_src_p1_face']}" />`:''}${c.faces['04_cand_p1_face']?`<img style="max-height:140px" src="${c.faces['04_cand_p1_face']}" />`:''}</div></div>
        <div class="img-box"><div class="cap">P2 源脸 vs 生成脸</div><div style="display:flex;gap:8px;justify-content:center">${c.faces['05_src_p2_face']?`<img style="max-height:140px" src="${c.faces['05_src_p2_face']}" />`:''}${c.faces['06_cand_p2_face']?`<img style="max-height:140px" src="${c.faces['06_cand_p2_face']}" />`:''}</div></div>
      </div>
      <table><thead><tr><th>人脸</th><th>D2 (low)</th><th>D2_xhigh (xhigh)</th></tr></thead><tbody>${faceRows}</tbody></table>
    </div>
    <div class="card"><h3>五、D2_xhigh 实际思考过程预览（Wire 实测 ${wire.reasoning_chars||0} 字符）</h3><div class="trace-box">${esc(wire.reasoning_preview_head || '（未捕获思考片段）')}${wire.reasoning_preview_tail ? '\n...\n' + esc(wire.reasoning_preview_tail) : ''}</div></div>`;
}
function rChg() {
  const rows = D.score_deltas.map(x=>`<tr>
    <td><a href="#" style="color:#38bdf8" onclick="curT='${x.task_id}';curC='${x.candidate_id}';sw('insp',document.querySelectorAll('.tab-btn')[1]);return false">${x.task_id} · ${x.candidate_id}</a></td>
    <td><b>${esc(x.region)}</b> · <code>${esc(x.metric)}</code></td>
    <td><span class="badge b-warn">${esc(x.ref_label||'—')}</span></td>
    <td><b>${esc(x.d2_val)}</b><br><span style="color:#94a3b8">${esc(x.d2_ev)}</span></td>
    <td><b>${esc(x.xhigh_val)}</b><br><span style="color:#94a3b8">${esc(x.xhigh_ev)}</span></td>
  </tr>`).join("");
  document.getElementById("tab-chg").innerHTML = `<div class="card"><h2>全部评分与判定变化清单（共 ${D.score_deltas.length} 处）</h2>
    <table><thead><tr><th>样本</th><th>部位与指标</th><th>盲标真值</th><th>D2 (low)</th><th>D2_xhigh (xhigh)</th></tr></thead><tbody>${rows || '<tr><td colspan="5">两组评分完全无变化</td></tr>'}</tbody></table></div>`;
}
function rErr() {
  const mk = (arm, lbl) => {
    const a = D.arms[arm];
    const br = a.discrepancies_whole_body.map(x=>`<tr><td>${x.task_id} · ${x.candidate_id}</td><td><span class="badge b-bad">${esc(x.type)}</span></td><td>${esc(x.ref_label)}<br><span style="color:#94a3b8">${esc(x.ref_note)}</span></td><td>${x.pred_score} (${esc(x.pred_decision)}) · ${esc(x.pred_evidence)}</td></tr>`).join("");
    const hr = a.discrepancies_hand.map(x=>`<tr><td>${x.task_id} · ${x.candidate_id} · ${x.region_id}</td><td><span class="badge b-warn">${esc(x.discrepancy_type)}</span></td><td>${esc(x.ref_label)}<br><span style="color:#94a3b8">${esc(x.ref_note)}</span></td><td>手分=${x.pred_hand_score} / 指缝=${x.pred_fs_evaluable?x.pred_fs_score:'null'} / ${esc(x.pred_error_type)}<br>${esc(x.pred_fs_evidence)}</td></tr>`).join("");
    return `<div class="card"><h2>${lbl} 误判与漏检清单（整图 ${a.discrepancies_whole_body.length} 例 · 手部 ${a.discrepancies_hand.length} 例）</h2>
      <table><thead><tr><th>样本</th><th>差异类型</th><th>盲标真值</th><th>模型判定与证据</th></tr></thead><tbody>${br || '<tr><td colspan="4">整图无差异</td></tr>'}${hr}</tbody></table></div>`;
  };
  document.getElementById("tab-err").innerHTML = mk("D2_xhigh", "D2_xhigh (reasoning_effort=xhigh)") + mk("D2", "D2 基线 (default low)");
}
rSum();
</script>
</body>
</html>
"""


def render_md(summary: Mapping[str, Any]) -> str:
    d2 = summary["arms"]["D2"]
    xh = summary["arms"]["D2_xhigh"]
    dd = summary["distributions"]["D2"]
    dx = summary["distributions"]["D2_xhigh"]
    deltas = summary["score_deltas"]

    def _row(lbl: str, a: Mapping[str, Any], d: Mapping[str, Any]) -> str:
        e, fm, wm = a["execution"], a["finger_separation_metrics"], a["whole_body_metrics"]
        sr_trig = 16 - int(d["severe_review_dist"].get("not_required", 0))
        return (
            f"| **{lbl}** | {e['valid_count']}/{e['total_slots']} (无效 {e['invalid_count']}, 重试 +{e['extra_retry_attempts']}) "
            f"| {fm['adhesion_or_fusion_recall']*100:.1f}% ({fm['adhesion_tp']}/{fm['adhesion_total']}, FN={fm['adhesion_fn']}, Null={fm['adhesion_null']}) "
            f"| {fm['normal_closed_fp_rate']*100:.1f}% ({fm['normal_closed_fp']}/{fm['normal_closed_total']}, Null={fm['normal_closed_null']}) "
            f"| {wm['deformity_recall']*100:.1f}% ({wm['tp']}/{wm['pos_total']}) / 误淘汰 {wm['false_elimination_rate']*100:.1f}% ({wm['fp']}/{wm['neg_total']}) "
            f"| {sr_trig}/16 | {e['mean_elapsed_s']}s / 输出 {d['mean_output_tokens']} / 总 {e['mean_tokens']:,} tok |"
        )

    lines = [
        "# V3 首批 16 图 Glimmer 1.5 30B Q8_0 推理强度严格对照报告（default low vs reasoning_effort=xhigh）",
        "",
        "## 一、控制变量与生效验证",
        "",
        "- **唯一变量**：`reasoning_effort` 由服务器默认 `low` 提升至 `xhigh`（`-c 'model_reasoning_effort=\"xhigh\"'`）。",
        f"- **输入一致性核验**：`{dx['parity_verified_count']}/16` 逐字节通过（Prompt SHA256、JSON Schema SHA256、12 张原像素图片 SHA256 与基线 `results/D2/` 完全一致）。",
        f"- **Wire 级生效证明**：`{dx['wire_xhigh_verified_count']}/16` 实际在 HTTP `/v1/responses` 请求体发出 `\"reasoning\": {{\"effort\": \"xhigh\"}}`，实际流式返回平均思考字符数 **{dx['mean_reasoning_chars']} 字符/张**（合计 {dx['total_reasoning_chars']:,} 字符），均输出 Token 由 `{dd['mean_output_tokens']}` 变为 `{dx['mean_output_tokens']}`，单张耗时由 `{d2['execution']['mean_elapsed_s']}s` 变为 `{xh['execution']['mean_elapsed_s']}s`。",
        "- **独立目录隔离**：基线位于 `results/D2/`，本组独立保存于 `results/D2_xhigh/`，未覆盖任何历史文件。",
        "",
        "## 二、核心指标对照（Task_002 + Task_007，16 候选 / 64 手 / 32 脸）",
        "",
        "| 实验组 | 协议有效与重试 | 指缝粘连/融合召回 | 正常并指误判率 | 整图畸形召回 / 误淘汰率 | 复核触发率 | 计算成本（均耗时 / 均输出 / 均总Token） |",
        "|---|---|---|---|---|---|---|",
        _row("D2 基线 (default low)", d2, dd),
        _row("D2_xhigh (xhigh)", xh, dx),
        "",
        "## 三、评分与缺陷分布对比",
        "",
        "| 维度 | D2 基线 (low) | D2_xhigh (xhigh) |",
        "|---|---|---|",
        f"| 整图自然度 (`overall_naturalness`, N=16) | `{dd['overall_naturalness_dist']}` | `{dx['overall_naturalness_dist']}` |",
        f"| 手部总分 (`hand_score`, N=64) | `{dd['hand_score_dist']}` | `{dx['hand_score_dist']}` |",
        f"| 指缝评分 (`finger_separation`, N=64) | `{dd['finger_separation_dist']}` | `{dx['finger_separation_dist']}` |",
        f"| 人脸总分 (`face_score`, N=32) | `{dd['face_score_dist']}` | `{dx['face_score_dist']}` |",
        f"| 手部缺陷类型 (`error_type`, N=64) | `{dd['hand_error_type_dist']}` | `{dx['hand_error_type_dist']}` |",
        f"| 同一会话复核 (`severe_review`, N=16) | `{dd['severe_review_dist']}` | `{dx['severe_review_dist']}` |",
        "",
        f"## 四、评分变化明细（共 {len(deltas)} 处）",
        "",
        "| 样本 | 部位 / 指标 | 盲标真值 | D2 (low) | D2_xhigh (xhigh) |",
        "|---|---|---|---|---|",
    ]
    if deltas:
        for x in deltas:
            lines.append(f"| `{x['task_id']} {x['candidate_id']}` | `{x['region']}` / `{x['metric']}` | `{x['ref_label']}` | `{x['d2_val']}`（{x['d2_ev']}） | `{x['xhigh_val']}`（{x['xhigh_ev']}） |")
    else:
        lines.append("| 无变化 | — | — | — | — |")

    lines += [
        "",
        f"## 五、D2_xhigh 误判与漏检清单（整图 {len(xh['discrepancies_whole_body'])} 例，手部 {len(xh['discrepancies_hand'])} 例）",
        "",
        "| 样本 | 差异类型 | 盲标真值 | D2_xhigh 判定与证据 |",
        "|---|---|---|---|",
    ]
    for x in xh["discrepancies_whole_body"]:
        lines.append(f"| `{x['task_id']} {x['candidate_id']}` | `{x['type']}` | `{x['ref_label']}` | score={x['pred_score']} (`{x['pred_decision']}`)：{x['pred_evidence']} |")
    for x in xh["discrepancies_hand"]:
        fs_v = x["pred_fs_score"] if x["pred_fs_evaluable"] else "null"
        lines.append(f"| `{x['task_id']} {x['candidate_id']} {x['region_id']}` | `{x['discrepancy_type']}` | `{x['ref_label']}` | 手分={x['pred_hand_score']} / 指缝=`{fs_v}` / `{x['pred_error_type']}`：{x['pred_fs_evidence']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--out-html", type=Path, default=None)
    args = ap.parse_args()

    blind_ref = json.loads((args.out_root / "data/v3_blind_visual_reference.json").read_text(encoding="utf-8"))
    idx = json.loads((args.out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    priv_map = json.loads((args.out_root / "private/task_anonymization_map.json").read_text(encoding="utf-8"))["by_anon_id"]

    a_d2 = b1.analyze_arm_batch1(out_root=args.out_root, arm="D2", tasks=BATCH1_TASKS, blind_ref=blind_ref)
    a_xh = b1.analyze_arm_batch1(out_root=args.out_root, arm="D2_xhigh", tasks=BATCH1_TASKS, blind_ref=blind_ref)
    dist_d2 = collect_distributions_and_wire(args.out_root, "D2", BATCH1_TASKS)
    dist_xh = collect_distributions_and_wire(args.out_root, "D2_xhigh", BATCH1_TASKS)
    deltas = compute_score_deltas(a_d2, a_xh, BATCH1_TASKS)

    summary = {
        "schema": "v3_pilot_batch1_d2_vs_d2_xhigh_ab_v1",
        "tasks": list(BATCH1_TASKS),
        "arms": {
            "D2": {k: v for k, v in a_d2.items() if k != "per_task"},
            "D2_xhigh": {k: v for k, v in a_xh.items() if k != "per_task"},
        },
        "distributions": {"D2": dist_d2, "D2_xhigh": dist_xh},
        "score_deltas": deltas,
    }
    eval_dir = args.out_root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "pilot_batch1_d2_vs_d2_xhigh_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (eval_dir / "pilot_batch1_d2_vs_d2_xhigh_report.md").write_text(render_md(summary), encoding="utf-8")

    # Build HTML payload
    wire_by_cand: dict[str, dict[str, Any]] = {}
    tasks_payload = []
    for tid in BATCH1_TASKS:
        t_entry = next(t for t in idx["tasks"] if t["anon_task_id"] == tid)
        tm = json.loads(Path(t_entry["manifest_path"]).read_text(encoding="utf-8"))
        priv = priv_map[tid]
        hr = priv.get("human_review_assets") or {}
        wire_by_cand[tid] = {}
        cands_out = {}
        for cid in tm["read_order"]:
            cm = tm["candidates"][cid]
            xp = args.out_root / "results/D2_xhigh" / tid / f"{cid}_run1.json"
            if xp.exists():
                wire_by_cand[tid][cid] = (json.loads(xp.read_text(encoding="utf-8")).get("wire_verification") or {})
            hands_2x = {}
            for sk in ("07_cand_p1_left_hand", "08_cand_p1_right_hand", "09_cand_p2_left_hand", "10_cand_p2_right_hand"):
                rm = cm["rois"].get(sk) or {}
                hands_2x[sk] = b1.encode_hand_2x_nearest(Path(rm["path"])) if (rm.get("available") and rm.get("path") and Path(rm["path"]).exists()) else None
            faces_img = {}
            for sk in ("03_src_p1_face", "04_cand_p1_face", "05_src_p2_face", "06_cand_p2_face"):
                rm = cm["rois"].get(sk) or {}
                faces_img[sk] = b1.encode_png_lossless(Path(rm["path"])) if (rm.get("available") and rm.get("path") and Path(rm["path"]).exists()) else None
            cands_out[cid] = {
                "full_img": b1.encode_display_image(Path(cm["full_path"]), max_side=880, quality=88),
                "hands_2x": hands_2x,
                "faces": faces_img,
            }
        gt_p, pose_p = hr.get("target_gt_path"), hr.get("target_pose_path")
        tasks_payload.append({
            "anon_task_id": tid, "title_zh": priv.get("title_zh", tid), "read_order": tm["read_order"],
            "source_img": b1.encode_display_image(Path(tm["references"]["source_path"]), max_side=780, quality=86),
            "target_gt_img": b1.encode_display_image(Path(gt_p), max_side=780, quality=86) if (gt_p and Path(gt_p).exists()) else None,
            "target_pose_img": b1.encode_display_image(Path(pose_p), max_side=780, quality=86) if (pose_p and Path(pose_p).exists()) else None,
            "candidates": cands_out,
        })

    payload = {
        "arms": {"D2": a_d2, "D2_xhigh": a_xh},
        "distributions": {"D2": dist_d2, "D2_xhigh": dist_xh},
        "score_deltas": deltas,
        "wire_by_cand": wire_by_cand,
        "tasks": tasks_payload,
    }
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    out_html = args.out_html or (eval_dir / "V3首批16图_D2默认_vs_D2_xhigh_对照工作台.html")
    out_html.write_text(HTML_TEMPLATE.replace("/*PAYLOAD*/", blob), encoding="utf-8")
    print(f"[OK] Built D2 vs D2_xhigh HTML workbench ({out_html.stat().st_size/1024/1024:.2f} MB): {out_html}", flush=True)


if __name__ == "__main__":
    main()
