#!/usr/bin/env python3
"""Build standalone Chinese interactive HTML review workbench for V3 Pure Visual Quality & Finger Separation RL Reward.

Remediated for Gate 1 Review (Section 5):
  1. Strict 4-image side-by-side human review strip: Source A | Target GT B | Target Skeleton B | Generated Full,
     with explicit badges noting Target GT B & Target Skeleton B are NEVER sent to Gemini/Glimmer (and missing_reason if absent).
  2. Explicit separation between:
     (a) ROI Region Advantage Illustration (Canvas overlay on ROI bounding boxes — NOT training masks), and
     (b) Actual Spatial Training Masks (`masks.png`) & Group Spatial Advantage Map (`advantage.png`) with verified disk source or missing_reason.
  3. Actual per-arm Stage 2 comparison board actually sent to Gemini/Glimmer (including dynamically filtered boards
     when D1/D2 eliminates candidates), displaying exact `sent_candidate_ids`, `excluded_before_stage2`, `board_sha256`,
     and `eval_signature_sha256`.
  4. Transparent Overview table showing `arm_status` (`not_run` / `evaluated` / `all_invalid`), per-state counts,
     and dual archived vs revalidated V2 protocol validity with discrepancy notes.
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")


def encode_png_lossless(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def encode_display_image(path: Path, max_side: int = 960, quality: int = 88) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>双人 RL 奖励机制 V3 · 纯视觉质量评分与整图异常淘汰交互工作台</title>
<style>
:root {
  --bg: #0b1120; --panel: #111827; --card: #182235; --border: #283548;
  --text: #e5e7eb; --muted: #94a3b8; --accent: #38bdf8;
  --good: #22c55e; --warn: #f59e0b; --bad: #ef4444; --purple: #a78bfa;
}
* { box-sizing: border-box; }
body {
  margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  background: var(--bg); color: var(--text); font-size: 13px; line-height: 1.5;
}
header {
  position: sticky; top: 0; z-index: 50; background: rgba(11,17,32,0.96); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border); padding: 12px 20px;
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px; justify-content: space-between;
}
header h1 { margin: 0; font-size: 16px; color: #f8fafc; }
.tabs, .controls { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.tab-btn, select, .pill-btn {
  background: var(--card); color: var(--text); border: 1px solid var(--border);
  padding: 6px 12px; border-radius: 7px; cursor: pointer; font-size: 12.5px;
}
.tab-btn.active { background: var(--accent); color: #06131f; border-color: var(--accent); font-weight: 700; }
.pill-btn.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; font-weight: 600; }
main { padding: 18px 20px 60px; max-width: 1840px; margin: 0 auto; }
.section { display: none; }
.section.active { display: block; }
.card {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; margin-bottom: 16px;
}
.card h2 { margin: 0 0 10px; font-size: 14.5px; color: #f1f5f9; }
.card h3 { margin: 0 0 8px; font-size: 13.5px; color: var(--accent); }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { border: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top; }
th { background: #162033; color: #cbd5e1; font-weight: 600; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.badge {
  display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600;
  margin-right: 4px; margin-bottom: 2px;
}
.b-good { background: rgba(34,197,94,0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }
.b-bad { background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45); }
.b-warn { background: rgba(245,158,11,0.2); color: #fcd34d; border: 1px solid rgba(245,158,11,0.45); }
.b-info { background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }
.b-muted { background: rgba(148,163,184,0.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.3); }
.grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; align-items: start; }
.grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; align-items: start; }
.img-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center; }
.img-box .cap { font-size: 11.5px; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
.img-box img, .img-box canvas { max-width: 100%; height: auto; border-radius: 4px; cursor: zoom-in; display: block; margin: 0 auto; }
.missing-box { padding: 36px 10px; color: #94a3b8; font-size: 12px; border: 1px dashed var(--border); border-radius: 6px; }
.roi-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-top: 10px; }
.roi-tile { background: var(--card); border: 1px solid var(--border); border-radius: 6px; padding: 6px; text-align: center; }
.roi-tile img { max-width: 100%; max-height: 150px; object-fit: contain; border-radius: 4px; cursor: zoom-in; }
.prompt-box {
  background: #090f1d; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
  max-height: 420px; overflow: auto; white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-size: 11.5px; color: #cbd5e1;
}
.adv-pos { color: #4ade80; font-weight: 700; }
.adv-neg { color: #f87171; font-weight: 700; }
.adv-zero { color: #94a3b8; }
#lightbox {
  position: fixed; inset: 0; background: rgba(2,6,23,0.92); z-index: 200;
  display: none; align-items: center; justify-content: center; flex-direction: column; padding: 20px;
}
#lightbox img { max-width: 94vw; max-height: 86vh; border-radius: 6px; border: 1px solid var(--border); }
#lightbox .lb-cap { margin-top: 10px; color: #cbd5e1; font-size: 13px; }
</style>
</head>
<body>
<header>
  <h1>双人 RL 奖励机制 V3 · 纯视觉质量评分与整图异常淘汰工作台</h1>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('overview', this)">总览与11项验收指标</button>
    <button class="tab-btn" onclick="switchTab('inspector', this)">四图对照与空间优势审阅</button>
    <button class="tab-btn" onclick="switchTab('prompts', this)">实际输入图与完整提示词</button>
    <button class="tab-btn" onclick="switchTab('cases', this)">淘汰/粘连/误判/遮挡案例</button>
    <button class="tab-btn" onclick="switchTab('stage2', this)">各组实际送评排名板（3×3 vs 1×9）</button>
  </div>
  <div class="controls">
    <label>融合比例：
      <select id="schemeSelect" onchange="renderCurrent()">
        <option value="R2_70_30" selected>R2 (70/30 初始推荐)</option>
        <option value="R0_100_0">R0 (100/0 纯绝对)</option>
        <option value="R1_80_20">R1 (80/20)</option>
        <option value="R3_50_50">R3 (50/50)</option>
      </select>
    </label>
  </div>
</header>

<main>
  <section id="tab-overview" class="section active"></section>
  <section id="tab-inspector" class="section"></section>
  <section id="tab-prompts" class="section"></section>
  <section id="tab-cases" class="section"></section>
  <section id="tab-stage2" class="section"></section>
</main>

<div id="lightbox" onclick="this.style.display='none'">
  <img id="lbImg" src="" alt="" />
  <div class="lb-cap" id="lbCap"></div>
</div>

<script>
const DATA = /*PAYLOAD*/;
let curTab = "overview";
let curTask = DATA.tasks[0]?.anon_task_id || "";
let curCid = DATA.tasks[0]?.read_order[0] || "C01";
let curArmLeft = "A1";
let curArmRight = "D1";
let curPromptArm = "D1";
let curStage2Arm = "D1";
let curCaseFilter = "all";

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
function fmtPct(v) { return v == null ? "N/A" : (v * 100).toFixed(1) + "%"; }
function fmtVal(v) { return v == null ? "N/A" : String(v); }
function advCls(v) { return v > 1e-6 ? "adv-pos" : (v < -1e-6 ? "adv-neg" : "adv-zero"); }
function openLightbox(src, cap) {
  document.getElementById("lbImg").src = src;
  document.getElementById("lbCap").textContent = cap || "";
  document.getElementById("lightbox").style.display = "flex";
}
function switchTab(tab, btn) {
  curTab = tab;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
  document.getElementById("tab-" + tab).classList.add("active");
  renderCurrent();
}
function renderCurrent() {
  if (curTab === "overview") renderOverview();
  else if (curTab === "inspector") renderInspector();
  else if (curTab === "prompts") renderPrompts();
  else if (curTab === "cases") renderCases();
  else if (curTab === "stage2") renderStage2();
}

function renderOverview() {
  const sc = document.getElementById("schemeSelect").value;
  const mba = DATA.summary.metrics_by_arm || {};
  let rows = "";
  let discRows = "";
  for (const arm of DATA.summary.arms || []) {
    const m = mba[arm] || {};
    const st = m.state_counts || {};
    const fsComp = m.finger_separation_completeness || {};
    const adh = m.finger_adhesion_metrics || {};
    const cls = m.normal_closed_fingers_metrics || {};
    const sev = m.severe_error_metrics || {};
    const wb = m.whole_body_elimination_metrics || {};
    const cov = m.effective_training_region_coverage || {};
    const locPos = (m.local_severe_positive_advantage_by_scheme || {})[sc];
    const statusBadge = m.arm_status === "evaluated" ? `<span class="badge b-good">evaluated</span>` :
      (m.arm_status === "not_run" ? `<span class="badge b-muted">not_run</span>` : `<span class="badge b-bad">${esc(m.arm_status)}</span>`);
    rows += `<tr>
      <td><b>${arm}</b> ${statusBadge}<br><span class="badge b-info">${esc(m.meta?.model || "")}</span> ${esc(m.meta?.variant || "")}</td>
      <td>eval:${st.evaluated??0} / elim:${st.eliminated??0} / hold:${st.hold_uncertain??0}<br>invalid:${st.invalid??0} / not_run:${st.not_run??0}</td>
      <td class="num">归档:${esc(m.archived_protocol_valid_n)}<br>复检:${esc(m.revalidated_protocol_valid_n)}</td>
      <td class="num">${fmtVal(m.prompt_leakage_count)} / ${fmtVal(m.target_pose_input_count)}</td>
      <td class="num">${fmtPct(fsComp.rate)} (${fsComp.present ?? 0}/${fsComp.total ?? 0})</td>
      <td class="num">${fmtVal(m.eliminated_in_training_count)} / ${fmtVal(m.eliminated_affecting_group_stats_count)}</td>
      <td class="num">${fmtVal(locPos)} / ${fmtVal(m.extra_review_sessions_count)}</td>
      <td class="num">${fmtPct(adh.recall_incl_null_as_miss)} (TP:${fmtVal(adh.tp)}/FN:${fmtVal(adh.fn)}/Null:${fmtVal(adh.unevaluable_null)})</td>
      <td class="num">${fmtPct(cls.fp_rate)} (FP:${fmtVal(cls.fp)}/Null:${fmtVal(cls.unevaluable_null)})</td>
      <td class="num">${fmtPct(sev.precision)} / ${fmtPct(sev.recall)}<br>(n=${sev.evaluated_regions??0})</td>
      <td class="num">${fmtPct(cov.rate)} (${cov.active??0}/${cov.total??0})</td>
      <td class="num">${fmtVal(m.mean_group_elapsed_s_serial)}s / ${m.mean_group_tokens != null ? m.mean_group_tokens.toLocaleString() : 'N/A'}</td>
    </tr>`;
    for (const d of (m.protocol_valid_discrepancies || [])) {
      discRows += `<tr><td><b>${arm}</b></td><td>${esc(d.orig_task_id)} (${esc(d.anon_task_id)}) · ${esc(d.candidate_id)}</td>
        <td>归档=${d.archived_protocol_valid} vs 复检=${d.revalidated_protocol_valid}</td><td>${esc(d.explanation)}</td></tr>`;
    }
  }
  const refCov = DATA.summary.v3_reference_coverage;
  const refBlock = refCov ? `<div class="card"><h3>V3 盲评标注基准规模（独立图片数 vs 标注区域数）</h3>
    <p>独立图片数：<b>${refCov.independent_images}</b> ｜ 整图标注：<b>${refCov.whole_body_regions}</b> ｜ 手部指缝标注：<b>${refCov.hand_regions}</b> ｜ 合计标注区域：<b>${refCov.total_annotated_regions}</b></p>
    <p>整图分布：<code>${esc(JSON.stringify(refCov.whole_body_by_label))}</code> ｜ 指缝分布：<code>${esc(JSON.stringify(refCov.finger_separation_by_label))}</code></p></div>` : "";
  document.getElementById("tab-overview").innerHTML = `
    <div class="card">
      <h2>八组离线评测核心验收指标总表（当前融合：${esc(sc)}；阶段二板型：${esc(DATA.summary.s2_layout)}）</h2>
      <div style="overflow-x:auto">
        <table>
          <thead><tr>
            <th>组别与状态</th><th>候选状态分布</th><th>协议通过（归档/锁定复检）</th>
            <th>泄露 / 骨架</th><th>指缝完整率</th><th>淘汰入训/影响统计</th>
            <th>局部正优势 / 额外复核</th><th>指缝粘连召回</th><th>正常并指误判</th>
            <th>严重错误精确/召回</th><th>有效训练覆盖率</th><th>耗时 / Token</th>
          </tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>
    ${refBlock}
    ${discRows ? `<div class="card"><h3>历史基线协议校验差异透明记录（未修改历史原答）</h3>
      <table><thead><tr><th>组别</th><th>样本</th><th>差异</th><th>原因说明</th></tr></thead><tbody>${discRows}</tbody></table></div>` : ""}`;
}

function drawOverlayCanvas(canvasId, imgSrc, boxes, advMap, elig) {
  const cvs = document.getElementById(canvasId);
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const img = new Image();
  img.onload = () => {
    cvs.width = img.width; cvs.height = img.height;
    ctx.drawImage(img, 0, 0);
    if (elig?.eliminated || elig?.held_uncertain || elig?.invalid || elig?.status === "not_run") {
      ctx.fillStyle = elig?.eliminated ? "rgba(220,38,38,0.36)" : (elig?.invalid ? "rgba(168,85,247,0.34)" : "rgba(100,116,139,0.36)");
      ctx.fillRect(0, 0, cvs.width, cvs.height);
      ctx.fillStyle = "#fff"; ctx.font = "bold 24px sans-serif";
      const lbl = elig?.eliminated ? "整张淘汰 (Loss = 0)" : (elig?.invalid ? "评分器校验失败 (Invalid)" : (elig?.held_uncertain ? "暂停使用 (Uncertain)" : "尚未执行 (Not Run)"));
      ctx.fillText(lbl, 16, 40);
      return;
    }
    for (const [rid, box] of Object.entries(boxes || {})) {
      const a = advMap?.[rid] ?? 0;
      const [x0, y0, x1, y1] = box;
      const col = a > 1e-6 ? "rgba(34,197,94,0.92)" : (a < -1e-6 ? "rgba(239,68,68,0.92)" : "rgba(148,163,184,0.75)");
      const fill = a > 1e-6 ? "rgba(34,197,94,0.18)" : (a < -1e-6 ? "rgba(239,68,68,0.18)" : "rgba(148,163,184,0.08)");
      ctx.fillStyle = fill; ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.fillStyle = "rgba(15,23,42,0.88)";
      ctx.fillRect(x0, Math.max(0, y0 - 20), Math.min(185, x1 - x0 + 44), 20);
      ctx.fillStyle = "#f8fafc"; ctx.font = "bold 12px monospace";
      ctx.fillText(`${rid}: ${a >= 0 ? "+" : ""}${a.toFixed(2)}`, x0 + 4, Math.max(14, y0 - 6));
    }
  };
  img.src = imgSrc;
}

function renderInspector() {
  const sc = document.getElementById("schemeSelect").value;
  const tObj = DATA.tasks.find(t => t.anon_task_id === curTask) || DATA.tasks[0];
  if (!tObj) return;
  const cObj = tObj.candidates[curCid];
  const taskBtns = DATA.tasks.map(t =>
    `<button class="pill-btn ${t.anon_task_id===curTask?'active':''}" onclick="curTask='${t.anon_task_id}';curCid='${t.read_order[0]}';renderInspector()">${t.anon_task_id} (${esc(t.title_zh)})</button>`
  ).join("");
  const cidBtns = tObj.read_order.map(c => {
    const eligD1 = DATA.arms?.D1?.[curTask]?.eligibility?.[c];
    const tag = eligD1?.eliminated ? " 🚫" : (eligD1?.invalid ? " ⚠️" : (eligD1?.held_uncertain ? " ⏸" : ""));
    return `<button class="pill-btn ${c===curCid?'active':''}" onclick="curCid='${c}';renderInspector()">${c}${tag}</button>`;
  }).join("");
  const armOpts = (sel) => (DATA.summary.arms || []).map(a => `<option value="${a}" ${a===sel?'selected':''}>${a}</option>`).join("");

  const gtBox = tObj.target_gt_img
    ? `<img src="${tObj.target_gt_img}" onclick="openLightbox(this.src,'目标 GT 原图 B（仅供人工审查）')" />`
    : `<div class="missing-box">缺失目标 GT 原图 B<br>原因：${esc(tObj.target_gt_missing_reason || 'N/A')}</div>`;
  const poseBox = tObj.target_pose_img
    ? `<img src="${tObj.target_pose_img}" onclick="openLightbox(this.src,'目标骨架 B（仅供人工审查）')" />`
    : `<div class="missing-box">缺失目标骨架 B<br>原因：${esc(tObj.target_pose_missing_reason || 'N/A')}</div>`;

  const maskBox = cObj.training_mask_img
    ? `<img src="${cObj.training_mask_img}" onclick="openLightbox(this.src,'真实空间训练掩码 masks.png')" /><div style="font-size:11px;color:#94a3b8;margin-top:4px">来源：${esc(cObj.training_mask_source)}</div>`
    : `<div class="missing-box">无真实训练空间掩码图<br>原因：${esc(tObj.training_masks_missing_reason || 'N/A')}</div>`;
  const groupAdvBox = tObj.group_spatial_adv_img
    ? `<img src="${tObj.group_spatial_adv_img}" onclick="openLightbox(this.src,'历史组级空间优势图 advantage.png')" /><div style="font-size:11px;color:#94a3b8;margin-top:4px">来源：${esc(tObj.group_spatial_adv_source)}</div>`
    : `<div class="missing-box">无历史组级空间优势图<br>原因：${esc(tObj.group_spatial_adv_missing_reason || 'N/A')}</div>`;

  const armRows = (DATA.summary.arms || []).map(arm => {
    const norm = DATA.arms?.[arm]?.[curTask];
    const fus = DATA.fusion?.[arm]?.[curTask];
    const elig = norm?.eligibility?.[curCid] || {};
    const state = norm?.record_states?.[curCid] || "not_run";
    const sr = norm?.severe_reviews?.[curCid];
    const pc = norm?.per_cand?.[curCid] || {};
    const handCells = ["p1:left_hand","p1:right_hand","p2:left_hand","p2:right_hand"].map(rid => {
      const r = pc[rid] || {};
      const fs = r.finger_separation;
      const adv = fus?.regions?.[rid]?.schemes?.[sc]?.after_gate?.[curCid] ?? 0;
      const fsTxt = fs ? `FS:${fs.evaluable ? fs.score : 'null'} (${esc(fs.evidence||'')})` : 'FS:—';
      return `<div><b>${rid.replace(':',' ')}</b>: S=${r.score ?? 'null'} <span class="${advCls(adv)}">A=${adv.toFixed(2)}</span><br><span style="color:#94a3b8">${fsTxt}</span></div>`;
    }).join("<hr style='border:0;border-top:1px solid #243045;margin:4px 0'>");
    const faceCells = ["p1:face","p2:face"].map(rid => {
      const r = pc[rid] || {};
      const adv = fus?.regions?.[rid]?.schemes?.[sc]?.after_gate?.[curCid] ?? 0;
      return `<div><b>${rid}</b>: S=${r.score ?? 'null'} <span class="${advCls(adv)}">A=${adv.toFixed(2)}</span></div>`;
    }).join("");
    const srTxt = sr?.primary ? `<span class="badge b-warn">${esc(sr.primary.status)}</span> ${esc(sr.primary.region)} / ${esc(sr.primary.error_type)}<br>${esc(sr.primary.evidence)}` : "—";
    const eligBadge = elig.eliminated ? `<span class="badge b-bad">整张淘汰 (${elig.overall_score})</span>` :
      (elig.invalid ? `<span class="badge b-bad">校验失败 Invalid</span>` :
      (state === "not_run" ? `<span class="badge b-muted">尚未执行 Not Run</span>` :
      (elig.held_uncertain ? `<span class="badge b-warn">暂停使用 (null)</span>` : `<span class="badge b-good">${esc(elig.status||'keep')} (${elig.overall_score ?? '—'})</span>`)));
    return `<tr>
      <td><b>${arm}</b></td>
      <td>${eligBadge}<br><span style="color:#94a3b8">${esc(elig.reason||'')}</span></td>
      <td>${srTxt}</td>
      <td>${faceCells}</td>
      <td>${handCells}</td>
    </tr>`;
  }).join("");

  const roiTiles = Object.entries(cObj.rois || {}).map(([rk, rm]) =>
    `<div class="roi-tile"><div class="cap">${esc(rk)}</div>${
      rm.src ? `<img src="${rm.src}" onclick="openLightbox(this.src,'${rk} (${rm.w}x${rm.h})')" /><div style="font-size:11px;color:#94a3b8">${rm.w}×${rm.h}</div>`
             : `<div style="padding:24px 4px;color:#94a3b8">缺失 (${esc(rm.missing_reason||'N/A')})</div>`
    }</div>`
  ).join("");

  document.getElementById("tab-inspector").innerHTML = `
    <div class="card">
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px">${taskBtns}</div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center">
        ${cidBtns}
        <span style="margin-left:auto">ROI 区域优势示意图对比：
          <select onchange="curArmLeft=this.value;renderInspector()">${armOpts(curArmLeft)}</select> vs
          <select onchange="curArmRight=this.value;renderInspector()">${armOpts(curArmRight)}</select>
        </span>
      </div>
    </div>
    <div class="card">
      <h3>一、标准四图对照（Source A ｜ 目标 GT 原图 B ｜ 目标骨架 ｜ 生成结果）</h3>
      <p style="margin:0 0 10px;color:#94a3b8;font-size:12px">说明：目标 GT 原图 B 与目标骨架 <b>仅供人工审查</b>，绝不传入 V3 的 Gemini / Glimmer 视觉评分会话。</p>
      <div class="grid-4">
        <div class="img-box"><div class="cap">1. Source A 原始双人图 <span class="badge b-good">传入模型</span></div><img src="${tObj.source_img}" onclick="openLightbox(this.src,'Source A')" /></div>
        <div class="img-box"><div class="cap">2. 目标 GT 原图 B <span class="badge b-warn">仅人工审查·未传模型</span></div>${gtBox}</div>
        <div class="img-box"><div class="cap">3. 目标骨架 B <span class="badge b-warn">仅人工审查·未传模型</span></div>${poseBox}</div>
        <div class="img-box"><div class="cap">4. 生成结果 (${curCid}) <span class="badge b-good">传入模型</span></div><img src="${cObj.full_img}" onclick="openLightbox(this.src,'Generated Full ${curCid}')" /></div>
      </div>
    </div>
    <div class="card">
      <h3>二、ROI 区域优势示意图 vs 实际空间训练掩码（明确区分示意框与真实训练掩码）</h3>
      <div class="grid-4">
        <div class="img-box"><div class="cap">ROI 区域优势示意图 · ${curArmLeft} (${sc})<br><span class="badge b-info">局部框示意·非训练掩码</span></div><canvas id="cvsLeft"></canvas></div>
        <div class="img-box"><div class="cap">ROI 区域优势示意图 · ${curArmRight} (${sc})<br><span class="badge b-info">局部框示意·非训练掩码</span></div><canvas id="cvsRight"></canvas></div>
        <div class="img-box"><div class="cap">实际空间训练掩码 (${curCid})<br><span class="badge b-good">真实训练 masks.png</span></div>${maskBox}</div>
        <div class="img-box"><div class="cap">历史组级空间优势图<br><span class="badge b-good">真实训练 advantage.png</span></div>${groupAdvBox}</div>
      </div>
    </div>
    <div class="card">
      <h3>三、模型实际看到的全部独立局部裁剪（1:1 原像素，不含目标骨架与 GT）</h3>
      <div class="roi-grid">${roiTiles}</div>
    </div>
    <div class="card">
      <h3>四、八组评分、指缝证据、整图淘汰与同一会话复核对照（${curTask} · ${curCid}）</h3>
      <table>
        <thead><tr><th>组别</th><th>整体自然度与状态</th><th>同一会话严重错误复核</th><th>人脸评分与优势</th><th>四只手指缝与优势</th></tr></thead>
        <tbody>${armRows}</tbody>
      </table>
    </div>`;

  const buildAdvMap = (arm) => {
    const fus = DATA.fusion?.[arm]?.[curTask];
    const m = {};
    for (const rid of ["p1:face","p2:face","p1:left_hand","p1:right_hand","p2:left_hand","p2:right_hand"]) {
      m[rid] = fus?.regions?.[rid]?.schemes?.[sc]?.after_gate?.[curCid] ?? 0;
    }
    return m;
  };
  drawOverlayCanvas("cvsLeft", cObj.full_img, cObj.overlay_boxes, buildAdvMap(curArmLeft), DATA.arms?.[curArmLeft]?.[curTask]?.eligibility?.[curCid]);
  drawOverlayCanvas("cvsRight", cObj.full_img, cObj.overlay_boxes, buildAdvMap(curArmRight), DATA.arms?.[curArmRight]?.[curTask]?.eligibility?.[curCid]);
}

function renderPrompts() {
  const armOpts = ["B1","B2","C1","C2","D1","D2"].map(a => `<option value="${a}" ${a===curPromptArm?'selected':''}>${a}</option>`).join("");
  const pInfo = (DATA.prompt_samples?.[curPromptArm]?.[curTask]?.[curCid]) || null;
  document.getElementById("tab-prompts").innerHTML = `
    <div class="card">
      <div style="display:flex;gap:12px;align-items:center;margin-bottom:10px;flex-wrap:wrap">
        <span>任务：<b>${curTask}</b> · 候选：<b>${curCid}</b></span>
        <label>查看组别：<select onchange="curPromptArm=this.value;renderPrompts()">${armOpts}</select></label>
        ${pInfo ? `<span class="badge ${pInfo.leakage_audit_passed?'b-good':'b-bad'}">零泄露审计：${pInfo.leakage_audit_passed?'PASS':'FAIL'}</span>
        <span class="badge b-info">实际输入图：${pInfo.n_images} 张</span>
        <span class="badge b-muted">签名：${esc((pInfo.eval_signature_sha256||'').slice(0,12))}</span>
        <span class="badge b-muted">额外复核会话：${pInfo.extra_review_sessions ?? 0}</span>` : `<span class="badge b-muted">尚无该组发送记录</span>`}
      </div>
      <h3>实际发送给模型的完整提示词</h3>
      <div class="prompt-box">${esc(pInfo?.prompt_text || "运行 run_v3_experiment.py（或 --dry-run）后自动填充。")}</div>
    </div>`;
}

function renderCases() {
  const items = [];
  for (const t of DATA.tasks) {
    const tid = t.anon_task_id;
    const norm = DATA.arms?.D1?.[tid];
    if (!norm) continue;
    for (const cid of t.read_order) {
      const elig = norm.eligibility?.[cid] || {};
      const state = norm.record_states?.[cid] || "not_run";
      const sr = norm.severe_reviews?.[cid]?.primary || {};
      const pc = norm.per_cand?.[cid] || {};
      const tags = [];
      if (state === "invalid") tags.push("invalid");
      if (elig.eliminated) tags.push("eliminated");
      if (elig.held_uncertain) tags.push("uncertain");
      if (sr.status === "dismissed") tags.push("dismissed");
      for (const rid of ["p1:left_hand","p1:right_hand","p2:left_hand","p2:right_hand"]) {
        const h = pc[rid] || {};
        if (h.visibility === "occluded_normal") tags.push("occlusion");
        const fs = h.finger_separation;
        if (fs?.evaluable && fs.score <= 2) tags.push("adhesion");
      }
      if (curCaseFilter === "all" || tags.includes(curCaseFilter)) {
        items.push({tid, cid, state, elig, sr, tags: [...new Set(tags)]});
      }
    }
  }
  const filters = [["all","全部"],["eliminated","整张淘汰"],["invalid","评分器校验失败"],["adhesion","指缝粘连/融合"],["occlusion","正常遮挡"],["dismissed","复核排除"],["uncertain","不确定/暂停"]];
  const fBtns = filters.map(([k,lbl]) => `<button class="pill-btn ${curCaseFilter===k?'active':''}" onclick="curCaseFilter='${k}';renderCases()">${lbl}</button>`).join("");
  const rows = items.map(it => `<tr>
    <td><a href="#" style="color:#38bdf8" onclick="curTask='${it.tid}';curCid='${it.cid}';switchTab('inspector');return false">${it.tid} · ${it.cid}</a></td>
    <td>${it.tags.map(x=>`<span class="badge b-info">${x}</span>`).join("") || `<span class="badge b-muted">${esc(it.state)}</span>`}</td>
    <td>${esc(it.elig.status)} (${it.elig.overall_score ?? 'null'}) — ${esc(it.elig.reason||'')}</td>
    <td>${esc(it.sr.status || '—')} · ${esc(it.sr.region || '')} · ${esc(it.sr.evidence || '')}</td>
  </tr>`).join("");
  document.getElementById("tab-cases").innerHTML = `
    <div class="card">
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">${fBtns}</div>
      <table><thead><tr><th>样本</th><th>标签</th><th>D1 整图自然度与状态</th><th>D1 同一会话复核</th></tr></thead><tbody>${rows || '<tr><td colspan="4">暂无匹配案例</td></tr>'}</tbody></table>
    </div>`;
}

function renderStage2() {
  const tObj = DATA.tasks.find(t => t.anon_task_id === curTask) || DATA.tasks[0];
  if (!tObj) return;
  const armOpts = ["B1","C1","D1","B2","C2","D2"].map(a => `<option value="${a}" ${a===curStage2Arm?'selected':''}>${a}</option>`).join("");
  const dims = ["p1:face","p2:face","p1:left_hand","p1:right_hand","p2:left_hand","p2:right_hand"];
  const cards = dims.map(dim => {
    const actualInfo = DATA.stage2_actual?.[curStage2Arm]?.[curTask]?.[dim] || null;
    const b3Static = tObj.stage2_boards_3x3?.[dim];
    const b1Static = tObj.stage2_boards_1x9?.[dim];
    const rArm = DATA.arms?.[curStage2Arm]?.[curTask]?.rankings?.[dim] || {};
    const rA1 = DATA.arms?.A1?.[curTask]?.rankings?.[dim] || {};
    const actualBox = actualInfo?.board_img
      ? `<img src="${actualInfo.board_img}" onclick="openLightbox(this.src,'${curStage2Arm} 实际送评排名板 ${curTask} ${dim}')" />
         <div style="font-size:11px;color:#94a3b8;margin-top:4px">
           ${actualInfo.is_filtered_board ? '<span class="badge b-warn">已物理剔除淘汰候选</span>' : '<span class="badge b-info">全组有效候选板</span>'}
           送评候选：<code>${esc(JSON.stringify(actualInfo.candidate_ids || []))}</code><br>
           剔除明细：<code>${esc(JSON.stringify(actualInfo.excluded_before_stage2 || {}))}</code><br>
           SHA256：<code>${esc((actualInfo.board_sha256||'').slice(0,12))}</code> · 签名：<code>${esc((actualInfo.eval_signature_sha256||'').slice(0,12))}</code>
         </div>`
      : `<div class="missing-box">该组（${curStage2Arm}）尚未生成实际送评动态排名板（或因有效候选不足 4 张跳过）。</div>`;

    return `<div class="card">
      <h3>${curTask} · ${dim} · 实际送评排名板（当前组：${curStage2Arm}）与静态基准对照</h3>
      <div class="grid-2">
        <div class="img-box"><div class="cap">${curStage2Arm} 实际送入模型的排名板（${esc(DATA.summary.s2_layout)}）</div>${actualBox}</div>
        <div class="img-box"><div class="cap">数据集原始静态板对照（左 3×3 / 下 1×9，供核验淘汰差异）</div>
          ${b3Static ? `<img src="${b3Static}" onclick="openLightbox(this.src,'Static 3x3 ${curTask} ${dim}')" />` : 'N/A'}
          ${b1Static ? `<div style="margin-top:8px"><img src="${b1Static}" onclick="openLightbox(this.src,'Static 1x9 ${curTask} ${dim}')" /></div>` : ''}
        </div>
      </div>
      <table style="margin-top:8px">
        <thead><tr><th>来源</th><th>分档排名</th><th>送评有效候选</th><th>依据</th></tr></thead>
        <tbody>
          <tr><td><b>${curStage2Arm} (V3)</b></td><td>${esc(JSON.stringify(rArm.rank_groups||[]))}</td><td>${esc(JSON.stringify(rArm.sent_candidate_ids||[]))}</td><td>${esc(rArm.evidence||rArm.status||'')}</td></tr>
          <tr><td><b>A1 Gemini (V2)</b></td><td>${esc(JSON.stringify(rA1.rank_groups||[]))}</td><td>全组 8 候选</td><td>${esc(rA1.evidence||'')}</td></tr>
        </tbody>
      </table>
    </div>`;
  }).join("");
  document.getElementById("tab-stage2").innerHTML = `
    <div class="card">
      <label>选择查看实际送评排名板的实验组：<select onchange="curStage2Arm=this.value;renderStage2()">${armOpts}</select></label>
    </div>
    ${cards}`;
}

renderOverview();
</script>
</body>
</html>
"""


def build_html_report(
    *,
    out_root: Path,
    out_html: Path,
    s2_layout: str = "3x3",
) -> Path:
    idx = json.loads((out_root / "dataset/index_anon.json").read_text(encoding="utf-8"))
    priv_map = json.loads((out_root / "private/task_anonymization_map.json").read_text(encoding="utf-8"))["by_anon_id"]
    eval_dir = out_root / "evaluation"
    summary = json.loads((eval_dir / f"benchmark_summary_{s2_layout}.json").read_text(encoding="utf-8"))
    full_eval = json.loads((eval_dir / f"full_fusion_and_arm_data_{s2_layout}.json").read_text(encoding="utf-8"))

    # Collect sent prompts & actual per-arm Stage 2 boards (preferring results/, falling back to dry_run_audit/)
    prompt_samples: dict[str, dict[str, dict[str, Any]]] = {}
    stage2_actual: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ("B1", "B2", "C1", "C2", "D1", "D2"):
        prompt_samples[arm] = {}
        stage2_actual[arm] = {}
        for t in idx["tasks"]:
            tid = t["anon_task_id"]
            prompt_samples[arm][tid] = {}
            stage2_actual[arm][tid] = {}
            for base_dir in (out_root / "results", out_root / "dry_run_audit"):
                adir = base_dir / arm / tid
                if adir.exists():
                    for jf in sorted(adir.glob("*_run1.json")):
                        rec = json.loads(jf.read_text(encoding="utf-8"))
                        cid = rec.get("candidate_id")
                        if cid and cid not in prompt_samples[arm][tid]:
                            prompt_samples[arm][tid][cid] = {
                                "n_images": rec.get("n_images"),
                                "leakage_audit_passed": rec.get("leakage_audit_passed"),
                                "extra_review_sessions": rec.get("extra_review_sessions", 0),
                                "eval_signature_sha256": rec.get("eval_signature_sha256"),
                                "prompt_text": rec.get("prompt_text", ""),
                            }
                s2dir = base_dir / f"S2_{s2_layout}_{arm}" / tid
                if s2dir.exists():
                    for jf in sorted(s2dir.glob("*_run1.json")):
                        rec = json.loads(jf.read_text(encoding="utf-8"))
                        dim = rec.get("dimension")
                        if dim and dim not in stage2_actual[arm][tid]:
                            bp = rec.get("board_path")
                            b_img = encode_display_image(Path(bp), max_side=1400, quality=92) if (bp and Path(bp).exists()) else None
                            stage2_actual[arm][tid][dim] = {
                                "board_img": b_img,
                                "board_path": bp,
                                "board_sha256": rec.get("board_sha256"),
                                "is_filtered_board": bool(rec.get("is_filtered_board")),
                                "candidate_ids": rec.get("candidate_ids") or [],
                                "excluded_before_stage2": rec.get("excluded_before_stage2") or {},
                                "eval_signature_sha256": rec.get("eval_signature_sha256"),
                                "status": rec.get("status"),
                            }

    roi_key_to_rid = {
        "04_cand_p1_face": "p1:face",
        "06_cand_p2_face": "p2:face",
        "07_cand_p1_left_hand": "p1:left_hand",
        "08_cand_p1_right_hand": "p1:right_hand",
        "09_cand_p2_left_hand": "p2:left_hand",
        "10_cand_p2_right_hand": "p2:right_hand",
    }

    tasks_payload = []
    for t in idx["tasks"]:
        tid = t["anon_task_id"]
        tm = json.loads(Path(t["manifest_path"]).read_text(encoding="utf-8"))
        priv = priv_map.get(tid) or {}
        hr = priv.get("human_review_assets") or {}
        cand_mask_map = hr.get("candidate_training_masks_png") or {}

        cands_out = {}
        for cid in tm["read_order"]:
            cm = tm["candidates"][cid]
            full_p = Path(cm["full_path"])
            full_w, full_h = cm["full_wh"]
            scale = min(1.0, 960.0 / max(full_w, full_h))
            overlay_boxes = {}
            rois_out = {}
            for rk, rmeta in cm["rois"].items():
                if rmeta.get("available") and rmeta.get("path") and Path(rmeta["path"]).exists():
                    rp = Path(rmeta["path"])
                    src_data = encode_png_lossless(rp) if max(rmeta["width"], rmeta["height"]) <= 420 else encode_display_image(rp, max_side=640, quality=90)
                    rois_out[rk] = {"src": src_data, "w": rmeta["width"], "h": rmeta["height"]}
                    if rk in roi_key_to_rid and rmeta.get("crop_xyxy"):
                        x0, y0, x1, y1 = rmeta["crop_xyxy"]
                        overlay_boxes[roi_key_to_rid[rk]] = [round(x0 * scale), round(y0 * scale), round(x1 * scale), round(y1 * scale)]
                else:
                    rois_out[rk] = {"src": None, "missing_reason": rmeta.get("missing_reason")}

            mp = cand_mask_map.get(cid)
            mask_img = encode_display_image(Path(mp), max_side=820, quality=88) if (mp and Path(mp).exists()) else None
            cands_out[cid] = {
                "full_img": encode_display_image(full_p, max_side=960, quality=88),
                "rois": rois_out,
                "overlay_boxes": overlay_boxes,
                "training_mask_img": mask_img,
                "training_mask_source": mp,
            }

        s2_3x3 = {dim: encode_display_image(Path(bm["board_path"]), max_side=1400, quality=92)
                  for dim, bm in tm["stage2_boards_3x3"].items() if Path(bm["board_path"]).exists()}
        s2_1x9 = {dim: encode_display_image(Path(bm["board_path"]), max_side=1600, quality=92)
                  for dim, bm in tm["stage2_boards_1x9"].items() if Path(bm["board_path"]).exists()}

        gt_p = hr.get("target_gt_path")
        pose_p = hr.get("target_pose_path") or priv.get("v2_target_pose_path")
        gadv_p = hr.get("group_spatial_advantage_png")

        tasks_payload.append({
            "anon_task_id": tid,
            "orig_task_id": priv.get("orig_task_id", tid),
            "title_zh": priv.get("title_zh", tid),
            "read_order": tm["read_order"],
            "source_img": encode_display_image(Path(tm["references"]["source_path"]), max_side=820, quality=86),
            "target_gt_img": encode_display_image(Path(gt_p), max_side=820, quality=86) if (gt_p and Path(gt_p).exists()) else None,
            "target_gt_missing_reason": hr.get("target_gt_missing_reason"),
            "target_pose_img": encode_display_image(Path(pose_p), max_side=820, quality=86) if (pose_p and Path(pose_p).exists()) else None,
            "target_pose_missing_reason": hr.get("target_pose_missing_reason"),
            "group_spatial_adv_img": encode_display_image(Path(gadv_p), max_side=1100, quality=88) if (gadv_p and Path(gadv_p).exists()) else None,
            "group_spatial_adv_source": gadv_p,
            "group_spatial_adv_missing_reason": hr.get("group_spatial_advantage_missing_reason"),
            "training_masks_missing_reason": hr.get("candidate_training_masks_missing_reason"),
            "candidates": cands_out,
            "stage2_boards_3x3": s2_3x3,
            "stage2_boards_1x9": s2_1x9,
        })

    payload = {
        "summary": summary,
        "arms": full_eval["arms"],
        "fusion": full_eval["fusion"],
        "tasks": tasks_payload,
        "prompt_samples": prompt_samples,
        "stage2_actual": stage2_actual,
    }
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(HTML_TEMPLATE.replace("/*PAYLOAD*/", blob), encoding="utf-8")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build standalone V3 interactive HTML review workbench.")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--out-html", type=Path, default=None)
    ap.add_argument("--s2-layout", choices=["3x3", "1x9"], default="3x3")
    args = ap.parse_args()
    out_html = args.out_html or (args.out_root / f"evaluation/V3纯视觉质量评分与指缝奖励交互工作台_{args.s2_layout}.html")
    p = build_html_report(out_root=args.out_root, out_html=out_html, s2_layout=args.s2_layout)
    size_mb = p.stat().st_size / (1024 * 1024)
    print(f"[OK] Built V3 HTML workbench: {p} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
