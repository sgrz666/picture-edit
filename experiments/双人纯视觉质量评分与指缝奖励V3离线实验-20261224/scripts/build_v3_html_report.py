#!/usr/bin/env python3
"""Build standalone Chinese interactive HTML review workbench for V3 Pure Visual Quality & Finger Separation RL Reward.

Covers ALL 11 required inspection views from V3 Section 11:
  1. Original reference image (Source A) and generated full image
  2. ALL input images actually seen by the model (up to 12 native-pixel images + Stage 2 3x3 & 1x9 boards)
  3. Exact full prompt actually sent to the model (with zero-leakage badge)
  4. Gemini & Glimmer raw scores across all 8 groups (A1/A2/B1/B2/C1/C2/D1/D2)
  5. Per-hand `finger_separation` score, confidence & evidence
  6. Overall naturalness score (`0-4/null`) & whole-image disqualification reason
  7. Same-session `severe_review` conclusion & items
  8. V2 vs V3 advantage heatmap overlay comparison (Canvas, clearly greying out eliminated images)
  9. Dedicated filter view for false positives, false negatives, and normal occlusion cases
 10. Interactive R0 / R1 / R2 / R3 reward fusion scheme switcher
 11. Per-group latency, token usage, and session call count dashboard
"""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys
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
main { padding: 18px 20px 60px; max-width: 1800px; margin: 0 auto; }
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
.visual-grid { display: grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap: 12px; align-items: start; }
.img-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center; }
.img-box .cap { font-size: 11.5px; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
.img-box img, .img-box canvas { max-width: 100%; height: auto; border-radius: 4px; cursor: zoom-in; display: block; margin: 0 auto; }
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
    <button class="tab-btn" onclick="switchTab('inspector', this)">逐图审阅与V2/V3热力图</button>
    <button class="tab-btn" onclick="switchTab('prompts', this)">实际输入图与完整提示词</button>
    <button class="tab-btn" onclick="switchTab('cases', this)">淘汰/粘连/误判/遮挡案例</button>
    <button class="tab-btn" onclick="switchTab('stage2', this)">阶段二排名（3×3 vs 1×9）</button>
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
let curCaseFilter = "all";

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}
function fmtPct(v) { return v == null ? "N/A" : (v * 100).toFixed(1) + "%"; }
function fmtNum(v, d=3) { return v == null ? "N/A" : Number(v).toFixed(d); }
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
  for (const arm of DATA.summary.arms || []) {
    const m = mba[arm] || {};
    const fsComp = m.finger_separation_completeness || {};
    const adh = m.finger_adhesion_metrics || {};
    const cls = m.normal_closed_fingers_metrics || {};
    const sev = m.severe_error_metrics || {};
    const wb = m.whole_body_elimination_metrics || {};
    const cov = m.effective_training_region_coverage || {};
    const fsNull = m.finger_separation_null_rate || {};
    const locPos = (m.local_severe_positive_advantage_by_scheme || {})[sc] ?? "N/A";
    rows += `<tr>
      <td><b>${arm}</b> <span class="badge b-info">${esc(m.meta?.model || "")}</span></td>
      <td>${esc(m.meta?.variant || "")}</td>
      <td class="num">${m.prompt_leakage_count ?? 0}</td>
      <td class="num">${m.target_pose_input_count ?? 0}</td>
      <td class="num">${fmtPct(fsComp.rate)} (${fsComp.present ?? 0}/${fsComp.total ?? 0})</td>
      <td class="num">${m.eliminated_in_training_count ?? 0} / ${m.eliminated_affecting_group_stats_count ?? 0}</td>
      <td class="num">${locPos}</td>
      <td class="num">${m.extra_review_sessions_count ?? 0}</td>
      <td class="num">${fmtPct(adh.recall_incl_null_as_miss)} (TP:${adh.tp??0}/FN:${adh.fn??0}/Null:${adh.unevaluable_null??0})</td>
      <td class="num">${fmtPct(cls.fp_rate)} (FP:${cls.fp??0}/Null:${cls.unevaluable_null??0})</td>
      <td class="num">${fmtPct(sev.precision)} / ${fmtPct(sev.recall)}</td>
      <td class="num">${fmtPct(cov.rate)} (${cov.active??0}/${cov.total??0})</td>
      <td class="num">${wb.eliminated_total??0} 淘汰 / ${wb.held_uncertain_total??0} 暂停 / FS-Null ${fmtPct(fsNull.rate)}</td>
      <td class="num">${m.mean_group_elapsed_s_serial ?? 0}s / ${(m.mean_group_tokens ?? 0).toLocaleString()}</td>
    </tr>`;
  }
  document.getElementById("tab-overview").innerHTML = `
    <div class="card">
      <h2>八组离线评测核心验收指标总表（当前融合：${esc(sc)}；阶段二板型：${esc(DATA.summary.s2_layout)}）</h2>
      <div style="overflow-x:auto">
        <table>
          <thead><tr>
            <th>组别</th><th>变体</th><th>提示词泄露</th><th>骨架输入</th><th>指缝完整率</th>
            <th>淘汰入训/影响统计</th><th>局部畸形正优势</th><th>额外复核会话</th>
            <th>指缝粘连召回</th><th>正常并指误判</th><th>严重错误精确/召回</th>
            <th>有效训练覆盖率</th><th>淘汰/暂停/Null 防作弊监控</th><th>单组耗时 / Token</th>
          </tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
}

function drawOverlayCanvas(canvasId, imgSrc, boxes, advMap, eliminated, held) {
  const cvs = document.getElementById(canvasId);
  if (!cvs) return;
  const ctx = cvs.getContext("2d");
  const img = new Image();
  img.onload = () => {
    cvs.width = img.width; cvs.height = img.height;
    ctx.drawImage(img, 0, 0);
    if (eliminated || held) {
      ctx.fillStyle = eliminated ? "rgba(220,38,38,0.34)" : "rgba(245,158,11,0.30)";
      ctx.fillRect(0, 0, cvs.width, cvs.height);
      ctx.fillStyle = "#fff";
      ctx.font = "bold 28px sans-serif";
      ctx.fillText(eliminated ? "整张淘汰 (Loss = 0)" : "暂停使用 (Uncertain)", 20, 44);
      return;
    }
    for (const [rid, box] of Object.entries(boxes || {})) {
      const a = advMap?.[rid] ?? 0;
      const [x0, y0, x1, y1] = box;
      const col = a > 1e-6 ? "rgba(34,197,94,0.9)" : (a < -1e-6 ? "rgba(239,68,68,0.9)" : "rgba(148,163,184,0.7)");
      const fill = a > 1e-6 ? "rgba(34,197,94,0.18)" : (a < -1e-6 ? "rgba(239,68,68,0.18)" : "rgba(148,163,184,0.08)");
      ctx.fillStyle = fill; ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.fillStyle = "rgba(15,23,42,0.86)";
      ctx.fillRect(x0, Math.max(0, y0 - 20), Math.min(180, x1 - x0 + 40), 20);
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
    const tag = eligD1?.eliminated ? " 🚫" : (eligD1?.held_uncertain ? " ⏸" : "");
    return `<button class="pill-btn ${c===curCid?'active':''}" onclick="curCid='${c}';renderInspector()">${c}${tag}</button>`;
  }).join("");
  const armOpts = (sel) => (DATA.summary.arms || []).map(a => `<option value="${a}" ${a===sel?'selected':''}>${a}</option>`).join("");

  const armRows = (DATA.summary.arms || []).map(arm => {
    const norm = DATA.arms?.[arm]?.[curTask];
    const fus = DATA.fusion?.[arm]?.[curTask];
    const elig = norm?.eligibility?.[curCid] || {};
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
      (elig.held_uncertain ? `<span class="badge b-warn">暂停使用 (null)</span>` : `<span class="badge b-good">${esc(elig.status||'keep')} (${elig.overall_score ?? '—'})</span>`);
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
        <span style="margin-left:auto">热力图对比：
          <select onchange="curArmLeft=this.value;renderInspector()">${armOpts(curArmLeft)}</select> vs
          <select onchange="curArmRight=this.value;renderInspector()">${armOpts(curArmRight)}</select>
        </span>
      </div>
    </div>
    <div class="visual-grid">
      <div class="img-box"><div class="cap">01 Source A 原始双人图</div><img src="${tObj.source_img}" onclick="openLightbox(this.src,'Source A')" /></div>
      <div class="img-box"><div class="cap">02 生成完整图 (${curCid})</div><img src="${cObj.full_img}" onclick="openLightbox(this.src,'Candidate Full ${curCid}')" /></div>
      <div class="img-box"><div class="cap">优势热力图 · ${curArmLeft} (${sc})</div><canvas id="cvsLeft"></canvas></div>
      <div class="img-box"><div class="cap">优势热力图 · ${curArmRight} (${sc})</div><canvas id="cvsRight"></canvas></div>
    </div>
    <div class="card" style="margin-top:14px">
      <h3>模型实际看到的全部独立局部裁剪（1:1 原像素，共 ${Object.values(cObj.rois||{}).filter(x=>x.src).length + 2} 张输入图）</h3>
      <div class="roi-grid">${roiTiles}</div>
    </div>
    <div class="card">
      <h3>八组评分、指缝证据、整图自然度淘汰与同一会话严重错误复核对照（${curTask} · ${curCid}）</h3>
      <table>
        <thead><tr><th>组别</th><th>整体自然度与淘汰</th><th>同一会话严重错误复核</th><th>人脸评分与优势</th><th>四只手指缝与优势</th></tr></thead>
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
  const eL = DATA.arms?.[curArmLeft]?.[curTask]?.eligibility?.[curCid] || {};
  const eR = DATA.arms?.[curArmRight]?.[curTask]?.eligibility?.[curCid] || {};
  drawOverlayCanvas("cvsLeft", cObj.full_img, cObj.overlay_boxes, buildAdvMap(curArmLeft), eL.eliminated, eL.held_uncertain);
  drawOverlayCanvas("cvsRight", cObj.full_img, cObj.overlay_boxes, buildAdvMap(curArmRight), eR.eliminated, eR.held_uncertain);
}

function renderPrompts() {
  const tObj = DATA.tasks.find(t => t.anon_task_id === curTask) || DATA.tasks[0];
  const armOpts = ["B1","B2","C1","C2","D1","D2"].map(a => `<option value="${a}" ${a===curPromptArm?'selected':''}>${a}</option>`).join("");
  const pInfo = (DATA.prompt_samples?.[curPromptArm]?.[curTask]?.[curCid]) || null;
  document.getElementById("tab-prompts").innerHTML = `
    <div class="card">
      <div style="display:flex;gap:12px;align-items:center;margin-bottom:10px">
        <span>任务：<b>${curTask}</b> · 候选：<b>${curCid}</b></span>
        <label>查看组别：<select onchange="curPromptArm=this.value;renderPrompts()">${armOpts}</select></label>
        ${pInfo ? `<span class="badge ${pInfo.leakage_audit_passed?'b-good':'b-bad'}">零泄露审计：${pInfo.leakage_audit_passed?'PASS':'FAIL'}</span>
        <span class="badge b-info">实际输入图：${pInfo.n_images} 张</span>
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
      const sr = norm.severe_reviews?.[cid]?.primary || {};
      const pc = norm.per_cand?.[cid] || {};
      const tags = [];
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
        items.push({tid, cid, elig, sr, tags: [...new Set(tags)]});
      }
    }
  }
  const filters = [["all","全部"],["eliminated","整张淘汰"],["adhesion","指缝粘连/融合"],["occlusion","正常遮挡"],["dismissed","复核排除"],["uncertain","不确定/暂停"]];
  const fBtns = filters.map(([k,lbl]) => `<button class="pill-btn ${curCaseFilter===k?'active':''}" onclick="curCaseFilter='${k}';renderCases()">${lbl}</button>`).join("");
  const rows = items.map(it => `<tr>
    <td><a href="#" style="color:#38bdf8" onclick="curTask='${it.tid}';curCid='${it.cid}';switchTab('inspector');return false">${it.tid} · ${it.cid}</a></td>
    <td>${it.tags.map(x=>`<span class="badge b-info">${x}</span>`).join("")}</td>
    <td>${esc(it.elig.status)} (${it.elig.overall_score ?? 'null'}) — ${esc(it.elig.reason||'')}</td>
    <td>${esc(it.sr.status || '—')} · ${esc(it.sr.region || '')} · ${esc(it.sr.evidence || '')}</td>
  </tr>`).join("");
  document.getElementById("tab-cases").innerHTML = `
    <div class="card">
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">${fBtns}</div>
      <table><thead><tr><th>样本</th><th>标签</th><th>D1 整图自然度</th><th>D1 同一会话复核</th></tr></thead><tbody>${rows || '<tr><td colspan="4">暂无匹配案例</td></tr>'}</tbody></table>
    </div>`;
}

function renderStage2() {
  const tObj = DATA.tasks.find(t => t.anon_task_id === curTask) || DATA.tasks[0];
  if (!tObj) return;
  const dims = ["p1:face","p2:face","p1:left_hand","p1:right_hand","p2:left_hand","p2:right_hand"];
  const cards = dims.map(dim => {
    const b3 = tObj.stage2_boards_3x3?.[dim];
    const b1 = tObj.stage2_boards_1x9?.[dim];
    const rD1 = DATA.arms?.D1?.[curTask]?.rankings?.[dim] || {};
    const rD2 = DATA.arms?.D2?.[curTask]?.rankings?.[dim] || {};
    const rA1 = DATA.arms?.A1?.[curTask]?.rankings?.[dim] || {};
    return `<div class="card">
      <h3>${curTask} · ${dim} · 阶段二对比板（左：紧凑 3×3；右：单行 1×9）</h3>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
        <div class="img-box"><div class="cap">紧凑 3×3 原像素方阵</div>${b3 ? `<img src="${b3}" onclick="openLightbox(this.src,'3x3 ${curTask} ${dim}')" />` : 'N/A'}</div>
        <div class="img-box"><div class="cap">单行 1×9 原像素横向板</div>${b1 ? `<img src="${b1}" onclick="openLightbox(this.src,'1x9 ${curTask} ${dim}')" />` : 'N/A'}</div>
      </div>
      <table style="margin-top:8px">
        <thead><tr><th>来源</th><th>分档排名（淘汰候选已预先剔除）</th><th>依据</th></tr></thead>
        <tbody>
          <tr><td><b>D1 Gemini (V3)</b></td><td>${esc(JSON.stringify(rD1.rank_groups||[]))}</td><td>${esc(rD1.evidence||'')}</td></tr>
          <tr><td><b>D2 Glimmer (V3)</b></td><td>${esc(JSON.stringify(rD2.rank_groups||[]))}</td><td>${esc(rD2.evidence||'')}</td></tr>
          <tr><td><b>A1 Gemini (V2)</b></td><td>${esc(JSON.stringify(rA1.rank_groups||[]))}</td><td>${esc(rA1.evidence||'')}</td></tr>
        </tbody>
      </table>
    </div>`;
  }).join("");
  document.getElementById("tab-stage2").innerHTML = cards;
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

    # Collect sent prompts (from results/ or dry_run_audit/) for full audit visibility
    prompt_samples: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in ("B1", "B2", "C1", "C2", "D1", "D2"):
        prompt_samples[arm] = {}
        for t in idx["tasks"]:
            tid = t["anon_task_id"]
            prompt_samples[arm][tid] = {}
            for base_dir in (out_root / "results", out_root / "dry_run_audit"):
                adir = base_dir / arm / tid
                if not adir.exists():
                    continue
                for jf in sorted(adir.glob("*_run1.json")):
                    rec = json.loads(jf.read_text(encoding="utf-8"))
                    cid = rec.get("candidate_id")
                    if cid and cid not in prompt_samples[arm][tid]:
                        prompt_samples[arm][tid][cid] = {
                            "n_images": rec.get("n_images"),
                            "leakage_audit_passed": rec.get("leakage_audit_passed"),
                            "extra_review_sessions": rec.get("extra_review_sessions", 0),
                            "prompt_text": rec.get("prompt_text", ""),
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
            cands_out[cid] = {
                "full_img": encode_display_image(full_p, max_side=960, quality=88),
                "rois": rois_out,
                "overlay_boxes": overlay_boxes,
            }

        s2_3x3 = {dim: encode_display_image(Path(bm["board_path"]), max_side=1400, quality=92)
                  for dim, bm in tm["stage2_boards_3x3"].items() if Path(bm["board_path"]).exists()}
        s2_1x9 = {dim: encode_display_image(Path(bm["board_path"]), max_side=1600, quality=92)
                  for dim, bm in tm["stage2_boards_1x9"].items() if Path(bm["board_path"]).exists()}

        tasks_payload.append({
            "anon_task_id": tid,
            "orig_task_id": priv.get("orig_task_id", tid),
            "title_zh": priv.get("title_zh", tid),
            "read_order": tm["read_order"],
            "source_img": encode_display_image(Path(tm["references"]["source_path"]), max_side=820, quality=86),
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
