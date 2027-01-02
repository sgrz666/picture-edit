"""Stage 2 interactive blind review export, response intake, rebox lineage, and HTML leak audit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import random
import re
import shutil

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from had_stage2_common import (
    APPEARANCE_VALUES,
    BLUR_VALUES,
    CONTACT_VALUES,
    CROP_PIXELS,
    DEV_QUOTAS,
    HARD_NORMAL_TAGS,
    LOCALIZATION_STATUSES,
    MIN_HARD_NORMAL_PER_SPLIT,
    NEIGHBOR_HAND_VALUES,
    OCCLUSION_VALUES,
    PILOT_QUOTAS,
    PROTOCOL_VERSION,
    REVIEW_ROLES,
    ROOT,
    SEED,
    STEP1_SELECTIONS,
    STRUCTURE_FIELDS,
    STRUCTURE_VALUES,
    VALID_LABELS,
    VISIBILITY_VALUES,
    crop_oob_fraction,
    is_valid_human_reviewer_id,
    make_blank_response_row,
    other_had_hands_in_crop,
    other_pose_hands_in_crop,
    read_rows,
    sha256,
    short_side,
    size_bin,
    square_crop,
    summarize_confounders,
    write_json,
    write_rows,
)
from review import locator


CALIBRATION_PER_ORIGIN = 4
CALIBRATION_SEED = SEED + 202
ORIGINS = ("severe", "mild", "unannotated")

# Cues used ONLY by the data manager to make the 12-item calibration batch diverse
# (neighbor hands, holding, occlusion, defocus). Never exposed to the blind review page.
CALIBRATION_CUE_PATTERNS = {
    "neighbor_or_two_hands": re.compile(r"两手|邻手|双手|另一|同框|交叠|两腕|接触"),
    "holding_or_object": re.compile(r"握|持|拿|柄|工具|笔|杯|瓶|书|器|物|杖|刀"),
    "defocus_or_occlusion": re.compile(r"失焦|模糊|遮挡|袖|手套|挡|画外|裁切"),
}

FORBIDDEN_HTML_TAGS = {"iframe", "object", "embed", "base", "applet"}
EXTERNAL_URL_RE = re.compile(r"https?://|//[^\s\"'<>]+", re.IGNORECASE)


class BlindHtmlAuditParser(HTMLParser):
    """Verify the interactive blind HTML has no external assets or forbidden tags."""

    def __init__(self):
        super().__init__()
        self.external_refs: list[str] = []
        self.forbidden_tags: list[str] = []
        self.inline_scripts: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if tag_l in FORBIDDEN_HTML_TAGS:
            self.forbidden_tags.append(tag_l)
        if tag_l == "script":
            if "src" in attr_map and attr_map["src"].strip():
                self.external_refs.append(f"script[src={attr_map['src']}]")
            self._in_script = True
        if tag_l == "link" and attr_map.get("href", "").strip():
            self.external_refs.append(f"link[href={attr_map['href']}]")
        for key in ("src", "href", "action", "poster", "data"):
            val = attr_map.get(key, "").strip()
            if val and EXTERNAL_URL_RE.search(val):
                self.external_refs.append(f"{tag_l}[{key}={val}]")

    def handle_endtag(self, tag):
        if tag.lower() == "script":
            self._in_script = False

    def handle_data(self, data):
        if self._in_script:
            self.inline_scripts.append(data)


def select_calibration_ids(
    candidates: list[dict],
    originals: list[dict],
    population_by_image: dict[str, dict] | None = None,
    per_origin: int = CALIBRATION_PER_ORIGIN,
    seed: int = CALIBRATION_SEED,
) -> tuple[list[str], dict]:
    """Select 12 calibration hand_ids (4 per source stratum) maximizing confounder diversity."""
    by_origin: dict[str, list[tuple[dict, dict, set[str], float]]] = defaultdict(list)
    for cand, orig in zip(candidates, originals, strict=True):
        cues: set[str] = set()
        ev = orig.get("evidence") or {}
        note_blob = " ".join(
            str(ev.get(k) or "") for k in ("target", "supervisor_note", "change_reason", "priority")
        )
        for cue_name, pattern in CALIBRATION_CUE_PATTERNS.items():
            if pattern.search(note_blob):
                cues.add(cue_name)
        oob = crop_oob_fraction(cand["crop_window_xyxy"], cand["source_size"])
        if oob >= 0.20:
            cues.add("defocus_or_occlusion")
        if population_by_image and orig["image"] in population_by_image:
            pop_row = population_by_image[orig["image"]]
            hits = other_had_hands_in_crop(
                cand["crop_window_xyxy"],
                pop_row["local_hands"],
                target_instance_id=orig.get("original_hand_instance_id"),
            )
            if hits:
                cues.add("neighbor_or_two_hands")
        if float(ev.get("nearby_proposal_overlap_fraction") or 0.0) > 0.02:
            cues.add("neighbor_or_two_hands")
        by_origin[orig["source"]].append((cand, orig, cues, oob))

    rng = random.Random(seed)
    selected_ids: list[str] = []
    audit_rows: list[dict] = []
    for origin in ORIGINS:
        pool = list(by_origin.get(origin, []))
        if not pool:
            continue
        rng.shuffle(pool)
        chosen: list[tuple[dict, dict, set[str], float]] = []
        covered_cues: set[str] = set()
        target_k = min(per_origin, len(pool))
        remaining = list(pool)
        while len(chosen) < target_k and remaining:
            # Prefer candidates that add uncovered confounder cues, then more cues overall, then OOB variety.
            best_idx = max(
                range(len(remaining)),
                key=lambda i: (
                    len(remaining[i][2] - covered_cues),
                    len(remaining[i][2]),
                    1 if remaining[i][3] >= 0.10 else 0,
                ),
            )
            item = remaining.pop(best_idx)
            chosen.append(item)
            covered_cues.update(item[2])
        for cand, orig, cues, oob in chosen:
            selected_ids.append(cand["hand_id"])
            audit_rows.append({
                "hand_id": cand["hand_id"],
                "origin": origin,
                "generator": orig["generator"],
                "cues_used_for_sampling_only": sorted(cues),
                "crop_oob_fraction": round(oob, 4),
            })

    rng.shuffle(selected_ids)
    meta = {
        "seed": seed,
        "per_origin_target": per_origin,
        "selected_count": len(selected_ids),
        "origin_counts": dict(Counter(r["origin"] for r in audit_rows)),
        "cue_coverage": dict(Counter(c for r in audit_rows for c in r["cues_used_for_sampling_only"])),
        "note": "Private data-manager audit record only. Never expose origin, generator, or sampling cues to reviewers.",
        "items": audit_rows,
    }
    return selected_ids, meta


def _escape_script_json(payload: object) -> str:
    """Safely serialize JSON for embedding inside a <script> tag."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def render_interactive_html(
    blind_items: list[dict],
    *,
    split_name: str,
    batch_label: str,
    protocol_version: str = PROTOCOL_VERSION,
) -> str:
    """Render a self-contained offline interactive two-step blind review page."""
    # Strictly whitelist ONLY blind fields! Zero source, generator, filename, old slot, AI note, or score!
    safe_items = []
    for order_idx, item in enumerate(blind_items, 1):
        safe_items.append({
            "display_index": order_idx,
            "hand_id": item["hand_id"],
            "split": item["split"],
            "calibration_batch": item.get("calibration_batch"),
            "crop_image": item["crop_image"],
            "locator_image": item["locator_image"],
            "crop_sha256": item["crop_sha256"],
            "crop_pixels_sha256": item["crop_pixels_sha256"],
            "locator_sha256": item["locator_sha256"],
            "crop_size": item["crop_size"],
        })
    config_json = _escape_script_json({
        "split": split_name,
        "batch_label": batch_label,
        "protocol_version": protocol_version,
        "total": len(safe_items),
        "items": safe_items,
    })

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HAD 逐手结构盲审（{batch_label}）</title>
<style>
:root {{
  --bg: #f4f6f9;
  --panel: #ffffff;
  --border: #d5dce6;
  --ink: #17202b;
  --muted: #526174;
  --accent: #1d5fd6;
  --accent-soft: #e8f0fe;
  --ok: #137333;
  --ok-soft: #e6f4ea;
  --warn: #b06000;
  --warn-soft: #fef7e0;
  --danger: #c5221f;
  --danger-soft: #fce8e6;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
}}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 20;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
  padding: 10px 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 14px;
}}
.topbar h1 {{ font-size: 17px; margin: 0; }}
.badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 12px;
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}}
.badge.warn {{ background: var(--warn-soft); color: var(--warn); }}
.badge.ok {{ background: var(--ok-soft); color: var(--ok); }}
.badge.danger {{ background: var(--danger-soft); color: var(--danger); }}
.controls {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-left: auto;
}}
input[type="text"], select, textarea {{
  font: inherit;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 8px;
  background: #fff;
  color: var(--ink);
}}
button {{
  font: inherit;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 12px;
  background: #fff;
  color: var(--ink);
  cursor: pointer;
}}
button:hover {{ background: #eef2f7; }}
button.primary {{
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
  font-weight: 600;
}}
button.primary:hover {{ background: #174ea6; }}
button.danger {{
  border-color: #f1b5b3;
  color: var(--danger);
  background: var(--danger-soft);
}}
button.active {{
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent);
  font-weight: 600;
}}
button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
.wrap {{
  max-width: 1360px;
  margin: 14px auto 40px;
  padding: 0 16px;
}}
.strip {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
  margin-bottom: 14px;
}}
.strip-row {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}}
.pills {{
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}}
.pill {{
  min-width: 34px;
  height: 28px;
  padding: 0 6px;
  font-size: 12px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: #fff;
  color: var(--ink);
}}
.pill.current {{ outline: 2px solid var(--accent); font-weight: 700; }}
.pill.s-step1 {{ background: var(--accent-soft); border-color: #9ec0fb; }}
.pill.s-done {{ background: var(--ok-soft); border-color: #81c995; color: var(--ok); }}
.pill.s-rework {{ background: var(--danger-soft); border-color: #f28b82; color: var(--danger); }}
.pill.s-grade-c {{ background: #fde293; border-color: #e37400; color: #7a3e00; }}
.card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
}}
.card-head {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  border-bottom: 1px solid var(--border);
  padding-bottom: 10px;
  margin-bottom: 14px;
}}
.card-head h2 {{ margin: 0; font-size: 19px; }}
.step-box {{
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px;
  margin-bottom: 14px;
  background: #fafbfd;
}}
.step-box.locked {{
  border-color: #a8dab5;
  background: #f6fbf7;
}}
.views {{
  display: grid;
  grid-template-columns: minmax(320px, 470px) 1fr;
  gap: 18px;
  align-items: start;
}}
@media (max-width: 960px) {{
  .views {{ grid-template-columns: 1fr; }}
}}
.crop-stage {{
  position: relative;
  display: inline-block;
  width: 448px;
  max-width: 100%;
  border: 2px solid #2b3a4a;
  border-radius: 6px;
  overflow: hidden;
  background: #808080;
  cursor: crosshair;
  user-select: none;
}}
.crop-stage img {{
  display: block;
  width: 100%;
  height: auto;
}}
.crosshair {{
  position: absolute;
  width: 24px;
  height: 24px;
  margin-left: -12px;
  margin-top: -12px;
  pointer-events: none;
  border: 2px solid #ff2d20;
  border-radius: 50%;
  box-shadow: 0 0 0 2px rgba(255,255,255,0.95);
}}
.crosshair::after {{
  content: "";
  position: absolute;
  left: 50%;
  top: 50%;
  width: 4px;
  height: 4px;
  margin: -2px 0 0 -2px;
  background: #ff2d20;
  border-radius: 50%;
}}
.locator-box {{
  border: 1px solid var(--border);
  border-radius: 6px;
  background: #11161d;
  padding: 6px;
  text-align: center;
}}
.locator-box img {{
  max-width: 100%;
  max-height: 560px;
  object-fit: contain;
  display: block;
  margin: 0 auto;
  cursor: zoom-in;
}}
.hint {{ color: var(--muted); font-size: 13px; margin: 6px 0; }}
.notice {{
  padding: 10px 12px;
  border-radius: 6px;
  margin: 10px 0;
  font-size: 13.5px;
  background: var(--warn-soft);
  border: 1px solid #f5d38e;
  color: #5f3800;
}}
.notice.danger {{
  background: var(--danger-soft);
  border-color: #f2b8b5;
  color: #7c1815;
}}
.grid-2 {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
}}
.grade-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
  margin: 8px 0 12px;
}}
.radio-card {{
  display: block;
  border: 1.5px solid var(--border);
  border-radius: 8px;
  padding: 10px;
  background: #fff;
  cursor: pointer;
}}
.radio-card.selected {{
  border-color: var(--accent);
  background: var(--accent-soft);
}}
.radio-card input {{ margin-right: 6px; }}
.field {{ margin-bottom: 10px; }}
.field label.title {{ display: block; font-weight: 600; margin-bottom: 4px; }}
.field textarea {{ width: 100%; min-height: 60px; resize: vertical; }}
.check-row {{ display: flex; flex-wrap: wrap; gap: 8px 14px; }}
.check-row label {{ display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }}
table.checklist {{
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
  margin: 8px 0 12px;
  background: #fff;
}}
table.checklist th, table.checklist td {{
  border: 1px solid var(--border);
  padding: 5px 8px;
  text-align: left;
}}
table.checklist th {{ background: #f0f3f8; }}
.actions-bar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
}}
.modal-backdrop {{
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 35, 0.72);
  display: none;
  align-items: center;
  justify-content: center;
  z-index: 50;
  padding: 20px;
}}
.modal-backdrop.open {{ display: flex; }}
.modal {{
  background: #fff;
  border-radius: 10px;
  max-width: 860px;
  max-height: 88vh;
  overflow: auto;
  padding: 18px 20px;
  width: 100%;
}}
.lightbox img {{ max-width: 95vw; max-height: 90vh; display: block; }}
.hidden {{ display: none !important; }}
.status-msg {{ font-size: 13px; color: var(--ok); font-weight: 600; }}
.error-msg {{ font-size: 13px; color: var(--danger); font-weight: 600; }}
</style>
</head>
<body>
<header class="topbar">
  <div>
    <h1>HAD 逐手结构盲审（{batch_label}）</h1>
    <span class="badge" id="protoBadge"></span>
    <span class="badge ok" id="progressBadge">已完成 0 / 0</span>
    <span class="hint" id="autosaveStatus" style="margin-left:6px;">本地自动保存</span>
  </div>
  <div class="controls">
    <label>评审ID <input type="text" id="reviewerId" size="10" placeholder="如 R1 / R2"></label>
    <label>角色
      <select id="reviewRole">
        <option value="primary">primary (初评)</option>
        <option value="secondary">secondary (独立复核)</option>
        <option value="adjudicator">adjudicator (分歧裁定)</option>
      </select>
    </label>
    <button type="button" id="btnRubric">盲评细则</button>
    <button type="button" id="btnImport">导入 JSONL</button>
    <input type="file" id="fileImport" accept=".jsonl,.json,.txt" class="hidden">
    <button type="button" class="primary" id="btnExport">导出答卷 JSONL</button>
    <button type="button" class="danger" id="btnClearDraft">清空本机草稿</button>
  </div>
</header>

<main class="wrap">
  <section class="strip">
    <div class="strip-row">
      <div id="batchTabs"></div>
      <div id="filterTabs" style="margin-left:auto; display:flex; gap:6px; flex-wrap:wrap;"></div>
    </div>
    <div class="pills" id="itemPills"></div>
  </section>

  <section class="card" id="reviewCard"></section>
</main>

<div class="modal-backdrop" id="rubricModal">
  <div class="modal">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <h2 style="margin:0;">逐手结构盲评细则与校准题</h2>
      <button type="button" id="closeRubric">关闭</button>
    </div>
    <p><strong>第一步（仅看 448×448 无标记裁片）</strong>：判断仅看模型输入时能否认准目标手。在目标手可见处点击一点，或选“目标不唯一”。保存第一步后再揭示黄框整图核对。</p>
    <p><strong>定位返工红线</strong>：点错手、两手无法区分、黄框偏移或错人，一律记为对应定位失败并返工，<strong>严禁记为 D</strong>。</p>
    <p><strong>第二步（仅在 448×448 裁片可见范围内定标）</strong>：</p>
    <ul>
      <li><strong>A（可见部分未见异常）</strong>：可见轮廓、连接及遮挡关系合理。局部被遮挡时只对可见部分负责。若含握物、遮挡、自然并指、握拳或邻手接触，请勾选困难正常手标签。</li>
      <li><strong>B（明确轻微结构异常）</strong>：存在明确但轻微的比例或关节异常，整体连接仍可追踪。</li>
      <li><strong>C（明确严重结构异常）</strong>：明确缺指（无遮挡断端）、多指（排除邻手/物体）、融合（排除自然并指与前后遮挡）、严重反折或腕掌错接。<strong>判 C 必须写明具体位置、可见矛盾及排除遮挡的依据。</strong>整人额外手臂、单纯纹理差或看不见五指均不足以判 C。仅看整图才发现的错误不作裁片真值。</li>
      <li><strong>D（目标明确但证据不足）</strong>：已确认目标唯一且框对，但遮挡、裁切或严重失焦导致关键结构无法判断，且未见确凿异常。</li>
    </ul>
    <p><strong>三个校准题</strong>：</p>
    <ol>
      <li>指尖贴在一起，但可分别追到指根、轮廓与遮挡关系合理 → <strong>A（可见部分未见异常，勾自然并指）</strong>。</li>
      <li>五个可见尖端，但两条完整指骨链在无遮挡处汇合又分叉，无法用交叠解释 → <strong>C（融合/连接异常）</strong>，即使数目看似为五。</li>
      <li>手握花束，三根指尖藏在花后，仅见两段模糊肤色，但手腕连接仍清楚 → 手指数量记未知，若无明确结构矛盾且关键区证据不足，记 <strong>D</strong>，画质单列。</li>
    </ol>
  </div>
</div>

<div class="modal-backdrop lightbox" id="lightboxModal">
  <img id="lightboxImg" alt="放大预览">
</div>

<script>
const CONFIG = {config_json};
const STORAGE_KEY = "had_blind_review_v2::" + CONFIG.split + "::" + CONFIG.protocol_version + "::" + CONFIG.batch_label;
const STRUCTURE_FIELDS = [
  ["extra", "多出结构（无缘分叉/多指根）"],
  ["missing", "缺失结构（无遮挡掌缘断端）"],
  ["fusion", "指间融合（非自然并指跨指粘连）"],
  ["joint_proportion", "关节与比例（断链/反折/突变）"],
  ["palm_thumb", "掌形与拇指（连接矛盾）"],
  ["wrist", "腕掌连接（悬空/接错前臂）"],
  ["contact", "接触边界（共用指节/穿模）"]
];
const HARD_TAGS = [
  ["holding", "握持物体"],
  ["occlusion", "遮挡"],
  ["natural_finger_contact", "自然并指"],
  ["fist", "握拳"],
  ["two_hands_overlap", "双手交叠/邻手接触"],
  ["foreshortening", "明显透视缩短"]
];
const OCC_SOURCES = [
  ["object", "手持物体"],
  ["self_hand", "本手自遮挡"],
  ["other_hand", "另一只手"],
  ["sleeve_or_glove", "衣袖/手套"],
  ["frame_edge", "画框边缘裁切"]
];

let state = {{
  reviewer_id: "",
  review_role: "primary",
  batchFilter: CONFIG.items.some(x => x.calibration_batch === 1) ? "1" : "all",
  statusFilter: "all",
  currentId: CONFIG.items.length ? CONFIG.items[0].hand_id : null,
  records: {{}}
}};

function emptyRecord(item) {{
  const checklist = {{}};
  STRUCTURE_FIELDS.forEach(([k]) => {{ checklist[k] = null; }});
  return {{
    hand_id: item.hand_id,
    split: item.split,
    crop_sha256: item.crop_sha256,
    crop_pixels_sha256: item.crop_pixels_sha256,
    locator_sha256: item.locator_sha256,
    protocol_version: CONFIG.protocol_version,
    calibration_batch: item.calibration_batch,
    reviewer_id: null,
    review_role: null,
    submitted: false,
    step1_locked: false,
    step1_crop_selection: null,
    step1_click_xy: null,
    step1_saved_at: null,
    localization_status: null,
    rework_required: false,
    rework_note: "",
    structure_grade: null,
    hard_normal_tags: [],
    visibility: null,
    occlusion: null,
    occlusion_sources: [],
    blur_defocus: null,
    visible_neighbor_hand: null,
    appearance: null,
    appearance_evidence: "",
    structure_checklist: checklist,
    visible_evidence: "",
    defect_location: "",
    visible_contradiction: "",
    occlusion_exclusion: "",
    whole_image_only_defect: false,
    submitted_at: null
  }};
}}

function getRec(item) {{
  if (!state.records[item.hand_id]) {{
    state.records[item.hand_id] = emptyRecord(item);
  }}
  const rec = state.records[item.hand_id];
  // Invalidate stale local draft if crop_sha256 changed after rebox.
  if (rec.crop_sha256 !== item.crop_sha256) {{
    state.records[item.hand_id] = emptyRecord(item);
  }}
  return state.records[item.hand_id];
}}

function loadStorage() {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved && saved.records) {{
      state.reviewer_id = saved.reviewer_id || "";
      state.review_role = saved.review_role || "primary";
      state.records = saved.records;
    }}
  }} catch (e) {{
    console.warn("Failed to load local draft", e);
  }}
}}

function saveStorage(msg) {{
  try {{
    localStorage.setItem(STORAGE_KEY, JSON.stringify({{
      reviewer_id: state.reviewer_id,
      review_role: state.review_role,
      records: state.records
    }}));
    document.getElementById("autosaveStatus").textContent = msg || ("已保存 " + new Date().toLocaleTimeString());
  }} catch (e) {{
    document.getElementById("autosaveStatus").textContent = "本地保存受限，请及时导出 JSONL";
  }}
}}

function filteredItems() {{
  return CONFIG.items.filter(item => {{
    if (state.batchFilter !== "all" && String(item.calibration_batch) !== state.batchFilter) {{
      return false;
    }}
    const rec = getRec(item);
    if (state.statusFilter === "todo") return !rec.submitted;
    if (state.statusFilter === "done") return !!rec.submitted;
    if (state.statusFilter === "rework") return rec.submitted && rec.localization_status && rec.localization_status !== "matched";
    if (state.statusFilter === "grade_c") return rec.submitted && rec.structure_grade === "C";
    return true;
  }});
}}

function updateHeaderStats() {{
  document.getElementById("protoBadge").textContent = CONFIG.protocol_version;
  let done = 0;
  CONFIG.items.forEach(item => {{
    if (getRec(item).submitted) done += 1;
  }});
  document.getElementById("progressBadge").textContent = "已完成 " + done + " / " + CONFIG.items.length;
  document.getElementById("reviewerId").value = state.reviewer_id;
  document.getElementById("reviewRole").value = state.review_role;
}}

function renderNavigator() {{
  const batchTabs = document.getElementById("batchTabs");
  const hasCalib = CONFIG.items.some(x => x.calibration_batch === 1);
  const b1 = CONFIG.items.filter(x => x.calibration_batch === 1).length;
  const b2 = CONFIG.items.filter(x => x.calibration_batch === 2).length;
  const batches = hasCalib
    ? [["1", "试填校准组 (" + b1 + ")"], ["2", "其余候选 (" + b2 + ")"], ["all", "全部 (" + CONFIG.items.length + ")"]]
    : [["all", "全部 (" + CONFIG.items.length + ")"]];
  batchTabs.innerHTML = batches.map(([val, label]) =>
    `<button type="button" class="${{state.batchFilter === val ? "active" : ""}}" data-batch="${{val}}">${{label}}</button>`
  ).join(" ");
  batchTabs.querySelectorAll("button").forEach(btn => {{
    btn.onclick = () => {{
      state.batchFilter = btn.dataset.batch;
      const list = filteredItems();
      if (list.length && !list.some(x => x.hand_id === state.currentId)) {{
        state.currentId = list[0].hand_id;
      }}
      renderAll();
    }};
  }});

  const filters = [["all", "全部"], ["todo", "未完成"], ["done", "已完成"], ["rework", "定位返工"], ["grade_c", "C 严重"]];
  const filterTabs = document.getElementById("filterTabs");
  filterTabs.innerHTML = filters.map(([val, label]) =>
    `<button type="button" class="${{state.statusFilter === val ? "active" : ""}}" data-filter="${{val}}">${{label}}</button>`
  ).join("");
  filterTabs.querySelectorAll("button").forEach(btn => {{
    btn.onclick = () => {{
      state.statusFilter = btn.dataset.filter;
      const list = filteredItems();
      if (list.length && !list.some(x => x.hand_id === state.currentId)) {{
        state.currentId = list[0].hand_id;
      }}
      renderAll();
    }};
  }});

  const list = filteredItems();
  const pills = document.getElementById("itemPills");
  pills.innerHTML = list.map(item => {{
    const rec = getRec(item);
    let cls = "pill";
    if (item.hand_id === state.currentId) cls += " current";
    if (rec.submitted) {{
      if (rec.localization_status !== "matched") cls += " s-rework";
      else if (rec.structure_grade === "C") cls += " s-grade-c";
      else cls += " s-done";
    }} else if (rec.step1_locked) {{
      cls += " s-step1";
    }}
    const tag = rec.submitted ? (rec.localization_status !== "matched" ? "返" : rec.structure_grade) : "";
    return `<button type="button" class="${{cls}}" data-id="${{item.hand_id}}" title="${{item.hand_id}}">${{item.display_index}}${{tag ? "·" + tag : ""}}</button>`;
  }}).join("");
  pills.querySelectorAll("button").forEach(btn => {{
    btn.onclick = () => {{
      state.currentId = btn.dataset.id;
      renderAll();
    }};
  }});
}}

function escapeHtml(s) {{
  return String(s || "").replace(/[&<>"']/g, ch => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[ch]));
}}

function renderCard() {{
  const card = document.getElementById("reviewCard");
  const list = filteredItems();
  if (!list.length) {{
    card.innerHTML = "<p class='hint'>当前筛选条件下没有题目。</p>";
    return;
  }}
  let item = list.find(x => x.hand_id === state.currentId) || list[0];
  state.currentId = item.hand_id;
  const idxInList = list.indexOf(item);
  const rec = getRec(item);
  const batchTag = item.calibration_batch === 1 ? "校准试填组" : (item.calibration_batch === 2 ? "正式盲审组" : "盲审组");

  const clickDotHtml = (rec.step1_crop_selection === "point_clicked" && Array.isArray(rec.step1_click_xy))
    ? `<div class="crosshair" style="left:${{(rec.step1_click_xy[0] / 448 * 100).toFixed(2)}}%; top:${{(rec.step1_click_xy[1] / 448 * 100).toFixed(2)}}%;"></div>`
    : "";

  const step1Summary = rec.step1_crop_selection === "point_clicked" && Array.isArray(rec.step1_click_xy)
    ? `已点击目标手像素坐标 (${{rec.step1_click_xy[0].toFixed(1)}}, ${{rec.step1_click_xy[1].toFixed(1)}})`
    : (rec.step1_crop_selection === "ambiguous_target" ? "已选择：目标不唯一 / 无法从裁片区分目标手" : "尚未选择：请在下方 448×448 无标记裁片上点击目标手，或选择“目标不唯一”");

  const locOptions = [
    ["matched", "定位一致（裁片点击与黄框指向同一只手，框有效）"],
    ["wrong_target", "点错目标手（裁片选中的手与黄框不同 → 返工，不能记 D）"],
    ["ambiguous_target", "两手无法区分（仅看裁片无法唯一确定目标 → 返工，不能记 D）"],
    ["box_offset", "黄框偏移 / 错框 / 裁切不当（需重框返工 → 不能记 D）"]
  ];
  const gradeOptions = [
    ["A", "A · 可见部分未见结构异常", "轮廓、连接及遮挡关系均合理"],
    ["B", "B · 明确轻微结构异常", "轻微比例或关节异常，整体连接仍可追踪"],
    ["C", "C · 明确严重结构异常", "明确缺指/多指/融合/严重反折/腕掌错接，须填三项依据"],
    ["D", "D · 目标明确但证据不足", "遮挡、裁切或严重失焦致关键结构不可判，且无确凿异常"]
  ];

  const isMatched = rec.localization_status === "matched";
  const isRework = rec.localization_status && rec.localization_status !== "matched";

  card.innerHTML = `
    <div class="card-head">
      <div>
        <h2>#${{item.display_index}} · ${{item.hand_id}}</h2>
        <span class="badge">${{batchTag}}</span>
        <span class="badge" style="background:#eef2f7;color:#334155;">crop SHA: ${{item.crop_sha256.slice(0, 12)}}</span>
        ${{rec.submitted ? `<span class="badge ${{isRework ? "danger" : "ok"}}">${{isRework ? "已记录：需定位返工" : "已保存定标：" + rec.structure_grade}}</span>` : `<span class="badge warn">未提交</span>`}}
      </div>
      <div style="display:flex; gap:6px;">
        <button type="button" id="btnPrev" ${{idxInList <= 0 ? "disabled" : ""}}>← 上一题</button>
        <button type="button" id="btnNext" ${{idxInList >= list.length - 1 ? "disabled" : ""}}>下一题 →</button>
        <button type="button" class="danger" id="btnResetItem">重置本题</button>
      </div>
    </div>

    <div class="step-box ${{rec.step1_locked ? "locked" : ""}}">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
        <strong>第一步：仅看 448×448 无标记裁片，辨认目标手</strong>
        <span class="badge ${{rec.step1_locked ? "ok" : "warn"}}">${{rec.step1_locked ? "第一步已锁定，已揭示整图" : "整图已隐藏，请先完成第一步"}}</span>
      </div>
      <p class="hint" id="step1SummaryText">${{step1Summary}}</p>
      <div class="views">
        <div>
          <div class="crop-stage" id="cropStage" title="${{rec.step1_locked ? "第一步已锁定（如需改选请点右上角重置本题）" : "点击目标手上可见的一处"}}">
            <img src="${{item.crop_image}}" alt="448x448 无标记手部裁片" draggable="false">
            ${{clickDotHtml}}
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:10px;">
            <button type="button" id="btnAmbiguous" class="${{rec.step1_crop_selection === "ambiguous_target" ? "active" : ""}}" ${{rec.step1_locked ? "disabled" : ""}}>目标不唯一 / 无法区分</button>
            <button type="button" class="primary" id="btnLockStep1" ${{rec.step1_locked || !rec.step1_crop_selection ? "disabled" : ""}}>保存第一步选择并揭示整图核对</button>
          </div>
        </div>
        <div>
          ${{rec.step1_locked ? `
            <div class="locator-box">
              <img src="${{item.locator_image}}" id="locatorImg" alt="黄框整图定位">
            </div>
            <p class="hint">点击整图可放大查看完整像素。请核对第一步的裁片点击是否与黄框为同一只手。仅看整图才发现的错误不作裁片真值。</p>
          ` : `
            <div class="notice">
              <strong>盲审锁定中：</strong>在您保存第一步选择前，黄框整图保持隐藏。<br>
              请先仅凭左侧 448×448 模型输入裁片判断目标手：在目标手上点击一处可见位置；若画面中多只手无法区分哪只是目标，请直接点击“目标不唯一 / 无法区分”。
            </div>
          `}}
        </div>
      </div>
    </div>

    <div class="step-box ${{rec.step1_locked ? "" : "hidden"}}" id="step2Box">
      <strong>第二步：整图定位核对与裁片可见范围内定标</strong>
      <div class="field" style="margin-top:10px;">
        <label class="title">2.1 核对黄框整图后的定位结论（必选）</label>
        <div class="grid-2">
          ${{locOptions.map(([val, text]) => `
            <label class="radio-card ${{rec.localization_status === val ? "selected" : ""}}">
              <input type="radio" name="locStatus" value="${{val}}" ${{rec.localization_status === val ? "checked" : ""}}>
              ${{text}}
            </label>
          `).join("")}}
        </div>
      </div>

      ${{isRework ? `
        <div class="notice danger">
          <strong>定位需返工：</strong>点错、两手无法区分或框偏移均须先返工重框，<strong>不能记为 D</strong>。重框后将生成新裁片哈希，旧答案自动失效。
        </div>
        <div class="field">
          <label class="title">返工说明（必填：说明错手/无法区分/框偏移位置，方便重框）</label>
          <textarea id="reworkNote" placeholder="例如：裁片内左右两手紧贴无法区分目标；或黄框偏左未包住手腕...">${{escapeHtml(rec.rework_note)}}</textarea>
        </div>
      ` : ""}}

      ${{isMatched ? `
        <div class="notice">
          <strong>裁片定标口径：</strong>只根据 448×448 裁片可见范围判 A/B/C/D。遮挡、握持、自然并指或单纯画质问题不能判为结构异常；整人额外手臂或看不见五指均不足以判 C。
        </div>
        <div class="field">
          <label class="title">2.2 结构等级（必选）</label>
          <div class="grade-grid">
            ${{gradeOptions.map(([val, title, desc]) => `
              <label class="radio-card ${{rec.structure_grade === val ? "selected" : ""}}">
                <input type="radio" name="structGrade" value="${{val}}" ${{rec.structure_grade === val ? "checked" : ""}}>
                <strong>${{title}}</strong><br><span class="hint">${{desc}}</span>
              </label>
            `).join("")}}
          </div>
        </div>

        ${{rec.structure_grade === "A" ? `
          <div class="field">
            <label class="title">困难正常手特征（属于 A 类且存在以下场景时请勾选）</label>
            <div class="check-row">
              ${{HARD_TAGS.map(([val, label]) => `
                <label><input type="checkbox" class="hardTag" value="${{val}}" ${{(rec.hard_normal_tags || []).includes(val) ? "checked" : ""}}> ${{label}}</label>
              `).join("")}}
            </div>
          </div>
        ` : ""}}

        <div class="grid-2">
          <div class="field">
            <label class="title">2.3 可见程度 (visibility, 必选)</label>
            <select id="selVisibility" style="width:100%;">
              <option value="">-- 请选择 --</option>
              <option value="clear" ${{rec.visibility === "clear" ? "selected" : ""}}>clear（主要结构清晰可见）</option>
              <option value="partial" ${{rec.visibility === "partial" ? "selected" : ""}}>partial（局部遮挡或裁切，可见部分可判）</option>
              <option value="insufficient" ${{rec.visibility === "insufficient" ? "selected" : ""}}>insufficient（关键区域证据不足）</option>
            </select>
          </div>
          <div class="field">
            <label class="title">遮挡程度 (occlusion, 必选)</label>
            <select id="selOcclusion" style="width:100%;">
              <option value="">-- 请选择 --</option>
              <option value="none" ${{rec.occlusion === "none" ? "selected" : ""}}>none（无明显遮挡）</option>
              <option value="mild" ${{rec.occlusion === "mild" ? "selected" : ""}}>mild（轻度遮挡）</option>
              <option value="heavy" ${{rec.occlusion === "heavy" ? "selected" : ""}}>heavy（重度遮挡）</option>
            </select>
          </div>
          <div class="field">
            <label class="title">失焦/模糊 (blur_defocus, 必选)</label>
            <select id="selBlur" style="width:100%;">
              <option value="">-- 请选择 --</option>
              <option value="sharp" ${{rec.blur_defocus === "sharp" ? "selected" : ""}}>sharp（对焦清晰）</option>
              <option value="mild_blur" ${{rec.blur_defocus === "mild_blur" ? "selected" : ""}}>mild_blur（轻度失焦/模糊）</option>
              <option value="severe_blur" ${{rec.blur_defocus === "severe_blur" ? "selected" : ""}}>severe_blur（严重失焦/运动模糊）</option>
            </select>
          </div>
          <div class="field">
            <label class="title">裁片内可见邻手 (visible_neighbor_hand, 必选)</label>
            <select id="selNeighbor" style="width:100%;">
              <option value="">-- 请选择 --</option>
              <option value="no" ${{rec.visible_neighbor_hand === "no" ? "selected" : ""}}>no（裁片内仅见目标单手）</option>
              <option value="yes_same_person" ${{rec.visible_neighbor_hand === "yes_same_person" ? "selected" : ""}}>yes_same_person（同人另一只手入窗）</option>
              <option value="yes_other_person" ${{rec.visible_neighbor_hand === "yes_other_person" ? "selected" : ""}}>yes_other_person（他人之手入窗）</option>
              <option value="yes_uncertain" ${{rec.visible_neighbor_hand === "yes_uncertain" ? "selected" : ""}}>yes_uncertain（可见邻手，归属不明）</option>
            </select>
          </div>
          <div class="field">
            <label class="title">独立画质评价 (appearance, 必选)</label>
            <select id="selAppearance" style="width:100%;">
              <option value="">-- 请选择 --</option>
              <option value="natural" ${{rec.appearance === "natural" ? "selected" : ""}}>natural（自然）</option>
              <option value="minor" ${{rec.appearance === "minor" ? "selected" : ""}}>minor（轻微瑕疵/轻度涂抹）</option>
              <option value="major" ${{rec.appearance === "major" ? "selected" : ""}}>major（明显失真/塑料感/重影）</option>
              <option value="unknown" ${{rec.appearance === "unknown" ? "selected" : ""}}>unknown（无法判断）</option>
            </select>
          </div>
          <div class="field">
            <label class="title">画质依据 (可选)</label>
            <input type="text" id="appearanceEvidence" style="width:100%;" value="${{escapeHtml(rec.appearance_evidence)}}" placeholder="如：指缘轻微涂抹、皮肤纹理偏塑料">
          </div>
        </div>

        <div class="field">
          <label class="title">遮挡来源（有遮挡时勾选）</label>
          <div class="check-row">
            ${{OCC_SOURCES.map(([val, label]) => `
              <label><input type="checkbox" class="occSrc" value="${{val}}" ${{(rec.occlusion_sources || []).includes(val) ? "checked" : ""}}> ${{label}}</label>
            `).join("")}}
          </div>
        </div>

        <div class="field">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <label class="title" style="margin:0;">2.4 七项结构分项（对齐单手视觉质量盲评表）</label>
            <button type="button" id="btnFillClear" style="padding:3px 8px; font-size:12px;">将未填项快捷填为 clear</button>
          </div>
          <table class="checklist">
            <thead><tr><th>检查项</th><th>结论</th></tr></thead>
            <tbody>
              ${{STRUCTURE_FIELDS.map(([key, label]) => {{
                const cur = (rec.structure_checklist || {{}})[key] || "";
                const opts = key === "contact"
                  ? ["clear", "suspect", "defect", "unknown", "not_applicable"]
                  : ["clear", "suspect", "defect", "unknown"];
                return `<tr><td>${{label}}</td><td><select class="chkField" data-field="${{key}}">
                  <option value="">--</option>
                  ${{opts.map(o => `<option value="${{o}}" ${{cur === o ? "selected" : ""}}>${{o}}</option>`).join("")}}
                </select></td></tr>`;
              }}).join("")}}
            </tbody>
          </table>
        </div>

        <div class="field">
          <label class="title">2.5 裁片可见依据（必填：写清看得见的腕/掌/指与遮挡关系）</label>
          <textarea id="visibleEvidence" placeholder="例如：可见手腕、掌背和握杯柄的三段手指，杯身遮挡其余指尖...">${{escapeHtml(rec.visible_evidence)}}</textarea>
        </div>

        <div class="field ${{rec.structure_grade === "C" || rec.structure_grade === "B" ? "" : "hidden"}}" id="defectDetailBox">
          <label class="title">${{rec.structure_grade === "C" ? "2.6 判 C 必填三项依据（缺一不可）" : "2.6 异常细节说明（B 类建议填写）"}}</label>
          <div class="grid-2">
            <div>
              <span class="hint">具体位置 (defect_location)</span>
              <input type="text" id="defectLocation" style="width:100%;" value="${{escapeHtml(rec.defect_location)}}" placeholder="如：示指与中指中节交界处">
            </div>
            <div>
              <span class="hint">可见结构矛盾 (visible_contradiction)</span>
              <input type="text" id="visibleContradiction" style="width:100%;" value="${{escapeHtml(rec.visible_contradiction)}}" placeholder="如：两根指骨链在无遮挡处汇合为一端">
            </div>
          </div>
          <div style="margin-top:8px;">
            <span class="hint">排除遮挡 / 自然并指 / 单纯纹理的依据 (occlusion_exclusion)</span>
            <input type="text" id="occlusionExclusion" style="width:100%;" value="${{escapeHtml(rec.occlusion_exclusion)}}" placeholder="如：掌面完全朝向镜头，无遮挡物，且可见指节轮廓直接分叉/融合">
          </div>
        </div>

        <div class="field">
          <label><input type="checkbox" id="wholeOnlyFlag" ${{rec.whole_image_only_defect ? "checked" : ""}}> 备注：仅看整图才发现的缺陷（例如整人额外手臂；不作为裁片真值）</label>
        </div>
      ` : ""}}

      <div class="actions-bar">
        <div id="validationMsg" class="error-msg"></div>
        <div style="display:flex; gap:8px;">
          <button type="button" class="primary" id="btnSaveItem">保存本题</button>
          <button type="button" class="primary" id="btnSaveAndNext">保存并进入下一题 →</button>
        </div>
      </div>
    </div>
  `;

  // Wire up events
  document.getElementById("btnPrev").onclick = () => {{
    if (idxInList > 0) {{ state.currentId = list[idxInList - 1].hand_id; renderAll(); }}
  }};
  document.getElementById("btnNext").onclick = () => {{
    if (idxInList < list.length - 1) {{ state.currentId = list[idxInList + 1].hand_id; renderAll(); }}
  }};
  document.getElementById("btnResetItem").onclick = () => {{
    if (!confirm("确定清空本题的第一步点击与第二步所有标注内容吗？")) return;
    state.records[item.hand_id] = emptyRecord(item);
    saveStorage("已重置 " + item.hand_id);
    renderAll();
  }};

  const cropStage = document.getElementById("cropStage");
  if (!rec.step1_locked) {{
    cropStage.onclick = (evt) => {{
      const rect = cropStage.getBoundingClientRect();
      const x = Math.max(0, Math.min(448, ((evt.clientX - rect.left) / rect.width) * 448));
      const y = Math.max(0, Math.min(448, ((evt.clientY - rect.top) / rect.height) * 448));
      rec.step1_crop_selection = "point_clicked";
      rec.step1_click_xy = [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
      saveStorage();
      renderCard();
    }};
    document.getElementById("btnAmbiguous").onclick = () => {{
      rec.step1_crop_selection = "ambiguous_target";
      rec.step1_click_xy = null;
      saveStorage();
      renderCard();
    }};
    document.getElementById("btnLockStep1").onclick = () => {{
      if (!rec.step1_crop_selection) return;
      rec.step1_locked = true;
      rec.step1_saved_at = new Date().toISOString();
      if (rec.step1_crop_selection === "ambiguous_target" && !rec.localization_status) {{
        rec.localization_status = "ambiguous_target";
        rec.rework_required = true;
      }}
      saveStorage("已锁定第一步并揭示整图");
      renderAll();
    }};
  }}

  const locatorImg = document.getElementById("locatorImg");
  if (locatorImg) {{
    locatorImg.onclick = () => {{
      document.getElementById("lightboxImg").src = item.locator_image;
      document.getElementById("lightboxModal").classList.add("open");
    }};
  }}

  card.querySelectorAll('input[name="locStatus"]').forEach(el => {{
    el.onchange = () => {{
      rec.localization_status = el.value;
      if (el.value !== "matched") {{
        rec.rework_required = true;
        rec.structure_grade = null;
      }} else {{
        rec.rework_required = false;
      }}
      saveStorage();
      renderCard();
    }};
  }});

  card.querySelectorAll('input[name="structGrade"]').forEach(el => {{
    el.onchange = () => {{
      rec.structure_grade = el.value;
      if (el.value !== "A") rec.hard_normal_tags = [];
      saveStorage();
      renderCard();
    }};
  }});

  const bindVal = (id, field) => {{
    const el = document.getElementById(id);
    if (!el) return;
    el.onchange = el.oninput = () => {{
      rec[field] = el.type === "checkbox" ? el.checked : (el.value || null);
      if (field === "rework_note" || field === "visible_evidence" || field === "appearance_evidence" ||
          field === "defect_location" || field === "visible_contradiction" || field === "occlusion_exclusion") {{
        rec[field] = el.value;
      }}
      saveStorage();
    }};
  }};
  bindVal("reworkNote", "rework_note");
  bindVal("selVisibility", "visibility");
  bindVal("selOcclusion", "occlusion");
  bindVal("selBlur", "blur_defocus");
  bindVal("selNeighbor", "visible_neighbor_hand");
  bindVal("selAppearance", "appearance");
  bindVal("appearanceEvidence", "appearance_evidence");
  bindVal("visibleEvidence", "visible_evidence");
  bindVal("defectLocation", "defect_location");
  bindVal("visibleContradiction", "visible_contradiction");
  bindVal("occlusionExclusion", "occlusion_exclusion");
  bindVal("wholeOnlyFlag", "whole_image_only_defect");

  card.querySelectorAll(".hardTag").forEach(el => {{
    el.onchange = () => {{
      rec.hard_normal_tags = Array.from(card.querySelectorAll(".hardTag:checked")).map(x => x.value);
      saveStorage();
    }};
  }});
  card.querySelectorAll(".occSrc").forEach(el => {{
    el.onchange = () => {{
      rec.occlusion_sources = Array.from(card.querySelectorAll(".occSrc:checked")).map(x => x.value);
      saveStorage();
    }};
  }});
  card.querySelectorAll(".chkField").forEach(el => {{
    el.onchange = () => {{
      rec.structure_checklist = rec.structure_checklist || {{}};
      rec.structure_checklist[el.dataset.field] = el.value || null;
      saveStorage();
    }};
  }});
  const btnFillClear = document.getElementById("btnFillClear");
  if (btnFillClear) {{
    btnFillClear.onclick = () => {{
      rec.structure_checklist = rec.structure_checklist || {{}};
      STRUCTURE_FIELDS.forEach(([k]) => {{
        if (!rec.structure_checklist[k]) rec.structure_checklist[k] = "clear";
      }});
      saveStorage();
      renderCard();
    }};
  }}

  const saveCurrent = (advance) => {{
    const err = validateRecord(rec);
    const msgEl = document.getElementById("validationMsg");
    if (err) {{
      msgEl.className = "error-msg";
      msgEl.textContent = err;
      return;
    }}
    rec.reviewer_id = state.reviewer_id.trim();
    rec.review_role = state.review_role;
    rec.submitted = true;
    rec.submitted_at = new Date().toISOString();
    saveStorage("已提交 " + item.hand_id);
    if (advance) {{
      const nextTodo = list.slice(idxInList + 1).find(x => !getRec(x).submitted) || list[idxInList + 1];
      if (nextTodo) state.currentId = nextTodo.hand_id;
    }}
    renderAll();
  }};

  const btnSave = document.getElementById("btnSaveItem");
  const btnSaveNext = document.getElementById("btnSaveAndNext");
  if (btnSave) btnSave.onclick = () => saveCurrent(false);
  if (btnSaveNext) btnSaveNext.onclick = () => saveCurrent(true);
}}

function validateRecord(rec) {{
  const rid = (state.reviewer_id || "").trim();
  if (!rid) return "请先在顶部输入匿名评审 ID（例如 R1 或 R2）。";
  if (/(?:^|[\\W_])(ai|assistant|bot|auto|model|gpt|claude|gemini|codex|glimmer|had|hadm|sdpose|prelabel|synthetic)(?:$|[\\W_])/i.test(rid)) {{
    return "评审 ID 不能包含 AI/模型标识，请填写真实人工匿名 ID（如 R1 / R2）。";
  }}
  if (!rec.step1_locked || !rec.step1_crop_selection) return "请先完成并锁定第一步裁片目标辨认。";
  if (!rec.localization_status) return "请选择第二步定位核对结果。";
  if (rec.localization_status !== "matched") {{
    if (rec.structure_grade) return "定位失败/返工项不能填写结构等级或 D。";
    if (!(rec.rework_note || "").trim()) return "定位返工项请填写简短返工说明。";
    return null;
  }}
  if (!rec.structure_grade) return "请选择结构等级 A / B / C / D。";
  if (!rec.visibility || !rec.occlusion || !rec.blur_defocus || !rec.visible_neighbor_hand || !rec.appearance) {{
    return "请补全可见程度、遮挡、失焦、可见邻手和画质五项选择。";
  }}
  if (!(rec.visible_evidence || "").trim()) return "请填写裁片可见依据。";
  if (rec.structure_grade === "C") {{
    if (!(rec.defect_location || "").trim() || !(rec.visible_contradiction || "").trim() || !(rec.occlusion_exclusion || "").trim()) {{
      return "判 C 必须完整填写：具体位置、可见结构矛盾、排除遮挡的依据。";
    }}
  }}
  return null;
}}

function exportJsonl() {{
  const lines = CONFIG.items.map(item => {{
    const rec = Object.assign({{}}, getRec(item));
    delete rec.step1_locked;
    return JSON.stringify(rec);
  }});
  const blob = new Blob([lines.join("\\n") + "\\n"], {{ type: "application/x-ndjson;charset=utf-8" }});
  const rid = (state.reviewer_id || "draft").trim().replace(/[^a-zA-Z0-9_-]/g, "_");
  const stamp = new Date().toISOString().replace(/[:.]/g, "").slice(0, 15) + "Z";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `had_blind_${{CONFIG.split}}_${{rid}}_${{state.review_role}}_${{stamp}}.jsonl`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}}

function importJsonl(text) {{
  const byId = new Map(CONFIG.items.map(x => [x.hand_id, x]));
  let loaded = 0;
  let skippedStale = 0;
  text.split(/\\r?\\n/).forEach(line => {{
    const trimmed = line.trim();
    if (!trimmed) return;
    const obj = JSON.parse(trimmed);
    const item = byId.get(obj.hand_id);
    if (!item) return;
    if (obj.crop_sha256 !== item.crop_sha256) {{
      skippedStale += 1;
      return;
    }}
    const merged = Object.assign(emptyRecord(item), obj);
    merged.step1_locked = !!(merged.step1_saved_at || merged.submitted || merged.localization_status);
    state.records[item.hand_id] = merged;
    if (!state.reviewer_id && obj.reviewer_id) state.reviewer_id = obj.reviewer_id;
    if (obj.review_role) state.review_role = obj.review_role;
    loaded += 1;
  }});
  saveStorage(`已回读 ${{loaded}} 条` + (skippedStale ? `，跳过旧哈希 ${{skippedStale}} 条` : ""));
  renderAll();
  alert(`回读完成：载入 ${{loaded}} 条记录` + (skippedStale ? `，自动忽略 ${{skippedStale}} 条旧裁片哈希记录。` : "。"));
}}

function renderAll() {{
  updateHeaderStats();
  renderNavigator();
  renderCard();
}}

loadStorage();
document.getElementById("reviewerId").oninput = (e) => {{ state.reviewer_id = e.target.value; saveStorage(); }};
document.getElementById("reviewRole").onchange = (e) => {{ state.review_role = e.target.value; saveStorage(); }};
document.getElementById("btnExport").onclick = exportJsonl;
document.getElementById("btnClearDraft").onclick = () => {{
  if (!confirm("确定清空当前浏览器保存的全部草稿吗？清空前请先导出 JSONL 备份。")) return;
  localStorage.removeItem(STORAGE_KEY);
  state.records = {{}};
  saveStorage("已清空本机草稿");
  renderAll();
}};
document.getElementById("btnImport").onclick = () => document.getElementById("fileImport").click();
document.getElementById("fileImport").onchange = (e) => {{
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => importJsonl(String(reader.result || ""));
  reader.readAsText(file, "utf-8");
  e.target.value = "";
}};
document.getElementById("btnRubric").onclick = () => document.getElementById("rubricModal").classList.add("open");
document.getElementById("closeRubric").onclick = () => document.getElementById("rubricModal").classList.remove("open");
document.getElementById("rubricModal").onclick = (e) => {{
  if (e.target.id === "rubricModal") e.target.classList.remove("open");
}};
document.getElementById("lightboxModal").onclick = () => document.getElementById("lightboxModal").classList.remove("open");

renderAll();
</script>
</body>
</html>
"""


def verify_blind_html(
    html_path: Path,
    candidates: list[dict],
    originals: list[dict],
    blank_rows: list[dict],
    images_dir: Path,
) -> dict:
    """Verify the generated interactive blind HTML exposes zero hidden metadata or external assets."""
    html = html_path.read_text(encoding="utf-8")
    parser = BlindHtmlAuditParser()
    parser.feed(html)
    if parser.forbidden_tags:
        raise ValueError(f"Forbidden HTML tags in blind review page: {parser.forbidden_tags}")
    if parser.external_refs:
        raise ValueError(f"External references found in blind review page: {parser.external_refs}")

    # Extract embedded CONFIG JSON and verify strict blind fields.
    match = re.search(r"const CONFIG = (\{.*?\});\nconst STORAGE_KEY", html, re.S)
    if not match:
        raise ValueError("Could not locate CONFIG payload in blind review HTML")
    raw_cfg = match.group(1).replace("<\\/", "</")
    cfg = json.loads(raw_cfg)
    allowed_item_keys = {
        "display_index",
        "hand_id",
        "split",
        "calibration_batch",
        "crop_image",
        "locator_image",
        "crop_sha256",
        "crop_pixels_sha256",
        "locator_sha256",
        "crop_size",
    }
    html_ids = []
    for item in cfg["items"]:
        extra_keys = set(item) - allowed_item_keys
        if extra_keys:
            raise ValueError(f"Blind HTML item exposes unexpected keys: {extra_keys}")
        html_ids.append(item["hand_id"])
    cand_by_id = {c["hand_id"]: c for c in candidates}
    blank_ids = [r["hand_id"] for r in blank_rows]
    if html_ids != blank_ids or set(html_ids) != set(cand_by_id):
        raise ValueError("HTML, blank.jsonl, and candidates.jsonl hand_id sets disagree")

    # Verify zero leaked filenames, source labels, generator names, or AI notes in HTML.
    forbidden_literals = set()
    for orig in originals:
        img_name = Path(orig["image"]).name
        forbidden_literals.add(img_name)
        forbidden_literals.add(Path(orig["image"]).stem)
        forbidden_literals.add(orig["image"])
        if orig.get("annotation"):
            forbidden_literals.add(Path(orig["annotation"]).name)
        ev = orig.get("evidence") or {}
        for k in ("target", "supervisor_note", "change_reason"):
            text = str(ev.get(k) or "").strip()
            if len(text) >= 6:
                forbidden_literals.add(text)
    for token in ("severe", "mild", "unannotated", "original_level", "prior_slot", "ai_visual"):
        if token in raw_cfg:
            raise ValueError(f"Forbidden token {token!r} leaked into CONFIG JSON")
    for literal in forbidden_literals:
        if literal and literal in html:
            raise ValueError(f"Forbidden hidden value leaked into blind HTML: {literal!r}")

    # Verify image assets exist and match candidate SHA256s.
    expected_assets = set()
    for item in cfg["items"]:
        cand = cand_by_id[item["hand_id"]]
        if item["crop_sha256"] != cand["crop_sha256"] or item["locator_sha256"] != cand["locator_sha256"]:
            raise ValueError(f"Hash mismatch in HTML for {item['hand_id']}")
        crop_p = html_path.parent / item["crop_image"]
        loc_p = html_path.parent / item["locator_image"]
        if not crop_p.is_file() or not loc_p.is_file():
            raise ValueError(f"Missing review image asset for {item['hand_id']}")
        if sha256(crop_p) != cand["crop_sha256"] or sha256(loc_p) != cand["locator_sha256"]:
            raise ValueError(f"Asset SHA256 mismatch for {item['hand_id']}")
        expected_assets.add(crop_p.name)
        expected_assets.add(loc_p.name)
    actual_assets = {p.name for p in images_dir.iterdir() if p.is_file()}
    if actual_assets != expected_assets:
        raise ValueError("Unexpected or missing files in review/images/")

    return {
        "html_verified": True,
        "html_sha256": sha256(html_path),
        "items": len(html_ids),
        "assets_verified": len(actual_assets),
        "external_refs": 0,
        "leaked_hidden_values": 0,
    }


def validate_submitted_response(row: dict, protocol_version: str = PROTOCOL_VERSION) -> None:
    """Strictly validate a single submitted human blind review response."""
    if not row.get("submitted"):
        raise ValueError(f"Row is not marked submitted: {row.get('hand_id')}")
    if row.get("protocol_version") != protocol_version:
        raise ValueError(
            f"Protocol mismatch for {row.get('hand_id')}: "
            f"{row.get('protocol_version')!r} != {protocol_version!r}"
        )
    if not is_valid_human_reviewer_id(row.get("reviewer_id")):
        raise ValueError(f"Invalid or AI-like reviewer_id: {row.get('reviewer_id')!r}")
    if row.get("review_role") not in REVIEW_ROLES:
        raise ValueError(f"Invalid review_role: {row.get('review_role')!r}")
    step1 = row.get("step1_crop_selection")
    if step1 not in STEP1_SELECTIONS:
        raise ValueError(f"Missing or invalid Step 1 selection for {row.get('hand_id')}: {step1!r}")
    if step1 == "point_clicked":
        xy = row.get("step1_click_xy")
        if (
            not isinstance(xy, (list, tuple))
            or len(xy) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy)
            or not (0.0 <= float(xy[0]) <= CROP_PIXELS and 0.0 <= float(xy[1]) <= CROP_PIXELS)
        ):
            raise ValueError(f"Invalid Step 1 click_xy for {row.get('hand_id')}: {xy!r}")
    loc = row.get("localization_status")
    if loc not in LOCALIZATION_STATUSES:
        raise ValueError(f"Invalid localization_status for {row.get('hand_id')}: {loc!r}")

    grade = row.get("structure_grade")
    if loc != "matched":
        if grade is not None:
            raise ValueError(
                f"Localization failure ({loc}) cannot receive structure_grade {grade!r} "
                f"(must rework, never D): {row.get('hand_id')}"
            )
        if not str(row.get("rework_note") or "").strip():
            raise ValueError(f"Localization failure requires non-empty rework_note: {row.get('hand_id')}")
        return

    if grade not in VALID_LABELS:
        raise ValueError(f"Matched localization requires structure_grade in A/B/C/D: {row.get('hand_id')}")
    if row.get("visibility") not in VISIBILITY_VALUES:
        raise ValueError(f"Invalid visibility for {row.get('hand_id')}: {row.get('visibility')!r}")
    if row.get("occlusion") not in OCCLUSION_VALUES:
        raise ValueError(f"Invalid occlusion for {row.get('hand_id')}: {row.get('occlusion')!r}")
    if row.get("blur_defocus") not in BLUR_VALUES:
        raise ValueError(f"Invalid blur_defocus for {row.get('hand_id')}: {row.get('blur_defocus')!r}")
    if row.get("visible_neighbor_hand") not in NEIGHBOR_HAND_VALUES:
        raise ValueError(
            f"Invalid visible_neighbor_hand for {row.get('hand_id')}: {row.get('visible_neighbor_hand')!r}"
        )
    if row.get("appearance") not in APPEARANCE_VALUES:
        raise ValueError(f"Invalid appearance for {row.get('hand_id')}: {row.get('appearance')!r}")
    if not str(row.get("visible_evidence") or "").strip():
        raise ValueError(f"Missing visible_evidence for {row.get('hand_id')}")

    tags = row.get("hard_normal_tags") or []
    if not isinstance(tags, list) or any(t not in HARD_NORMAL_TAGS for t in tags):
        raise ValueError(f"Invalid hard_normal_tags for {row.get('hand_id')}: {tags!r}")
    if grade != "A" and tags:
        raise ValueError(f"hard_normal_tags only allowed on A grade: {row.get('hand_id')}")

    checklist = row.get("structure_checklist") or {}
    if not isinstance(checklist, dict):
        raise ValueError(f"Invalid structure_checklist for {row.get('hand_id')}")
    for field, val in checklist.items():
        if field not in STRUCTURE_FIELDS:
            raise ValueError(f"Unknown structure_checklist field {field!r}")
        if val is not None:
            allowed = CONTACT_VALUES if field == "contact" else STRUCTURE_VALUES
            if val not in allowed:
                raise ValueError(f"Invalid checklist value {field}={val!r}")

    if grade == "C":
        for req_field in ("defect_location", "visible_contradiction", "occlusion_exclusion"):
            if not str(row.get(req_field) or "").strip():
                raise ValueError(f"Grade C requires non-empty {req_field}: {row.get('hand_id')}")


def resolve_reviews(
    candidates: list[dict],
    originals: list[dict],
    responses: list[dict],
    *,
    split_name: str,
    target_quotas: dict[str, int] | None = None,
    protocol_version: str = PROTOCOL_VERSION,
    population_by_image: dict[str, dict] | None = None,
    pose_by_image: dict[str, dict] | None = None,
    require_dual_for_all: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """Aggregate raw human responses into confirmed split rows, rejections, and review_counts."""
    if target_quotas is None:
        target_quotas = DEV_QUOTAS if split_name == "dev" else PILOT_QUOTAS
    cand_by_id = {c["hand_id"]: c for c in candidates}
    orig_by_id = {o["hand_id"]: o for o in originals}
    if set(cand_by_id) != set(orig_by_id):
        raise ValueError("Candidates and original_labels hand_id sets disagree")

    active_by_id: dict[str, list[dict]] = defaultdict(list)
    stale_responses = 0
    unsubmitted_skipped = 0

    for raw in responses:
        if not raw.get("submitted"):
            unsubmitted_skipped += 1
            continue
        hid = raw.get("hand_id")
        if hid not in cand_by_id:
            raise ValueError(f"Response references unknown hand_id: {hid}")
        cand = cand_by_id[hid]
        if raw.get("crop_sha256") != cand["crop_sha256"]:
            # Stale response from an earlier box before rebox -> explicitly invalidated!
            stale_responses += 1
            continue
        validate_submitted_response(raw, protocol_version=protocol_version)
        active_by_id[hid].append(raw)

    confirmed_rows: list[dict] = []
    rejections: list[dict] = []
    matrix: dict[str, Counter] = {origin: Counter() for origin in ORIGINS}
    status_counts = Counter()
    confounder_rows: list[dict] = []
    disagreement_count = 0
    dual_reviewed_count = 0
    hard_normal_count = 0

    for cand in candidates:
        hid = cand["hand_id"]
        orig = orig_by_id[hid]
        origin = orig["source"]
        recs = active_by_id.get(hid, [])

        # Deduplicate per (reviewer_id, review_role), keeping the latest submission for the same actor/role.
        latest_by_actor: dict[tuple[str, str], dict] = {}
        for r in recs:
            latest_by_actor[(r["reviewer_id"].strip(), r["review_role"])] = r
        deduped = list(latest_by_actor.values())

        adjudicators = [r for r in deduped if r["review_role"] == "adjudicator"]
        independents = [r for r in deduped if r["review_role"] in ("primary", "secondary")]
        distinct_reviewers = {r["reviewer_id"].strip() for r in independents}

        pop_row = population_by_image.get(orig["image"]) if population_by_image else None
        other_had = (
            len(
                other_had_hands_in_crop(
                    cand["crop_window_xyxy"],
                    pop_row["local_hands"],
                    target_instance_id=orig.get("original_hand_instance_id"),
                )
            )
            if pop_row
            else 0
        )
        pose_rec = pose_by_image.get(orig["image"]) if pose_by_image else None
        other_pose = (
            len(other_pose_hands_in_crop(cand["crop_window_xyxy"], cand["hand_box_xyxy"], pose_rec["hands"]))
            if pose_rec
            else None
        )
        oob = crop_oob_fraction(cand["crop_window_xyxy"], cand["source_size"])
        side_px = short_side(cand["hand_box_xyxy"])

        outcome = "unreviewed"
        final_grade = None
        chosen_rec = None
        second_reviewer_id = None
        adjudicator_id = None

        if not deduped:
            outcome = "unreviewed"
        else:
            if len(distinct_reviewers) >= 2:
                dual_reviewed_count += 1
            loc_set = {r["localization_status"] for r in independents}
            grade_set = {r["structure_grade"] for r in independents if r["localization_status"] == "matched"}
            has_conflict = (len(loc_set) > 1) or (len(grade_set) > 1)
            if has_conflict:
                disagreement_count += 1

            if adjudicators:
                adj = adjudicators[-1]
                adjudicator_id = adj["reviewer_id"].strip()
                if adj["localization_status"] != "matched":
                    outcome = "localization_failed"
                    chosen_rec = adj
                else:
                    outcome = adj["structure_grade"]
                    final_grade = adj["structure_grade"]
                    chosen_rec = adj
                    others = sorted(distinct_reviewers - {adjudicator_id})
                    second_reviewer_id = others[0] if others else None
            elif has_conflict:
                outcome = "review"
                chosen_rec = independents[0]
            elif any(r["localization_status"] != "matched" for r in independents):
                outcome = "localization_failed"
                chosen_rec = next(r for r in independents if r["localization_status"] != "matched")
            else:
                # All independent reviewers agree on localization_status == 'matched' and the same grade.
                agreed_grade = next(iter(grade_set))
                needs_second = require_dual_for_all or (agreed_grade == "C")
                if needs_second and len(distinct_reviewers) < 2:
                    outcome = "pending_second_review"
                    chosen_rec = independents[0]
                else:
                    outcome = agreed_grade
                    final_grade = agreed_grade
                    chosen_rec = independents[0]
                    if len(distinct_reviewers) >= 2:
                        others = sorted(distinct_reviewers - {chosen_rec["reviewer_id"].strip()})
                        second_reviewer_id = others[0] if others else None

        matrix[origin][outcome] += 1
        status_counts[outcome] += 1

        confounder_rows.append({
            "hand_id": hid,
            "origin": origin,
            "outcome": outcome,
            "generator": orig["generator"],
            "hand_short_side_px": round(side_px, 2),
            "hand_short_side_bin": size_bin(side_px),
            "crop_oob_fraction": round(oob, 4),
            "other_had_hands_in_crop": other_had,
            "other_pose_hands_in_crop": other_pose,
            "visible_neighbor_hand": chosen_rec.get("visible_neighbor_hand") if chosen_rec else None,
        })

        if final_grade in VALID_LABELS and chosen_rec is not None:
            hard_tags = sorted(set(t for r in deduped for t in (r.get("hard_normal_tags") or [])))
            is_hard_normal = (final_grade == "A") and bool(hard_tags)
            if is_hard_normal:
                hard_normal_count += 1
            confirmed_rows.append({
                "hand_id": hid,
                "split": split_name,
                "group": cand["group"],
                "source_sha256": cand["source_sha256"],
                "source_size": cand["source_size"],
                "hand_box_xyxy": cand["hand_box_xyxy"],
                "crop_window_xyxy": cand["crop_window_xyxy"],
                "crop_size": cand["crop_size"],
                "crop_image": cand["crop_image"],
                "locator_image": cand["locator_image"],
                "crop_sha256": cand["crop_sha256"],
                "crop_pixels_sha256": cand["crop_pixels_sha256"],
                "locator_sha256": cand["locator_sha256"],
                "answer_crop_sha256": chosen_rec["crop_sha256"],
                "protocol_version": protocol_version,
                "human_verified": True,
                "localization_status": "matched",
                "structure_grade": final_grade,
                "hard_normal": is_hard_normal,
                "hard_normal_tags": hard_tags,
                "reviewer_id": chosen_rec["reviewer_id"].strip(),
                "second_reviewer_verified": second_reviewer_id is not None or adjudicator_id is not None,
                "second_reviewer_id": second_reviewer_id,
                "adjudicator_id": adjudicator_id,
                "adjudication_status": "adjudicated" if adjudicator_id else "agreed",
                "visibility": chosen_rec["visibility"],
                "occlusion": chosen_rec["occlusion"],
                "blur_defocus": chosen_rec["blur_defocus"],
                "visible_neighbor_hand": chosen_rec["visible_neighbor_hand"],
                "appearance": chosen_rec["appearance"],
                "visible_evidence": chosen_rec["visible_evidence"],
                "defect_location": chosen_rec.get("defect_location", ""),
                "visible_contradiction": chosen_rec.get("visible_contradiction", ""),
                "occlusion_exclusion": chosen_rec.get("occlusion_exclusion", ""),
                "whole_image_only_defect": bool(chosen_rec.get("whole_image_only_defect", False)),
                "generator": orig["generator"],
                "hand_short_side_px": round(side_px, 2),
                "hand_short_side_bin": size_bin(side_px),
                "crop_oob_fraction": round(oob, 4),
                "other_had_hands_in_crop": other_had,
                "other_pose_hands_in_crop": other_pose,
            })
        elif outcome in ("localization_failed", "review"):
            rejections.append({
                "hand_id": hid,
                "split": split_name,
                "group": cand["group"],
                "crop_sha256": cand["crop_sha256"],
                "reason": (
                    f"localization_{chosen_rec['localization_status']}"
                    if outcome == "localization_failed" and chosen_rec
                    else "inter_rater_disagreement_pending_adjudication"
                ),
                "outcome": outcome,
                "rework_note": chosen_rec.get("rework_note", "") if chosen_rec else "",
                "reviewer_ids": sorted({r["reviewer_id"].strip() for r in deduped}),
            })

    # Build strict row-total-verified cross-tabulation.
    buckets = ("A", "B", "C", "D", "pending_second_review", "review", "localization_failed", "unreviewed")
    origin_table = {}
    origin_expected = Counter(o["source"] for o in originals)
    for origin in ORIGINS:
        row_counts = {b: matrix[origin][b] for b in buckets}
        row_total = sum(row_counts.values())
        if row_total != origin_expected[origin]:
            raise ValueError(f"Row total mismatch for {origin}: {row_total} != {origin_expected[origin]}")
        row_counts["row_total"] = row_total
        origin_table[origin] = row_counts

    confirmed_grades = {g: status_counts[g] for g in VALID_LABELS}
    shortfalls = {g: max(0, target_quotas[g] - confirmed_grades[g]) for g in VALID_LABELS}
    summary = {
        "split": split_name,
        "protocol_version": protocol_version,
        "total_candidates": len(candidates),
        "human_verified_total": len(confirmed_rows),
        "confirmed_grades": confirmed_grades,
        "target_quotas": target_quotas,
        "quota_shortfalls": shortfalls,
        "quota_met": all(v == 0 for v in shortfalls.values()) and hard_normal_count >= MIN_HARD_NORMAL_PER_SPLIT,
        "hard_normal_a_count": hard_normal_count,
        "hard_normal_a_target_min": MIN_HARD_NORMAL_PER_SPLIT,
        "hard_normal_a_shortfall": max(0, MIN_HARD_NORMAL_PER_SPLIT - hard_normal_count),
        "status_counts": {b: status_counts[b] for b in buckets},
        "origin_to_final_counts": origin_table,
        "dual_reviewed_hands": dual_reviewed_count,
        "disagreement_hands": disagreement_count,
        "disagreement_rate": round(disagreement_count / dual_reviewed_count, 4) if dual_reviewed_count else None,
        "stale_crop_hash_responses_invalidated": stale_responses,
        "unsubmitted_rows_ignored": unsubmitted_skipped,
        "rejections_count": len(rejections),
        "confounders_by_outcome": summarize_confounders(confounder_rows, "outcome"),
        "confounders_by_origin": summarize_confounders(confounder_rows, "origin"),
    }
    return confirmed_rows, rejections, summary


def export_blind_review(
    *,
    candidates_path: Path,
    original_labels_path: Path,
    assets_root: Path,
    output_dir: Path,
    split_name: str,
    batch_label: str,
    population_path: Path | None = None,
    pose_cache_path: Path | None = None,
    calibration_per_origin: int = CALIBRATION_PER_ORIGIN,
    seed: int = CALIBRATION_SEED,
    review_subdir: str = "review",
) -> dict:
    """Export interactive blind review page, blank.jsonl, empty responses.jsonl, and initial review_counts."""
    candidates = read_rows(candidates_path)
    originals = read_rows(original_labels_path)
    if len(candidates) != len(originals):
        raise ValueError("Candidate and original label counts differ")

    pop_by_image = None
    if population_path and population_path.is_file():
        pop_by_image = {r["image"]: r for r in read_rows(population_path)}
    pose_by_image = None
    if pose_cache_path and pose_cache_path.is_file():
        pose_by_image = {r["image"]: r for r in read_rows(pose_cache_path)}

    calib_ids, calib_meta = select_calibration_ids(
        candidates,
        originals,
        population_by_image=pop_by_image,
        per_origin=calibration_per_origin,
        seed=seed,
    )
    calib_set = set(calib_ids)
    cand_by_id = {c["hand_id"]: dict(c) for c in candidates}
    orig_by_id = {o["hand_id"]: o for o in originals}

    rest_ids = [c["hand_id"] for c in candidates if c["hand_id"] not in calib_set]
    random.Random(seed + 1).shuffle(rest_ids)
    ordered_ids = calib_ids + rest_ids

    ordered_cands: list[dict] = []
    ordered_origs: list[dict] = []
    for hid in ordered_ids:
        cand = dict(cand_by_id[hid])
        cand["split"] = split_name
        cand["calibration_batch"] = 1 if hid in calib_set else 2
        ordered_cands.append(cand)
        ordered_origs.append(orig_by_id[hid])

    review_dir = output_dir / review_subdir
    images_dir = review_dir / "images"
    audit_dir = output_dir / "audit"
    images_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    # Copy & verify anonymous PNG assets so the review page is completely self-contained.
    for cand in ordered_cands:
        for key, sha_key in (("crop_image", "crop_sha256"), ("locator_image", "locator_sha256")):
            src = assets_root / cand[key]
            dst = review_dir / cand[key]
            if not src.is_file():
                raise FileNotFoundError(f"Missing source review asset: {src}")
            if sha256(src) != cand[sha_key]:
                raise ValueError(f"Source asset SHA256 mismatch: {src}")
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
            if sha256(dst) != cand[sha_key]:
                raise ValueError(f"Copied asset SHA256 mismatch: {dst}")

    blank_rows = [make_blank_response_row(c, PROTOCOL_VERSION) for c in ordered_cands]
    html = render_interactive_html(
        ordered_cands,
        split_name=split_name,
        batch_label=batch_label,
        protocol_version=PROTOCOL_VERSION,
    )
    html_path = review_dir / "index.html"
    html_path.write_text(html, encoding="utf-8")

    blank_path = review_dir / "blank.jsonl"
    if blank_path.exists():
        blank_path.unlink()
    write_rows(blank_path, blank_rows)

    calib_audit_path = audit_dir / f"{split_name}_calibration_selection.json"
    if calib_audit_path.exists():
        calib_audit_path.unlink()
    write_json(calib_audit_path, calib_meta)

    resp_path = audit_dir / ("responses.jsonl" if split_name == "train" else f"{split_name}_responses.jsonl")
    if not resp_path.exists():
        resp_path.write_text("", encoding="utf-8")
    rebox_path = audit_dir / ("rebox_history.jsonl" if split_name == "train" else f"{split_name}_rebox_history.jsonl")
    if not rebox_path.exists():
        rebox_path.write_text("", encoding="utf-8")

    html_check = verify_blind_html(html_path, ordered_cands, ordered_origs, blank_rows, images_dir)
    _, _, summary = resolve_reviews(
        ordered_cands,
        ordered_origs,
        [],
        split_name=split_name,
        protocol_version=PROTOCOL_VERSION,
        population_by_image=pop_by_image,
        pose_by_image=pose_by_image,
    )
    summary["review_html"] = str(html_path)
    summary["review_html_sha256"] = html_check["html_sha256"]
    summary["blank_jsonl"] = str(blank_path)
    summary["blank_jsonl_sha256"] = sha256(blank_path)
    summary["responses_jsonl"] = str(resp_path)
    summary["calibration_batch_size"] = len(calib_ids)
    summary["remaining_batch_size"] = len(rest_ids)
    return {
        "ordered_candidates": ordered_cands,
        "ordered_originals": ordered_origs,
        "html_verification": html_check,
        "review_summary": summary,
    }


def apply_rebox(
    *,
    candidates_path: Path,
    original_labels_path: Path,
    review_dir: Path,
    rebox_history_path: Path,
    dataset_root: Path,
    hand_id: str,
    new_box_xyxy: list[float],
    reason: str,
    actor: str,
) -> dict:
    """Rebox a candidate hand, update crop/locator PNGs & hashes, and record lineage so old answers invalidate."""
    candidates = read_rows(candidates_path)
    originals = read_rows(original_labels_path)
    cand_idx = next((i for i, c in enumerate(candidates) if c["hand_id"] == hand_id), None)
    if cand_idx is None:
        raise ValueError(f"Unknown hand_id for rebox: {hand_id}")
    cand = dict(candidates[cand_idx])
    orig = next(o for o in originals if o["hand_id"] == hand_id)

    x1, y1, x2, y2 = map(float, new_box_xyxy)
    w, h = cand["source_size"]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Invalid rebox coordinates {new_box_xyxy} for size {(w, h)}")

    img_path = dataset_root / orig["image"]
    if sha256(img_path) != cand["source_sha256"]:
        raise ValueError(f"Source image hash changed: {img_path}")

    old_crop_sha = cand["crop_sha256"]
    old_pixels_sha = cand["crop_pixels_sha256"]
    old_box = list(cand["hand_box_xyxy"])
    old_window = list(cand["crop_window_xyxy"])

    crop_path = review_dir / cand["crop_image"]
    locator_path = review_dir / cand["locator_image"]
    with Image.open(img_path) as raw:
        rgb = raw.convert("RGB")
        rgb.info.clear()
        crop_img, new_window = square_crop(rgb, [x1, y1, x2, y2])
        crop_img.save(crop_path, pnginfo=PngInfo())
        locator(rgb, [x1, y1, x2, y2]).save(locator_path, pnginfo=PngInfo())

    new_crop_sha = sha256(crop_path)
    new_pixels_sha = hashlib.sha256(crop_img.tobytes()).hexdigest()
    new_locator_sha = sha256(locator_path)
    if new_crop_sha == old_crop_sha:
        raise ValueError("Rebox produced an identical crop SHA256")

    cand["hand_box_xyxy"] = [x1, y1, x2, y2]
    cand["crop_window_xyxy"] = new_window
    cand["crop_sha256"] = new_crop_sha
    cand["crop_pixels_sha256"] = new_pixels_sha
    cand["locator_sha256"] = new_locator_sha
    cand["hand_box_status"] = "reboxed_pending_human_review"
    candidates[cand_idx] = cand

    tmp_cand = candidates_path.with_suffix(".jsonl.tmp")
    write_rows(tmp_cand, candidates)
    tmp_cand.replace(candidates_path)

    lineage = {
        "hand_id": hand_id,
        "reboxed_at": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "reason": reason,
        "old_box_xyxy": old_box,
        "new_box_xyxy": [x1, y1, x2, y2],
        "old_crop_window_xyxy": old_window,
        "new_crop_window_xyxy": new_window,
        "old_crop_sha256": old_crop_sha,
        "new_crop_sha256": new_crop_sha,
        "old_crop_pixels_sha256": old_pixels_sha,
        "new_crop_pixels_sha256": new_pixels_sha,
        "prior_answers_invalidated": True,
    }
    with rebox_history_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(lineage, ensure_ascii=False, separators=(",", ":")) + "\n")
    return lineage


def ingest_responses(
    *,
    candidates_path: Path,
    original_labels_path: Path,
    responses_store_path: Path,
    incoming_paths: list[Path],
    output_confirmed_path: Path,
    output_rejections_path: Path,
    output_counts_path: Path,
    split_name: str,
    population_path: Path | None = None,
    pose_cache_path: Path | None = None,
    require_dual_for_all: bool = False,
) -> dict:
    """Append newly exported human responses to responses.jsonl and recompute confirmed outputs."""
    candidates = read_rows(candidates_path)
    originals = read_rows(original_labels_path)
    cand_by_id = {c["hand_id"]: c for c in candidates}

    existing = read_rows(responses_store_path) if responses_store_path.is_file() else []
    appended: list[dict] = []
    for inc_path in incoming_paths:
        for row in read_rows(inc_path):
            if not row.get("submitted"):
                continue
            hid = row.get("hand_id")
            if hid not in cand_by_id:
                raise ValueError(f"Unknown hand_id in {inc_path}: {hid}")
            # Allow stale crop_sha256 rows into audit log only after basic schema sanity,
            # or validate active rows strictly right away!
            if row.get("crop_sha256") == cand_by_id[hid]["crop_sha256"]:
                validate_submitted_response(row, protocol_version=PROTOCOL_VERSION)
            elif not is_valid_human_reviewer_id(row.get("reviewer_id")):
                raise ValueError(f"Invalid reviewer_id on stale row: {row.get('reviewer_id')!r}")
            record = dict(row)
            record["ingested_from"] = inc_path.name
            record["ingested_at"] = datetime.now(timezone.utc).isoformat()
            appended.append(record)

    if appended:
        with responses_store_path.open("a", encoding="utf-8") as stream:
            for rec in appended:
                stream.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

    all_responses = existing + appended
    pop_by_image = {r["image"]: r for r in read_rows(population_path)} if (population_path and population_path.is_file()) else None
    pose_by_image = {r["image"]: r for r in read_rows(pose_cache_path)} if (pose_cache_path and pose_cache_path.is_file()) else None

    confirmed, rejections, summary = resolve_reviews(
        candidates,
        originals,
        all_responses,
        split_name=split_name,
        protocol_version=PROTOCOL_VERSION,
        population_by_image=pop_by_image,
        pose_by_image=pose_by_image,
        require_dual_for_all=require_dual_for_all,
    )
    for path, rows in ((output_confirmed_path, confirmed), (output_rejections_path, rejections)):
        tmp = path.with_suffix(path.suffix + ".tmp")
        write_rows(tmp, rows)
        tmp.replace(path)
    tmp_counts = output_counts_path.with_suffix(".json.tmp")
    write_json(tmp_counts, summary)
    tmp_counts.replace(output_counts_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export interactive blind review HTML, blank.jsonl, and counts")
    p_exp.add_argument("--candidates", type=Path, required=True)
    p_exp.add_argument("--original-labels", type=Path, required=True)
    p_exp.add_argument("--assets-root", type=Path, required=True)
    p_exp.add_argument("--output", type=Path, required=True)
    p_exp.add_argument("--split", choices=("train", "dev"), required=True)
    p_exp.add_argument("--batch-label", default="第一批 60 手")
    p_exp.add_argument("--population", type=Path)
    p_exp.add_argument("--pose-cache", type=Path)
    p_exp.add_argument("--calibration-per-origin", type=int, default=CALIBRATION_PER_ORIGIN)
    p_exp.add_argument("--seed", type=int, default=CALIBRATION_SEED)
    p_exp.add_argument("--review-subdir", default="review")

    p_ing = sub.add_parser("ingest", help="Ingest exported human JSONL responses and update counts/manifests")
    p_ing.add_argument("--candidates", type=Path, required=True)
    p_ing.add_argument("--original-labels", type=Path, required=True)
    p_ing.add_argument("--responses-store", type=Path, required=True)
    p_ing.add_argument("--incoming", type=Path, nargs="+", required=True)
    p_ing.add_argument("--output-confirmed", type=Path, required=True)
    p_ing.add_argument("--output-rejections", type=Path, required=True)
    p_ing.add_argument("--output-counts", type=Path, required=True)
    p_ing.add_argument("--split", choices=("train", "dev", "test"), required=True)
    p_ing.add_argument("--population", type=Path)
    p_ing.add_argument("--pose-cache", type=Path)
    p_ing.add_argument("--require-dual-for-all", action="store_true")

    p_rebox = sub.add_parser("rebox", help="Rebox a hand, regenerate crops, and invalidate old crop-hash answers")
    p_rebox.add_argument("--candidates", type=Path, required=True)
    p_rebox.add_argument("--original-labels", type=Path, required=True)
    p_rebox.add_argument("--review-dir", type=Path, required=True)
    p_rebox.add_argument("--rebox-history", type=Path, required=True)
    p_rebox.add_argument("--dataset", type=Path, default=ROOT)
    p_rebox.add_argument("--hand-id", required=True)
    p_rebox.add_argument("--box", type=float, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    p_rebox.add_argument("--reason", required=True)
    p_rebox.add_argument("--actor", required=True)

    args = parser.parse_args()
    if args.cmd == "export":
        res = export_blind_review(
            candidates_path=args.candidates,
            original_labels_path=args.original_labels,
            assets_root=args.assets_root,
            output_dir=args.output,
            split_name=args.split,
            batch_label=args.batch_label,
            population_path=args.population,
            pose_cache_path=args.pose_cache,
            calibration_per_origin=args.calibration_per_origin,
            seed=args.seed,
            review_subdir=args.review_subdir,
        )
        # Write ordered candidate & original manifests + empty confirmed/rejections files if absent.
        ordered_cands_path = args.output / f"{args.split}_candidates.jsonl"
        ordered_origs_path = args.output / "audit" / f"{args.split}_original_labels.jsonl"
        for p, rows in ((ordered_cands_path, res["ordered_candidates"]), (ordered_origs_path, res["ordered_originals"])):
            if p.exists():
                p.unlink()
            write_rows(p, rows)
        confirmed_path = args.output / f"{args.split}.jsonl"
        if not confirmed_path.exists():
            confirmed_path.write_text("", encoding="utf-8")
        rej_path = args.output / ("rejections.jsonl" if args.split == "train" else f"{args.split}_rejections.jsonl")
        if not rej_path.exists():
            rej_path.write_text("", encoding="utf-8")
        counts_path = args.output / (
            "review_counts.json" if args.split == "train" else f"{args.split}_review_counts.json"
        )
        if counts_path.exists():
            counts_path.unlink()
        write_json(counts_path, res["review_summary"])
        print(json.dumps({"html": res["html_verification"], "counts": str(counts_path)}, ensure_ascii=False))
    elif args.cmd == "ingest":
        summary = ingest_responses(
            candidates_path=args.candidates,
            original_labels_path=args.original_labels,
            responses_store_path=args.responses_store,
            incoming_paths=args.incoming,
            output_confirmed_path=args.output_confirmed,
            output_rejections_path=args.output_rejections,
            output_counts_path=args.output_counts,
            split_name=args.split,
            population_path=args.population,
            pose_cache_path=args.pose_cache,
            require_dual_for_all=args.require_dual_for_all,
        )
        print(json.dumps(summary, ensure_ascii=False))
    elif args.cmd == "rebox":
        lineage = apply_rebox(
            candidates_path=args.candidates,
            original_labels_path=args.original_labels,
            review_dir=args.review_dir,
            rebox_history_path=args.rebox_history,
            dataset_root=args.dataset,
            hand_id=args.hand_id,
            new_box_xyxy=args.box,
            reason=args.reason,
            actor=args.actor,
        )
        print(json.dumps(lineage, ensure_ascii=False))


if __name__ == "__main__":
    main()
