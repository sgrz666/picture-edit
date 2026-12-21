"""Independent five-arm evaluation aggregation, blind packets, and local HTML comparison viewer."""
from __future__ import annotations

from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Mapping, Sequence

from .config import assert_no_secrets, sha256_json
from .face_hand_credit import ARMS


PAIRWISE_COMPARISONS = (
    ("A", "D"),
    ("B", "D"),
    ("C", "D"),
    ("D", "E"),
)

CORE_METRICS = (
    ("identity_cosine", "人脸身份 glintr100 (raw cosine)"),
    ("worst_person_identity_cosine", "最差人物 glintr100 (raw cosine)"),
    ("face_miss_rate", "漏脸率 (越低越好)"),
    ("hands_placement", "Hands42 整图位置"),
    ("hands_gesture", "Hands42 相对腕点手势"),
    ("worst_hand_gesture", "最差手相对手势"),
    ("target_hand_structure", "目标端手部结构筛查"),
    ("pose_oks", "Body17 Pose OKS"),
    ("pose_pck_002", "Pose PCK@0.02"),
    ("person_count", "双人人数正确率"),
    ("background", "Source A 背景保真"),
)


def extract_group_metrics(group_arm_row: Mapping[str, Any]) -> dict[str, float | int | None]:
    """Normalize per-group metrics including worst-person and worst-hand breakdowns when present."""
    m = dict(group_arm_row.get("metrics") or {})
    out: dict[str, float | int | None] = {}
    for key, _ in CORE_METRICS:
        val = m.get(key)
        out[key] = float(val) if isinstance(val, (int, float)) and math.isfinite(val) else None
    if out["face_miss_rate"] is None:
        elig = m.get("identity_eligible")
        miss = m.get("identity_missing")
        if isinstance(elig, int) and elig > 0 and isinstance(miss, int):
            out["face_miss_rate"] = float(miss) / float(elig)
    if out["worst_person_identity_cosine"] is None:
        per_person = m.get("per_person_identity_cosine") or {}
        vals = [float(v) for v in per_person.values() if isinstance(v, (int, float)) and math.isfinite(v)]
        if vals:
            out["worst_person_identity_cosine"] = min(vals)
        elif out["identity_cosine"] is not None:
            out["worst_person_identity_cosine"] = out["identity_cosine"]
    if out["worst_hand_gesture"] is None:
        per_hand = m.get("per_hand_gesture") or {}
        vals = [float(v) for v in per_hand.values() if isinstance(v, (int, float)) and math.isfinite(v)]
        if vals:
            out["worst_hand_gesture"] = min(vals)
    return out


def paired_comparison(
    groups: Sequence[Mapping[str, Any]],
    arm_a: str,
    arm_b: str,
    *,
    tie_eps: float = 1e-4,
) -> dict[str, Any]:
    """Compute paired (arm_a - arm_b) summary with win/tie/loss, N, missing reasons, and note-level aggregation."""
    per_metric = {}
    for metric, label in CORE_METRICS:
        diffs = []
        by_note: dict[str, list[float]] = defaultdict(list)
        wins = ties = losses = 0
        missing_a = missing_b = 0
        for g in groups:
            arms = g.get("arms") or {}
            if arm_a not in arms or arm_b not in arms:
                missing_a += int(arm_a not in arms)
                missing_b += int(arm_b not in arms)
                continue
            va = extract_group_metrics(arms[arm_a]).get(metric)
            vb = extract_group_metrics(arms[arm_b]).get(metric)
            if va is None or vb is None:
                missing_a += int(va is None)
                missing_b += int(vb is None)
                continue
            d = va - vb
            diffs.append(d)
            note = str(g.get("note") or g.get("group_id"))
            by_note[note].append(d)
            if abs(d) <= tie_eps:
                ties += 1
            elif d > 0:
                wins += 1
            else:
                losses += 1
        note_means = [statistics.fmean(vals) for vals in by_note.values() if vals]
        se = (statistics.stdev(note_means) / math.sqrt(len(note_means))) if len(note_means) >= 2 else None
        per_metric[metric] = {
            "label": label,
            "mean_diff": statistics.fmean(diffs) if diffs else None,
            "note_mean_diff": statistics.fmean(note_means) if note_means else None,
            "note_se": se,
            "n_groups": len(diffs),
            "n_notes": len(note_means),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "missing_a": missing_a,
            "missing_b": missing_b,
        }
    return {"pair": f"{arm_a}_minus_{arm_b}", "arm_a": arm_a, "arm_b": arm_b, "metrics": per_metric}


def summarize_five_arm_eval(
    groups: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = ("parent", *ARMS),
    split_name: str = "validation_near_20",
    synthetic: bool = False,
) -> dict[str, Any]:
    """Aggregate per-arm metrics plus all required A-D, B-D, C-D, D-E, and Arm-Parent paired tables."""
    arm_tables = {}
    for arm in arms:
        table = {}
        for metric, label in CORE_METRICS:
            vals = []
            for g in groups:
                row = (g.get("arms") or {}).get(arm)
                if row is None:
                    continue
                v = extract_group_metrics(row).get(metric)
                if v is not None:
                    vals.append(v)
            table[metric] = {
                "label": label,
                "mean": statistics.fmean(vals) if vals else None,
                "measured": len(vals),
                "missing": len(groups) - len(vals),
            }
        arm_tables[arm] = table

    comparisons = {}
    for a, b in PAIRWISE_COMPARISONS:
        if a in arms and b in arms:
            comparisons[f"{a}_minus_{b}"] = paired_comparison(groups, a, b)
    if "parent" in arms:
        for arm in ARMS:
            if arm in arms:
                comparisons[f"{arm}_minus_parent"] = paired_comparison(groups, arm, "parent")
    return {
        "schema": "face_hand_five_arm_eval_v1",
        "split": split_name,
        "synthetic": bool(synthetic),
        "total_groups": len(groups),
        "arms": list(arms),
        "arm_summary": arm_tables,
        "paired_comparisons": comparisons,
    }


def build_blind_review_packet(
    groups: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = ("parent", *ARMS),
    seed: int = 20261221,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a blind human-review sheet (anonymous arm codes per group) and a separate private key."""
    rng = random.Random(seed)
    public_items = []
    private_key = {}
    for g in groups:
        gid = g["group_id"]
        present = [a for a in arms if a in (g.get("arms") or {})]
        perm = list(present)
        rng.shuffle(perm)
        code_map = {}
        options = []
        for idx, arm in enumerate(perm, 1):
            code = f"M{idx:02d}"
            code_map[code] = arm
            row = g["arms"][arm]
            options.append({
                "code": code,
                "image_path": (row.get("image") or {}).get("path"),
                "image_sha256": (row.get("image") or {}).get("sha256"),
            })
        public_items.append({
            "group_id": gid,
            "stratum": g.get("stratum"),
            "source_path": (g.get("source") or {}).get("path"),
            "pose_path": (g.get("pose") or {}).get("path"),
            "options": options,
            "human_verdict": {
                "best_face_identity": None, "best_hand_anatomy": None,
                "best_overall_preservation": None, "notes": "",
            },
        })
        private_key[gid] = code_map
    public_packet = {
        "schema": "face_hand_blind_review_public_v1",
        "seed": seed,
        "items": public_items,
    }
    key_packet = {
        "schema": "face_hand_blind_review_private_key_v1",
        "seed": seed,
        "mapping": private_key,
        "public_sha256": sha256_json(public_packet),
    }
    assert_no_secrets(public_packet, context="blind_review_public")
    return public_packet, key_packet


def render_comparison_html(
    output_path: Path,
    *,
    title: str,
    milestones: Mapping[str, Mapping[str, Any]],
    synthetic: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Render a local-only interactive HTML viewer for Parent vs A-E across U05/U10 and splits.

    Never fakes missing outputs: unexecuted arms or milestones are clearly marked UNEXECUTED / MISSING,
    and synthetic test runs carry a prominent SYNTHETIC banner.
    """
    payload = {
        "title": title,
        "synthetic": bool(synthetic),
        "metadata": dict(metadata or {}),
        "milestones": dict(milestones),
    }
    assert_no_secrets(payload, context="comparison_html")
    data_json = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    banner = (
        "<div class='banner synthetic'>SYNTHETIC / OFFLINE TEST TEMPLATE — 非真实模型训练产物</div>"
        if synthetic else
        "<div class='banner real'>LOCAL VERIFICATION VIEWER — 仅展示已核验真实产物，缺失项明确标示</div>"
    )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 16px; background: #f6f8fb; color: #1a2433; }}
  .banner {{ padding: 10px 14px; border-radius: 6px; font-weight: 600; margin-bottom: 12px; }}
  .banner.synthetic {{ background: #fff3cd; border: 1px solid #ffda6a; color: #664d03; }}
  .banner.real {{ background: #e8f4fd; border: 1px solid #9ec5fe; color: #084298; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 12px 0; padding: 10px; background: #fff; border: 1px solid #dce3ec; border-radius: 6px; }}
  button, select {{ padding: 6px 10px; border: 1px solid #c5d0de; border-radius: 4px; background: #fff; cursor: pointer; }}
  button.active {{ background: #1d4ed8; color: #fff; border-color: #1d4ed8; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 12px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #d7dfe9; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #eef2f7; }}
  .card {{ background: #fff; border: 1px solid #d7dfe9; border-radius: 6px; padding: 12px; margin: 14px 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; margin-top: 8px; }}
  .tile {{ border: 1px solid #e1e7ef; border-radius: 4px; padding: 6px; background: #fafbfd; }}
  .tile img {{ width: 100%; height: auto; display: block; border-radius: 3px; }}
  .missing {{ padding: 28px 10px; text-align: center; background: #f1f3f5; color: #6c757d; font-weight: 600; border-radius: 4px; }}
  .meta {{ font-size: 12px; color: #4a5568; margin-top: 4px; line-height: 1.4; }}
</style>
</head>
<body>
<h1>{escape(title)}</h1>
{banner}
<div class="toolbar">
  <label>Milestone: <select id="milestoneSel"></select></label>
  <label>View:
    <select id="viewSel">
      <option value="full">整图 (Full)</option>
      <option value="face">人脸 (Face)</option>
      <option value="left_hand">左手 (Left Hand)</option>
      <option value="right_hand">右手 (Right Hand)</option>
      <option value="interaction">交互 (Interaction)</option>
    </select>
  </label>
  <label><input type="checkbox" id="blindChk"> 盲审模式 (隐藏臂名)</label>
  <span id="armToggles"></span>
</div>
<div id="summaryBox"></div>
<div id="groupsBox"></div>
<script>
const DATA = {data_json};
const ALL_ARMS = ["parent", "A", "B", "C", "D", "E"];
let activeArms = new Set(ALL_ARMS);

function fmt(v) {{ return (v === null || v === undefined) ? "不可测 / MISSING" : Number(v).toFixed(4); }}

function init() {{
  const msel = document.getElementById("milestoneSel");
  Object.keys(DATA.milestones).forEach(k => {{
    const opt = document.createElement("option");
    opt.value = k; opt.textContent = k;
    msel.appendChild(opt);
  }});
  const toggles = document.getElementById("armToggles");
  ALL_ARMS.forEach(a => {{
    const btn = document.createElement("button");
    btn.textContent = a; btn.className = "active";
    btn.onclick = () => {{
      if (activeArms.has(a)) {{ activeArms.delete(a); btn.className = ""; }}
      else {{ activeArms.add(a); btn.className = "active"; }}
      render();
    }};
    toggles.appendChild(btn);
  }});
  msel.onchange = render;
  document.getElementById("viewSel").onchange = render;
  document.getElementById("blindChk").onchange = render;
  render();
}}

function render() {{
  const mkey = document.getElementById("milestoneSel").value;
  const view = document.getElementById("viewSel").value;
  const blind = document.getElementById("blindChk").checked;
  const ms = DATA.milestones[mkey] || {{}};
  const summary = ms.summary || {{}};
  const groups = ms.groups || [];
  let sh = "<h2>汇总指标 (" + mkey + ")</h2>";
  if (!Object.keys(summary.arm_summary || {{}}).length) {{
    sh += "<p class='missing'>本阶段尚未执行评测 (UNEXECUTED)</p>";
  }} else {{
    const metricKeys = Object.keys(Object.values(summary.arm_summary)[0] || {{}});
    sh += "<table><thead><tr><th>臂</th>" + metricKeys.map(k => "<th>" + k + "</th>").join("") + "</tr></thead><tbody>";
    Object.entries(summary.arm_summary).forEach(([arm, row]) => {{
      if (!activeArms.has(arm)) return;
      sh += "<tr><td><b>" + (blind ? "MASKED" : arm) + "</b></td>" +
        metricKeys.map(k => "<td>" + fmt(row[k] && row[k].mean) + " (" + ((row[k] && row[k].measured) || 0) + ")</td>").join("") + "</tr>";
    }});
    sh += "</tbody></table>";
  }}
  document.getElementById("summaryBox").innerHTML = sh;

  const box = document.getElementById("groupsBox");
  box.innerHTML = "";
  groups.forEach((g, gidx) => {{
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = "<h3>#" + (gidx + 1) + " " + g.group_id + " <small>(" + (g.stratum || g.scene || "") + ")</small></h3>";
    const grid = document.createElement("div");
    grid.className = "grid";
    [["Source A", g.source && g.source.path], ["Target Pose", g.pose && g.pose.path]].forEach(([lbl, src]) => {{
      const t = document.createElement("div");
      t.className = "tile";
      t.innerHTML = "<b>" + lbl + "</b>" + (src ? "<img loading='lazy' src='" + src + "'>" : "<div class='missing'>MISSING</div>");
      grid.appendChild(t);
    }});
    const armOrder = ALL_ARMS.filter(a => activeArms.has(a));
    armOrder.forEach((arm, idx) => {{
      const row = (g.arms || {{}})[arm];
      const t = document.createElement("div");
      t.className = "tile";
      const label = blind ? ("Model-" + (idx + 1)) : arm;
      if (!row) {{
        t.innerHTML = "<b>" + label + "</b><div class='missing'>UNEXECUTED / MISSING</div>";
      }} else {{
        const imgPath = (row.views && row.views[view]) || (row.image && row.image.path);
        const m = row.metrics || {{}};
        t.innerHTML = "<b>" + label + "</b>" +
          (imgPath ? "<img loading='lazy' src='" + imgPath + "'>" : "<div class='missing'>NO IMAGE (" + view + ")</div>") +
          "<div class='meta'>ID=" + fmt(m.identity_cosine) + " | HandG=" + fmt(m.hands_gesture) +
          " | Pose=" + fmt(m.pose_oks) + " | BG=" + fmt(m.background) + " | N=" + (m.person_count ?? "N/A") + "</div>";
      }}
      grid.appendChild(t);
    }});
    card.appendChild(grid);
    box.appendChild(card);
  }});
}}
init();
</script>
</body></html>"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
