#!/usr/bin/env python3
"""Build all 7 mandatory offline HTML visualization pages (01..07) with zero broken links."""
from __future__ import annotations

import hashlib
import html
import json
import random
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "output/results"
EVAL = ROOT / "output/eval"
ROIS = ROOT / "output/rois"
REPORT = ROOT / "report"

# Deterministic Chinese mappings for structured JSON fields
ZH_FIELD = {
    "head_turn": "头朝向", "turn": "头朝向",
    "head_pitch": "俯仰", "chin": "俯仰",
    "head_tilt": "侧倾",
    "gaze": "视线",
    "eye_image_left": "画面左眼", "eye_image_right": "画面右眼", "eyes": "眼态",
    "eyebrows": "眉毛",
    "lips": "嘴唇",
    "mouth_corners": "嘴角",
    "teeth": "牙齿",
    "expression": "表情",
    "gesture": "手势",
    "palm_direction": "掌心朝向",
    "thumb": "拇指", "index": "食指", "middle": "中指", "ring": "无名指", "little": "小指",
    "contact": "接触区域",
    "occlusion": "遮挡状态",
}

ZH_VAL = {
    "frontal": "正对镜头", "image_left": "画面左侧", "image_right": "画面右侧", "left": "画面左侧", "right": "画面右侧",
    "level": "水平", "slightly_up": "微仰", "up": "上仰", "slightly_down": "微低", "down": "低头",
    "camera": "直视镜头", "upper_left": "画面左上", "upper_right": "画面右上", "lower_left": "画面左下", "lower_right": "画面右下",
    "open": "睁开", "narrowed": "眯起", "closed": "闭合", "wink_left": "左眨眼", "wink_right": "右眨眼",
    "relaxed": "放松", "raised": "微抬", "slightly_raised": "轻扬", "furrowed": "皱眉", "lowered": "下垂",
    "slightly_parted": "微张", "parted": "张开", "wide_open": "大张", "wide": "大张",
    "hidden": "未露齿", "slightly_visible": "微露齿", "visible": "露齿可见",
    "neutral": "平静中性", "smile": "微笑", "big_smile": "灿烂大笑", "laugh": "大笑", "playful": "俏皮", "pout": "嘟嘴", "calm": "平静", "other": "其他",
    "peace_sign": "比耶 V 字", "pointing_index": "单指食指指点", "open_palm": "张开手掌", "relaxed_open": "自然放松微张",
    "curled_grip": "弯曲握持", "pinch": "指尖轻捏", "loose_fist": "松拳", "salute_flat": "平掌敬礼/遮额",
    "cupping_face": "托腮/贴脸", "supporting_press": "按压支撑", "resting_flat": "平放贴靠",
    "toward_camera": "朝向镜头", "away_from_camera": "背向镜头(手背朝镜)", "inward_toward_body": "朝向身体/脸部",
    "upward": "朝上", "downward": "朝下", "sideways": "朝侧方",
    "extended": "伸直", "curved": "微弯", "folded": "弯曲收拢", "tucked": "内收", "occluded": "被遮挡",
    "none": "无", "cheek": "脸颊", "chin_jaw": "下巴/下颌", "forehead": "额头", "other_hand": "另一只手",
    "torso_waist_hip": "躯干/腰胯", "lap_thigh": "腿/膝", "surface_support": "支撑面", "held_item": "握持接触点",
    "partial_self": "自身局部遮挡", "partial_body_or_sleeve": "身体/袖口局部遮挡", "partial_foreground": "前景局部遮挡",
    "mostly_occluded": "高度遮挡/不可见",
    "unknown": "未知(unknown)",
}

STAGE0_QA_NOTES = {
    "079": "F1/F2 完整；H1 握持清晰、H2 腰侧轻卷；无旁人干扰。",
    "342": "F1/F2/H3 均完整；H1 托颊、H2 搭膝清晰；远景路人未进入裁图。",
    "847": "F1/F2 完整（小脸 86×108）；H3 完整框住双手前伸，前景黄叶虚化遮挡指尖，双手均属主人物。",
    "1122": "F1/F2 完整；H1 高举剪刀手极清晰；H2 落于毛衣下摆/草地（实际左手藏于身后遮挡）。",
    "845": "F1/F2 完整；H1 腿上花茎手清晰；H2 误落肩发（k=11, 28px）被质量门禁成功标为 low_suspected_false。",
    "228": "F1/F2/H3 完整；H1 额前平掌、H2 撑石台（右边补黑边，手指完整）。",
    "293": "F1/F2 完整；H1 食指前指清晰；H2 叉腰手腕可见、手指藏于腰后。",
    "518": "F1/F2/H3 完整；H1 藏于条纹袖口内（校准为 medium_occluded 并并入 H3），H2 露弯曲指尖贴下颌。",
    "349": "F1/F2/H3 完整；双手对称托腮清晰，H3 完整保留双臂与面部侧倾。",
    "469": "F1/F2/H3 完整；近侧手背朝镜张开、远侧手被遮挡在后，无旁人手。",
    "1247": "F1/F2/H3 完整；大侧脸仰头清晰，H3 完整保留双手近距轻捏交互。",
    "897": "F1/F2 完整；H1 左下垂手受原图底边裁切（补黑边）；H2 右侧竖直扶面手指完整。",
    "1290": "F1/F2 完整；H1 为 6 点塌缩伪框（wgap=2.06T）被质量门禁成功拦截；H2 摊掌朝上清晰。",
    "489": "F1/F2 完整；H1/H2 分别清晰捕捉左右撑栏双手，无手指裁断。",
    "1238": "F1/F2/H3 完整；H1 几乎完全藏于书页后（重度遮挡），H2 贴下颌手极清晰。",
    "1086": "F1/F2 完整；H1 腿面平放五指清晰；H2 手腕以下隐入薄纱裙摆内（重度遮挡）。",
}

NAV_ITEMS = [
    ("01_局部裁剪质量审阅.html", "01 局部裁剪质量审阅"),
    ("02_面部动作识别对照.html", "02 面部动作识别对照"),
    ("03_手部动作识别对照.html", "03 手部动作识别对照"),
    ("04_完整提示词重写对照.html", "04 完整提示词重写对照"),
    ("05_错误案例分析.html", "05 错误案例分析"),
    ("06_推理成本对照.html", "06 推理成本对照"),
    ("07_随机盲评.html", "07 随机盲评"),
]

COMMON_CSS = """
  * { box-sizing: border-box; }
  body { font: 14px/1.55 system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; margin: 0; padding: 20px 24px 48px; background: #f4f6f9; color: #1e293b; }
  h1 { margin: 0 0 8px; font-size: 22px; color: #0f172a; }
  h2 { margin: 22px 0 10px; font-size: 17px; color: #0f172a; border-left: 4px solid #2563eb; padding-left: 10px; }
  h3 { margin: 14px 0 6px; font-size: 15px; color: #1e3a8a; }
  .nav { margin-bottom: 18px; display: flex; flex-wrap: wrap; gap: 8px; position: sticky; top: 0; z-index: 20; background: #f4f6f9; padding: 10px 0; border-bottom: 1px solid #dbe4ef; }
  .nav a { text-decoration: none; padding: 6px 12px; border-radius: 6px; background: #e2ecf8; color: #1d4ed8; font-weight: 600; font-size: 13px; }
  .nav a.active { background: #1d4ed8; color: #fff; }
  .card { background: #fff; border: 1px solid #d9e2ec; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; box-shadow: 0 1px 3px rgba(15,23,42,.04); }
  .kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin: 12px 0 16px; }
  .kpi { background: #fff; border: 1px solid #d9e2ec; border-radius: 8px; padding: 10px 12px; }
  .kpi .k { font-size: 12px; color: #64748b; }
  .kpi .v { font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 2px; }
  .kpi .s { font-size: 11px; color: #475569; margin-top: 2px; }
  table { border-collapse: collapse; width: 100%; background: #fff; margin-bottom: 16px; font-size: 13px; }
  th, td { border: 1px solid #d8e1ea; padding: 8px 9px; vertical-align: top; text-align: left; }
  th { background: #eaf2fb; color: #0f172a; font-weight: 600; }
  thead th { position: sticky; top: 49px; z-index: 5; }
  img.thumb { max-width: 155px; max-height: 175px; border-radius: 4px; border: 1px solid #cbd5e1; display: block; }
  img.thumb-sm { max-width: 115px; max-height: 130px; border-radius: 4px; border: 1px solid #cbd5e1; display: block; }
  .img-strip { display: flex; flex-wrap: wrap; gap: 6px; align-items: flex-start; }
  .img-box { text-align: center; }
  .img-cap { font-size: 11px; color: #475569; margin-top: 2px; max-width: 155px; word-break: break-word; }
  .tag { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; margin: 1px 2px 1px 0; }
  .ok { background: #dcfce7; color: #166534; }
  .warn { background: #fef3c7; color: #92400e; }
  .bad { background: #fee2e2; color: #991b1b; }
  .info { background: #e0f2fe; color: #075985; }
  .muted { background: #f1f5f9; color: #475569; }
  .zh { color: #0f172a; background: #f8fafc; border-left: 3px solid #60a5fa; padding: 5px 8px; margin: 5px 0; border-radius: 0 4px 4px 0; font-size: 12.5px; }
  .en { color: #334155; font-size: 12px; margin: 4px 0; word-break: break-word; }
  .kv { font-size: 12px; line-height: 1.45; }
  .kv span.bad-f { background: #fee2e2; color: #991b1b; padding: 0 3px; border-radius: 3px; font-weight: 600; }
  .kv span.ok-f { color: #166534; }
  .kv span.unk-f { background: #fef3c7; color: #92400e; padding: 0 3px; border-radius: 3px; }
  details { margin-top: 4px; font-size: 11.5px; color: #475569; }
  details summary { cursor: pointer; color: #2563eb; }
  pre.raw { white-space: pre-wrap; word-break: break-word; background: #0f172a; color: #e2e8f0; padding: 8px; border-radius: 6px; font-size: 11px; max-height: 180px; overflow: auto; }
  .btn { cursor: pointer; border: 1px solid #2563eb; background: #2563eb; color: #fff; padding: 7px 14px; border-radius: 6px; font-weight: 600; font-size: 13px; }
  .btn.sec { background: #fff; color: #1d4ed8; }
"""


def nav_html(active_file: str) -> str:
    links = []
    for fname, label in NAV_ITEMS:
        cls = ' class="active"' if fname == active_file else ""
        links.append(f'<a{cls} href="{fname}">{html.escape(label)}</a>')
    return '<div class="nav">' + "".join(links) + "</div>"


def page_shell(active_file: str, title: str, body: str, extra_js: str = "") -> str:
    return (
        f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{COMMON_CSS}</style></head><body>"
        f"{nav_html(active_file)}{body}{extra_js}</body></html>"
    )


def rel_roi(server_path: str | None) -> str | None:
    if not server_path:
        return None
    name = Path(server_path).name
    if not (ROIS / name).is_file():
        raise FileNotFoundError(f"Missing local ROI image for link check: {ROIS / name}")
    return f"../output/rois/{name}"


def img_tag(server_path: str | None, cap: str, small: bool = False) -> str:
    src = rel_roi(server_path)
    if not src:
        return f'<div class="img-box"><div class="tag muted">无</div><div class="img-cap">{html.escape(cap)}</div></div>'
    cls = "thumb-sm" if small else "thumb"
    return (
        f'<div class="img-box"><a href="{html.escape(src)}" target="_blank">'
        f'<img class="{cls}" loading="lazy" src="{html.escape(src)}"></a>'
        f'<div class="img-cap">{html.escape(cap)}</div></div>'
    )


def struct_to_zh_html(d: dict[str, Any], checks: dict[str, bool] | None = None) -> str:
    lines = []
    key_check_map = {
        "teeth": "teeth", "lips": "lips", "expression": "expression",
        "head_turn": "head_turn", "turn": "head_turn",
        "head_pitch": "head_pitch", "chin": "head_pitch",
        "gaze": "gaze", "eyes": "eyes", "eye_image_left": "eyes", "eye_image_right": "eyes",
    }
    for k, v in d.items():
        if k == "hands":
            continue
        fk = ZH_FIELD.get(k, k)
        fv = ZH_VAL.get(str(v), str(v))
        ck = key_check_map.get(k)
        if str(v) == "unknown":
            val_html = f'<span class="unk-f">{html.escape(fv)}</span>'
        elif checks and ck in checks:
            val_html = f'<span class="{"ok-f" if checks[ck] else "bad-f"}">{html.escape(fv)}</span>'
        else:
            val_html = html.escape(fv)
        lines.append(f"<b>{html.escape(fk)}</b>: {val_html}")
    return '<div class="kv">' + "<br>".join(lines) + "</div>"


def load_all_zh() -> dict[str, str]:
    zh = {}
    for fname in ("zh_reused_q0_q1.json", "zh_part1.json", "zh_part2.json"):
        p = EVAL / fname
        if p.is_file():
            zh.update(json.loads(p.read_text(encoding="utf-8")))
    return zh


# =============================================================================
# PAGE 01: 局部裁剪质量审阅
# =============================================================================
def build_page_01(samples: list[dict]) -> None:
    rows = []
    high_cnt = sum(1 for s in samples for h in s["hands"] if h["quality"]["tier"] == "high")
    med_cnt = sum(1 for s in samples for h in s["hands"] if h["quality"]["tier"] == "medium_occluded")
    low_cnt = sum(1 for s in samples for h in s["hands"] if h["quality"]["tier"] == "low_suspected_false")
    h3_cnt = sum(1 for s in samples if s["h3_interaction"] is not None)

    for s in samples:
        sid = s["short_id"]
        gg = s["global_geom"]
        rp = s["routing_plan_q4"]
        risk = '<span class="tag bad">多人/前景风险</span>' if gg["bystander_risk"] else '<span class="tag ok">单人</span>'
        meta = (
            f"<b>{sid}</b> {risk}<br><small>{html.escape(s['pair_id'])}</small><br>"
            f"原图: {s['target_hw'][1]}×{s['target_hw'][0]}<br>"
            f"人数: raw={gg['raw_persons_detected']} / fg={gg['fg_persons_detected']}<br>"
            f"头部侧倾: {gg['head_roll_deg']}° ({gg['head_tilt_geom']})<br>"
            f"人脸原宽×高: {s['face_f1']['raw_face_wh'][0]:.0f}×{s['face_f1']['raw_face_wh'][1]:.0f}px<br>"
            f"Q4 路由: <b>{rp['total_calls']} 次</b> ({html.escape(rp['scenario'])})<br>"
            f"SDPose 偏差: {s['sdpose_cross_check_max_diff_px']}px"
            f'<div class="zh"><b>Stage 0 视觉 QA：</b>{html.escape(STAGE0_QA_NOTES.get(sid, ""))}</div>'
        )
        h_cells = []
        for i in range(2):
            if i < len(s["hands"]):
                h = s["hands"][i]
                q, g = h["quality"], h["geom"]
                tcls = "ok" if q["tier"] == "high" else ("warn" if q["tier"] == "medium_occluded" else "bad")
                h_cells.append(
                    '<div class="img-strip">'
                    + img_tag(h["h1"]["path"], f"H1 1.5× {h['h1']['wh']}", small=True)
                    + img_tag(h["h2"]["path"], f"H2 2.2× {h['h2']['wh']}", small=True)
                    + "</div>"
                    + f'<div class="kv"><span class="tag {tcls}">{q["tier"]}</span> '
                    + f"点={q['valid_kpts_030']}/21 跨度={q['raw_span_wh'][0]:.0f}×{q['raw_span_wh'][1]:.0f}px "
                    + f"置信={q['mean_conf']:.2f} 腕隙={q['wrist_gap_over_T']}T<br>"
                    + f"画面位={g['screen_position']} 举过头={g['above_head']} 距脸={g['d_face_over_T']}T "
                    + f"越界={q['oob_ratio_h1']}/{q['oob_ratio_h2']}"
                    + (f"<br>标记: {', '.join(q['flags'])}" if q["flags"] else "")
                    + "</div>"
                )
            else:
                h_cells.append('<span class="tag muted">未检出</span>')

        h3 = s["h3_interaction"]
        h3_html = (
            img_tag(h3["path"], f"H3 {h3['kind']} {h3['wh']} hands={h3['involved_hand_ids']}", small=True)
            if h3
            else '<span class="tag muted">无需交互裁剪</span>'
        )
        f1_cap = f"F1 1.3× {s['face_f1']['wh']} oob={s['face_f1']['oob_ratio']}"
        f2_cap = f"F2 1.8× {s['face_f2']['wh']} oob={s['face_f2']['oob_ratio']}"
        rows.append(
            f"<tr><td>{meta}</td>"
            f'<td><div class="img-strip">{img_tag(s["overlay_path"], "SDPose+ROI叠图", small=True)}{img_tag(s["target_full_preview"], "Target 原图", small=True)}</div></td>'
            f'<td>{img_tag(s["face_f1"]["path"], f1_cap, small=True)}</td>'
            f'<td>{img_tag(s["face_f2"]["path"], f2_cap, small=True)}</td>'
            f"<td>{h_cells[0]}</td><td>{h_cells[1]}</td><td>{h3_html}</td></tr>"
        )

    body = f"""
    <h1>01 · Stage 0 局部裁剪质量审阅（val_16，共 16 对）</h1>
    <div class="kpi-row">
      <div class="kpi"><div class="k">面部 F1 / F2 通过率</div><div class="v">16 / 16 (100%)</div><div class="s">原图分辨率、保真旋转角、零五点对齐</div></div>
      <div class="kpi"><div class="k">手部质量分级 (32 框)</div><div class="v">{high_cnt} 高 / {med_cnt} 遮挡 / {low_cnt} 伪框</div><div class="s">自动拦截 845 H2、1290 H1 伪框；保留 518 H1 遮挡手</div></div>
      <div class="kpi"><div class="k">H3 交互裁剪</div><div class="v">{h3_cnt} / 16 触发</div><div class="s">全部 8 组手手/手脸交互裁剪 100% 完整</div></div>
      <div class="kpi"><div class="k">Q4 按需平均调用</div><div class="v">{sum(s['routing_plan_q4']['total_calls'] for s in samples)/len(samples):.2f} 次/对</div><div class="s">范围 2–3 次，共用单一 Q4_K_M 实例</div></div>
    </div>
    <table>
      <thead><tr><th style="width:230px">样本与 SDPose 几何 / QA</th><th>Target 原图 &amp; 叠图</th><th>F1 面部紧裁 (1.3×)</th><th>F2 完整头部 (1.8×)</th><th>手 1（偏左）H1/H2</th><th>手 2（偏右）H1/H2</th><th>H3 交互区域</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>"""
    (REPORT / "01_局部裁剪质量审阅.html").write_text(page_shell("01_局部裁剪质量审阅.html", "01 局部裁剪质量审阅", body), encoding="utf-8")


# =============================================================================
# PAGE 02: 面部动作识别对照 (F0-F5)
# =============================================================================
def build_page_02(samples: list[dict], gt: dict, face: dict, summary: dict, zh: dict) -> None:
    fe = summary["face_eval"]
    desc_map = {
        "F0": "Target 整图 → 原结构化 JSON (pe.jsonl 复用)",
        "F1": "1.3× 精细面部 ROI → 短自然语言",
        "F2": "1.8× 完整头部 ROI → 短自然语言",
        "F3": "1.3× 精细面部 ROI → 11 字段结构化 JSON",
        "F4": "1.8× 完整头部 ROI → 11 字段结构化 JSON (最优)",
        "F5": "Target 整图 + 1.8× 头部 ROI → 11 字段结构化 JSON",
        "G0_face": "Glimmer 30B 整图对照 (glimmer.jsonl)",
        "G1_face": "Glimmer 30B 1.8× 头部 ROI 11 字段 JSON",
    }
    sum_rows = []
    for g in ("F0", "F1", "F2", "F3", "F4", "F5", "G0_face", "G1_face"):
        v = fe[g]
        c = v["correct"]
        hl = ' style="background:#f0fdf4;font-weight:600"' if g == "F4" else ""
        sum_rows.append(
            f"<tr{hl}><td><b>{g}</b></td><td>{desc_map[g]}</td>"
            f"<td>{c['teeth']}/16</td><td>{c['lips']}/16</td><td>{c['eyes']}/16</td><td>{c['wink_ok']}/16</td>"
            f"<td>{c['expression']}/16</td><td>{c['head_turn']}/16</td><td>{c['head_pitch']}/16</td><td>{c['gaze']}/16</td>"
            f"<td>{100*v['unknown_rate']:.1f}%</td><td>{v['mean_sec']:.2f}s</td><td>{v['mean_prompt_tokens'] or '-'}</td></tr>"
        )

    sample_rows = []
    for s in samples:
        pid, sid = s["pair_id"], s["short_id"]
        fg = gt[pid]["face"]
        gt_html = (
            f"<b>{sid}</b><br>"
            + img_tag(s["target_full_preview"], "Target 原图", small=True)
            + '<div class="img-strip" style="margin-top:4px">'
            + img_tag(s["face_f1"]["path"], "F1 1.3×", small=True)
            + img_tag(s["face_f2"]["path"], "F2 1.8×", small=True)
            + "</div>"
            + f'<div class="zh"><b>视觉真值：</b>露齿={ZH_VAL.get(fg["teeth"],fg["teeth"])}；嘴唇={"/".join(ZH_VAL.get(x,x) for x in fg["lips"])}；'
            + f'眼态={"/".join(ZH_VAL.get(x,x) for x in fg["eyes"])}；朝向={"/".join(ZH_VAL.get(x,x) for x in fg["head_turn"])}；'
            + f'俯仰={"/".join(ZH_VAL.get(x,x) for x in fg["head_pitch"])}；视线={"/".join(ZH_VAL.get(x,x) for x in fg["gaze"])}</div>'
        )
        cells = []
        for g in ("F0", "F1", "F2", "F3", "F4", "F5"):
            r = face[g][pid]
            ck = fe[g]["per_pair"][pid]["checks"]
            if g in ("F1", "F2"):
                zht = zh.get(f"{g}::{pid}", "")
                badges = (
                    f'<span class="tag {"ok" if ck["teeth"] else "bad"}">露齿</span>'
                    f'<span class="tag {"ok" if ck["lips"] else "bad"}">嘴唇</span>'
                    f'<span class="tag {"ok" if ck["eyes"] else "bad"}">眼态</span>'
                    f'<span class="tag {"ok" if ck["head_pitch"] else "bad"}">俯仰</span>'
                )
                cell = (
                    f"{badges}<div class=\"zh\">{html.escape(zht)}</div>"
                    f'<div class="en">{html.escape(r["cleaned"])}</div>'
                    f'<details><summary>原始回复 ({r["seconds_total"]:.2f}s / {r.get("prompt_tokens")}pt)</summary><pre class="raw">{html.escape(r["raw"])}</pre></details>'
                )
            else:
                cell = (
                    struct_to_zh_html(r["parsed"], ck)
                    + f'<details><summary>原始 JSON ({r["seconds_total"]:.2f}s / {r.get("prompt_tokens")}pt)</summary><pre class="raw">{html.escape(r["raw"])}</pre></details>'
                )
            cells.append(f"<td>{cell}</td>")
        sample_rows.append(f"<tr><td>{gt_html}</td>{''.join(cells)}</tr>")

    body = f"""
    <h1>02 · 面部动作识别对照（F0–F5，val_16）</h1>
    <div class="card">
      <b>核心发现：</b><code>F4</code>（1.8× 完整头部 ROI + 结构化 JSON）在 6 项核心指标（露齿、嘴唇、眼态、表情、头朝向、俯仰）全部拿到 <b>16/16 (100%)</b> 且 <code>unknown=0.0%</code>，全面超越整图 <code>F0</code>（露齿 13/16、嘴唇 13/16）、自然语言 <code>F1/F2</code>（1122 仍出现露齿幻觉）以及多图 <code>F5</code>（整图+头部双图导致 Q4_K_M 在 11/16 闭唇样本上退化为 <code>teeth=unknown</code>）。唯一短板为 <code>gaze</code> 枚举偏离 <code>camera</code>（可在下轮提示词中显式补齐 <code>camera</code> 规则解决），侧倾则由 SDPose 双眼连线角度确定性校准。
    </div>
    <table>
      <thead><tr><th>组别</th><th>方案说明</th><th>露齿</th><th>嘴唇</th><th>眼态</th><th>无误眨眼</th><th>表情</th><th>头朝向</th><th>俯仰</th><th>视线</th><th>Unknown 率</th><th>均耗时</th><th>Prompt Tokens</th></tr></thead>
      <tbody>{"".join(sum_rows)}</tbody>
    </table>
    <h2>逐样本实际输出与中文翻译（红底=与真值不符，黄底=unknown）</h2>
    <table>
      <thead><tr><th style="width:255px">Target / F1 / F2 与视觉真值</th><th>F0 整图 JSON</th><th>F1 1.3× 自然语言</th><th>F2 1.8× 自然语言</th><th>F3 1.3× 结构化</th><th>F4 1.8× 结构化 (最优)</th><th>F5 整图+1.8× 结构化</th></tr></thead>
      <tbody>{"".join(sample_rows)}</tbody>
    </table>"""
    (REPORT / "02_面部动作识别对照.html").write_text(page_shell("02_面部动作识别对照.html", "02 面部动作识别对照", body), encoding="utf-8")


# =============================================================================
# PAGE 03: 手部动作识别对照 (H0-H5)
# =============================================================================
def build_page_03(samples: list[dict], gt: dict, hand: dict, summary: dict, zh: dict) -> None:
    he = summary["hand_eval"]
    desc_map = {
        "H0": "Target 整图 → 原结构化 hands 文本 (pe.jsonl)",
        "H1": "单手紧裁 1.5× → 短自然语言",
        "H2": "单手上下文 2.2× → 短自然语言",
        "H3": "单手上下文 2.2× → 9 字段结构化 JSON (枚举塌缩!)",
        "H4": "H3 交互区域裁剪 → 短自然语言 (仅 8 组交互样本)",
        "H5_json": "单手 2.2× + SDPose 几何 → 9 字段结构化 JSON",
        "H5_nl": "单手 2.2× + SDPose 几何 → 短自然语言 (最优)",
    }
    sum_rows = []
    for g in ("H0", "H1", "H2", "H3", "H4", "H5_json", "H5_nl"):
        v = he[g]
        hl = ' style="background:#f0fdf4;font-weight:600"' if g in ("H5_nl", "H4") else (' style="background:#fef2f2"' if g in ("H3", "H5_json") else "")
        c_str = f"{v['contact_ok']}/{v['visible_hands_evaluated']}" if v["contact_ok"] is not None else "-"
        p_str = f"{v['palm_ok']}/{v['visible_hands_evaluated']}" if v["palm_ok"] is not None else "-"
        o_str = f"{v['occluded_no_halluc_ok']}/{v['occluded_hands_evaluated']}" if v["occluded_hands_evaluated"] else "-"
        sum_rows.append(
            f"<tr{hl}><td><b>{g}</b></td><td>{desc_map[g]}</td><td>{v['total_calls']}</td>"
            f"<td>{v['gesture_ok']}/{v['visible_hands_evaluated']} ({100*v['gesture_acc']:.1f}%)</td>"
            f"<td>{c_str}</td><td>{p_str}</td><td>{o_str}</td>"
            f"<td>{v['impossible_contact_count']}</td><td>{v['anat_lr_leak_count']}</td>"
            f"<td>{v['mean_pair_sec']:.2f}s</td></tr>"
        )

    sample_rows = []
    for s in samples:
        pid, sid = s["pair_id"], s["short_id"]
        hgt = gt[pid]["hands"]
        imgs = img_tag(s["target_full_preview"], "Target 原图", small=True)
        for h in s["hands"]:
            imgs += img_tag(h["h2"]["path"], f"H{h['hand_id']} 2.2× ({h['quality']['tier'][:3]})", small=True)
        if s["h3_interaction"]:
            imgs += img_tag(s["h3_interaction"]["path"], f"H3 {s['h3_interaction']['kind']}", small=True)
        geom_lines = "<br>".join(
            f"H{h['hand_id']}: {h['geom']['screen_position']}, 过头={h['geom']['above_head']}, 距脸={h['geom']['d_face_over_T']}T, {h['quality']['tier']}"
            for h in s["hands"]
        )
        left_col = (
            f'<b>{sid}</b><div class="img-strip">{imgs}</div>'
            f'<div class="kv" style="margin-top:4px">{geom_lines}</div>'
            f'<div class="zh"><b>手部真值：</b>{html.escape(hgt["summary_zh"])}</div>'
        )

        # H0
        h0 = hand["H0"][pid]
        c_h0 = f'<div class="zh">{html.escape(zh.get(f"H0::{pid}", ""))}</div><div class="en">{html.escape(h0["cleaned"])}</div>'

        def render_hand_nl(g: str) -> str:
            parts = []
            for hr in hand[g][pid]["hands"]:
                k = f"{g}::{pid}::H{hr['hand_id']}"
                parts.append(
                    f'<div><span class="tag info">手 {hr["hand_id"]}</span> <small>{hr["seconds_total"]:.2f}s</small>'
                    f'<div class="zh">{html.escape(zh.get(k, ""))}</div>'
                    f'<div class="en">{html.escape(hr["cleaned"])}</div></div>'
                )
            return "".join(parts)

        def render_hand_json(g: str) -> str:
            parts = []
            for hr in hand[g][pid]["hands"]:
                parts.append(
                    f'<div><span class="tag muted">手 {hr["hand_id"]}</span> <small>{hr["seconds_total"]:.2f}s</small>'
                    + struct_to_zh_html(hr["parsed"])
                    + f'<details><summary>原始 JSON</summary><pre class="raw">{html.escape(hr["raw"])}</pre></details></div>'
                )
            return "".join(parts)

        h4 = hand["H4"][pid]
        if h4 is not None:
            c_h4 = (
                f'<span class="tag ok">{h4["kind"]}</span> <small>{h4["seconds_total"]:.2f}s</small>'
                f'<div class="zh">{html.escape(zh.get(f"H4::{pid}", ""))}</div>'
                f'<div class="en">{html.escape(h4["cleaned"])}</div>'
            )
        else:
            c_h4 = '<span class="tag muted">非交互样本（未调用）</span>'

        sample_rows.append(
            f"<tr><td>{left_col}</td><td>{c_h0}</td><td>{render_hand_nl('H1')}</td><td>{render_hand_nl('H2')}</td>"
            f"<td>{render_hand_json('H3')}</td><td>{c_h4}</td><td>{render_hand_nl('H5_nl')}</td></tr>"
        )

    body = f"""
    <h1>03 · 手部动作识别对照（H0–H5，val_16）</h1>
    <div class="card">
      <b>核心发现（与面部完全相反的格式规律！）：</b>手部任务中，<b>短自然语言（<code>H2</code> / <code>H4</code> / <code>H5_nl</code>）以压倒性优势击败 9 字段结构化 JSON（<code>H3</code> / <code>H5_json</code>）</b>！Q4_K_M 在严格手部 JSON 语法约束下出现严重枚举塌缩（将 12 只远离面部的手错填为 <code>contact="forehead"</code>，手势准确率跌至 65.4%–73.1%）；而 <code>H5_nl</code>（2.2× 上下文裁剪 + SDPose 几何辅助 + 短自然语言）取得 <b>手势 26/26 (100%)、掌向 26/26 (100%)、遮挡手零幻觉 6/6 (100%)、不可行接触 0 次</b>，<code>H4</code> 交互裁剪在全部 8 组手手/手脸交互上达 <b>8/8 (100%)</b>。
    </div>
    <table>
      <thead><tr><th>组别</th><th>方案说明</th><th>总调用</th><th>可见手势准确</th><th>接触准确</th><th>掌向准确</th><th>遮挡/伪框不编造</th><th>SDPose不可能接触</th><th>解剖左右词</th><th>均耗时/对</th></tr></thead>
      <tbody>{"".join(sum_rows)}</tbody>
    </table>
    <h2>逐样本手部识别结果与中文翻译（注：H5 选用实测胜出的 H5_nl；H5_json 保留于原始 JSON 中）</h2>
    <table>
      <thead><tr><th style="width:265px">Target / Hand ROIs / 几何与真值</th><th>H0 整图</th><th>H1 紧裁 1.5× NL</th><th>H2 上下文 2.2× NL</th><th>H3 2.2× JSON (对比)</th><th>H4 交互 ROI NL</th><th>H5_nl 2.2×+几何 (最优)</th></tr></thead>
      <tbody>{"".join(sample_rows)}</tbody>
    </table>"""
    (REPORT / "03_手部动作识别对照.html").write_text(page_shell("03_手部动作识别对照.html", "03 手部动作识别对照", body), encoding="utf-8")


# =============================================================================
# PAGE 04: 完整提示词重写对照 (Q0-Q4, G0, G1)
# =============================================================================
def build_page_04(samples: list[dict], gt: dict, pipe: dict, summary: dict, zh: dict) -> None:
    pe = summary["pipeline_eval"]
    desc_map = {
        "Q0": "历史 Q4_K_M 整图重写 (R1)",
        "Q1": "历史 Q4_K_M 整图+多ROI 重写 (R2)",
        "Q2": "分任务独立重写 (F4 + 全部 H2 NL，无几何)",
        "Q3": "分任务 + SDPose 几何辅助 (F4 + 全部 H5_nl)",
        "Q4": "分任务 + SDPose 几何 + 按需路由 + 缓存 (推荐)",
        "G0": "Glimmer 30B 整图对照",
        "G1": "Glimmer 30B 同款局部裁剪对照 (公平对比)",
    }
    sum_rows = []
    for g in ("Q0", "Q1", "Q2", "Q3", "Q4", "G0", "G1"):
        v = pe[g]
        hl = ' style="background:#f0fdf4;font-weight:600"' if g == "Q4" else ""
        sum_rows.append(
            f"<tr{hl}><td><b>{g}</b></td><td>{desc_map[g]}</td><td>{v['mean_calls']:.2f}</td>"
            f"<td>{v['mean_sec']:.2f}s (P95 {v['p95_sec']:.2f}s)</td><td>{v['gpu_hours_per_10k_pairs']:.1f} h</td>"
            f"<td>{v['mean_words']:.1f}</td><td>{v['face_teeth_ok']}/16</td><td>{v['face_lips_ok']}/16</td>"
            f"<td>{v['clothing_bg_leak_pairs']}/16</td><td>{v['appearance_id_leak_pairs']}/16</td>"
            f"<td>{v['prop_obj_leak_pairs']}/16</td><td>{v['anat_lr_conflict_pairs']}/16</td>"
            f"<td>{v['contradiction_pairs']}/16</td><td>{v['escalation_count']}/16</td></tr>"
        )

    sample_rows = []
    for s in samples:
        pid, sid = s["pair_id"], s["short_id"]
        imgs = img_tag(s["target_full_preview"], "Target 原图", small=True) + img_tag(s["face_f2"]["path"], "F2 头部", small=True)
        if s["h3_interaction"]:
            imgs += img_tag(s["h3_interaction"]["path"], f"H3 {s['h3_interaction']['kind']}", small=True)
        else:
            for h in s["hands"]:
                if not h["quality"]["suspected_false_crop"]:
                    imgs += img_tag(h["h2"]["path"], f"H{h['hand_id']} 2.2×", small=True)
        left = f'<b>{sid}</b><div class="img-strip">{imgs}</div><div class="zh"><b>手部真值：</b>{html.escape(gt[pid]["hands"]["summary_zh"])}</div>'

        cells = []
        for g in ("Q0", "Q1", "Q2", "Q3", "Q4", "G0", "G1"):
            r = pipe[g][pid]
            au = pe[g]["per_pair"][pid]
            badges = [
                f'<span class="tag info">{r["calls"]}次 / {r["seconds_total"]:.1f}s</span>',
                f'<span class="tag {"ok" if au["teeth_ok"] else "bad"}">露齿</span>',
                f'<span class="tag {"ok" if au["lips_ok"] else "bad"}">嘴唇</span>',
            ]
            if au["anat_lr_hits"]:
                badges.append(f'<span class="tag bad">解剖左右:{len(au["anat_lr_hits"])}</span>')
            if au["clothing_bg_hits"]:
                badges.append(f'<span class="tag warn">衣景:{len(au["clothing_bg_hits"])}</span>')
            if au["appearance_id_hits"]:
                badges.append(f'<span class="tag bad">外貌/性别:{len(au["appearance_id_hits"])}</span>')
            if au["needs_glimmer_review"]:
                badges.append('<span class="tag warn">标疑难复核</span>')
            zht = zh.get(f"{g}::{pid}", "")
            cells.append(
                f'<td>{"".join(badges)}<div class="zh">{html.escape(zht)}</div>'
                f'<div class="en">{html.escape(r["final_prompt"])}</div></td>'
            )
        sample_rows.append(f"<tr><td>{left}</td>{''.join(cells)}</tr>")

    body = f"""
    <h1>04 · 完整提示词重写对照（Q0–Q4 / G0 / G1，val_16）</h1>
    <div class="card">
      <b>核心对比：</b><code>Q4</code> 采用「<code>F4</code> 头部结构化 + <code>H5_nl/H4</code> 手部短自然语言 + SDPose 几何校验与按需路由」混合架构：露齿与嘴唇双双 <b>16/16 (100%)</b>，解剖左右词、外貌/性别泄露、内部逻辑矛盾、伪框幻觉全部降至 <b>0/16</b>；相比 <code>Q3</code> 平均调用从 3.00 次降至 <b>2.56 次</b>（耗时 15.82s → <b>13.42s</b>）；在同等局部输入下，<code>Q4</code> 速度为 <code>G1</code> Glimmer 30B（48.95s）的 <b>3.65×</b>、显存仅 <b>1/3.9</b>（8.15 GB vs 31.58 GB），同时自动将 <b>4/16</b> 含旁人/伪框风险的样本（342/845/469/1290）标记为疑难待离线复核。
    </div>
    <table>
      <thead><tr><th>组别</th><th>方案</th><th>均调用</th><th>端到端耗时</th><th>每万对 GPU-h</th><th>均词数</th><th>露齿</th><th>嘴唇</th><th>衣景泄露</th><th>外貌/性别</th><th>道具词</th><th>解剖左右</th><th>内部矛盾</th><th>标复核</th></tr></thead>
      <tbody>{"".join(sum_rows)}</tbody>
    </table>
    <h2>逐样本最终英文提示词与中文翻译</h2>
    <table>
      <thead><tr><th style="width:230px">Target 与局部 ROI</th><th>Q0 历史整图</th><th>Q1 历史多ROI</th><th>Q2 分任务无几何</th><th>Q3 分任务+几何</th><th>Q4 按需路由 (推荐)</th><th>G0 Glimmer整图</th><th>G1 Glimmer局部</th></tr></thead>
      <tbody>{"".join(sample_rows)}</tbody>
    </table>"""
    (REPORT / "04_完整提示词重写对照.html").write_text(page_shell("04_完整提示词重写对照.html", "04 完整提示词重写对照", body), encoding="utf-8")


# =============================================================================
# PAGE 05: 错误案例分析
# =============================================================================
def build_page_05(samples: list[dict], gt: dict, face: dict, hand: dict, pipe: dict, zh: dict) -> None:
    s_by_short = {s["short_id"]: s for s in samples}
    cases = [
        (
            "类别一 · 手部 9 字段 JSON 枚举塌缩（任务格式错配）",
            ["079", "349", "845"],
            "Q4_K_M 在 llama.cpp 严格 JSON Schema 约束下，对 9 字段手部枚举（13 种手势 × 10 种接触）发生严重模式塌缩：在 12 只明显远离面部的手上强行输出 <code>contact=\"forehead\"</code>（如 079 胸前握杯被写成 <code>cupping_face + forehead</code>，845 腿上搭花茎被写成 <code>forehead</code>），手势准确率仅 65.4%–73.1%。切换为短自然语言（H2 / H5_nl）后，手势与掌向立即回升至 <b>26/26 (100%)</b>，不可行接触归零。<b>结论：面部用结构化 JSON，手部必须用短自然语言！</b>",
        ),
        (
            "类别二 · 低置信伪框与重度遮挡手部幻觉（裁剪质量与遮挡边界）",
            ["845", "1290", "1122", "518", "1238"],
            "① <b>SDPose 伪框</b>：845 H2（k=11, 跨度 28px 落肩发）与 1290 H1（k=6, 跨度 17px, 腕隙 2.06T 塌缩重复框）在历史 Q1/R2 中诱发“双手捧花”灾难幻觉；Stage 0 七项手部质量门禁 100% 精准拦截两处伪框，Q4 直接跳过调用实现零幻觉。② <b>真实重度遮挡手</b>：518 H1（毛衣袖口包手，k=14, 跨度 123px）经校准保留为 <code>medium_occluded</code> 并并入 H3 联合观察；1122 H2（藏衣后）、1238 H1（藏书后）中，H5_nl 结合 SDPose 几何提示实现 <b>6/6 (100%)</b> 诚实报告遮挡而不脑补隐形手指（对比 H2 在 1122 H2 曾脑补握拳）。",
        ),
        (
            "类别三 · 方向、左右手混淆与头部侧倾/视线偏差",
            ["293", "349", "897"],
            "① <b>解剖左右混淆</b>：历史 Q0/Q1 分别有 12/16 与 9/16 样本出现 <code>left/right hand/arm</code> 且多次写反（293、1290、349）；Q4 经提示词禁用 + 确定性编译器清洗后降至 <b>0/16</b>。② <b>头部侧倾</b>：纯视觉 F4 漏检 349 的 -24.8° 大幅左倾（错判为 <code>image_right</code>），SDPose 双眼连线滚转角 <code>head_roll_deg</code> 在 Q3/Q4 中确定性纠偏。③ <b>待修短板（Gaze 偏置）</b>：F3/F4 JSON 在 8 个直视镜头样本上偏置输出 <code>image_left/image_right</code> 而未选 <code>camera</code>（因 JSON 指令漏写 <code>camera</code> 定义，而 F0/G0 均达 16/16），Stage 2 锁定前只需在 Face JSON 提示词中补全 <code>camera</code> 明确定义即可修复。",
        ),
        (
            "类别四 · 闭唇微笑露齿幻觉、小脸俯仰与 Glimmer 过度保守 unknown",
            ["1122", "847", "1247", "897"],
            "① <b>露齿与嘴唇</b>：F0 整图错 3 例（847/1122/349 闭唇判露齿），F1/F2 自然语言仍在 1122 误判露齿；而 <b>F3/F4 局部结构化 JSON 在全部 16 对上取得露齿 16/16、嘴唇 16/16</b>（精准识别 1122 眯眼闭唇、847 闭唇微笑、897 上排牙齿清晰、1247 微张轻露齿）。② <b>多图退化（F5）与大模型保守（G1）</b>：双图输入 F5 导致 Q4_K_M 在 11/16 闭唇样本上退化为 <code>teeth=unknown</code>；Glimmer 30B（G1）在 11 字段 JSON 宽松 <code>unknown</code> 规则下出现 <b>41.5% unknown</b>（全部 16 例 <code>expression=unknown</code>、8 例 <code>teeth=unknown</code>），印证了单图局部 F4 + 紧约束枚举的重要性。",
        ),
        (
            "类别五 · 穿搭/背景/道具泄露与前缀旁人风险",
            ["847", "228", "518", "1247"],
            "历史 Q0 整图重写在 518/1247/1290 末尾大段泄露 6–10 项服装与背景元素；分任务 Q4 彻底清除了整图场景复读和外貌/性别泄露（0/16），但在单手/交互自然语言描述中仍有 7/16 样本夹带手边交互物（如花茎、木栏、书本、叶片、袖口）。对比 G1 Glimmer 局部自然语言在穿搭/背景泄露上做到 <b>0/16</b>，说明 9B 小模型在“不提手中物体/袖口”指令遵循上弱于 30B，后续可在 Prompt Compiler 层加轻量规则脱敏，或在疑难样本上由 Glimmer 复核。",
        ),
    ]

    blocks = []
    for title, sids, analysis in cases:
        mini_rows = []
        for sid in sids:
            s = s_by_short[sid]
            pid = s["pair_id"]
            imgs = img_tag(s["target_full_preview"], f"{sid} 原图", small=True) + img_tag(s["face_f2"]["path"], "F2 头部", small=True)
            if s["h3_interaction"]:
                imgs += img_tag(s["h3_interaction"]["path"], f"H3 {s['h3_interaction']['kind']}", small=True)
            else:
                for h in s["hands"]:
                    imgs += img_tag(h["h2"]["path"], f"H{h['hand_id']} ({h['quality']['tier'][:3]})", small=True)
            f4_p = face["F4"][pid]["parsed"]
            h3_g = [x["parsed"]["gesture"] + "/" + x["parsed"]["contact"] for x in hand["H3"][pid]["hands"]]
            q1_zh = zh.get(f"Q1::{pid}", "")
            q4_zh = zh.get(f"Q4::{pid}", "")
            g1_zh = zh.get(f"G1::{pid}", "")
            mini_rows.append(
                f'<tr><td><div class="img-strip">{imgs}</div></td>'
                f'<td><b>F4 局部 JSON:</b> 露齿={ZH_VAL.get(f4_p["teeth"],f4_p["teeth"])}, 嘴唇={ZH_VAL.get(f4_p["lips"],f4_p["lips"])}, 视线={ZH_VAL.get(f4_p["gaze"],f4_p["gaze"])}<br>'
                f'<b>H3 手部 JSON:</b> {html.escape(", ".join(h3_g))}<br>'
                f'<b>Q1 历史多ROI:</b><div class="zh">{html.escape(q1_zh[:180])}...</div></td>'
                f'<td><b>Q4 按需局部重写 (推荐):</b><div class="zh">{html.escape(q4_zh)}</div>'
                f'<b>G1 Glimmer 同款局部:</b><div class="zh">{html.escape(g1_zh)}</div></td></tr>'
            )
        blocks.append(
            f'<div class="card"><h2>{title}</h2><p>{analysis}</p>'
            f'<table><thead><tr><th style="width:290px">样本与 ROI</th><th style="width:34%">问题暴露（F4/H3/Q1）</th><th>改进后效果（Q4 vs G1）</th></tr></thead>'
            f'<tbody>{"".join(mini_rows)}</tbody></table></div>'
        )

    body = f"""
    <h1>05 · 错误案例分析（幻觉、遮挡、方向、表情与泄露）</h1>
    <p>系统归类 10 个核心审计样本（1122 / 293 / 845 / 847 / 1238 / 349 / 228 / 518 / 897 / 1247）及典型失败案例的根因与修复验证。</p>
    {"".join(blocks)}"""
    (REPORT / "05_错误案例分析.html").write_text(page_shell("05_错误案例分析.html", "05 错误案例分析", body), encoding="utf-8")


# =============================================================================
# PAGE 06: 推理成本对照 (含内联 SVG 图表与 token budget 扫频)
# =============================================================================
def svg_bar_chart(title: str, items: list[tuple[str, float, str]], unit: str, width: int = 560) -> str:
    max_v = max((v for _, v, _ in items), default=1.0) or 1.0
    bar_h = 24
    gap = 10
    top = 30
    left = 115
    right = 85
    H = top + len(items) * (bar_h + gap) + 12
    plot_w = width - left - right
    bars = [f'<text x="10" y="20" font-size="13" font-weight="700" fill="#0f172a">{html.escape(title)}</text>']
    for i, (lbl, val, col) in enumerate(items):
        y = top + i * (bar_h + gap)
        bw = max(2, plot_w * (val / max_v))
        bars.append(f'<text x="{left - 8}" y="{y + 16}" font-size="12" text-anchor="end" fill="#334155">{html.escape(lbl)}</text>')
        bars.append(f'<rect x="{left}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{col}"/>')
        bars.append(f'<text x="{left + bw + 6:.1f}" y="{y + 16}" font-size="12" font-weight="600" fill="#0f172a">{val:.2f}{html.escape(unit)}</text>')
    return f'<svg viewBox="0 0 {width} {H}" width="100%" style="max-width:{width}px;background:#fff;border:1px solid #d9e2ec;border-radius:8px;">{"".join(bars)}</svg>'


def build_page_06(summary: dict) -> None:
    pe = summary["pipeline_eval"]
    sw = summary["token_sweep_eval"]
    rt = summary["runtime_cost"]

    p_rows = []
    vram_map = {
        "Q0": "8.15 / 9.85 GB", "Q1": "8.15 / 9.85 GB", "Q2": "8.15 / 9.85 GB",
        "Q3": "8.15 / 9.85 GB", "Q4": "8.15 / 9.85 GB (512tok: 8.27 GB)",
        "G0": "31.58 / 33.2 GB", "G1": f"{rt['vram_glimmer_resident_delta_gb']:.2f} / {rt['vram_glimmer_peak_delta_gb']:.2f} GB",
    }
    for g in ("Q0", "Q1", "Q2", "Q3", "Q4", "G0", "G1"):
        v = pe[g]
        hl = ' style="background:#f0fdf4;font-weight:600"' if g == "Q4" else ""
        p_rows.append(
            f"<tr{hl}><td><b>{g}</b></td><td>{v['mean_calls']:.2f}</td>"
            f"<td>{v['mean_sec']:.2f}s</td><td>{v['p50_sec']:.2f}s</td><td>{v['p95_sec']:.2f}s</td>"
            f"<td>{vram_map[g]}</td><td>{v['mean_prompt_tokens'] or '-'}</td><td>{v['mean_completion_tokens'] or '-'}</td>"
            f"<td>{100*v['retry_rate']:.1f}%</td><td><b>{v['gpu_hours_per_10k_pairs']:.1f} h</b></td>"
            f"<td>{v['gpu_hours_per_10k_with_3x_sha_cache']:.1f} h</td></tr>"
        )

    sw_rows = []
    for k in ("1024", "512", "256"):
        v = sw[k]
        hl = ' style="background:#f0fdf4;font-weight:600"' if k == "512" else ""
        sw_rows.append(
            f"<tr{hl}><td><b>--image-min-tokens {k}</b></td><td>{v['load_s']:.2f}s</td>"
            f"<td>{v['vram_delta_resident_gb']:.2f} / {v['vram_delta_peak_gb']:.2f} GB</td>"
            f"<td>{v['face_prompt_tokens']:.0f}</td><td>{v['face_prompt_ms']:.0f} ms</td><td>{v['face_predicted_ms']:.0f} ms</td>"
            f"<td>{v['face_mean_sec']:.2f}s</td><td>{v['face_teeth_ok']}/16 · {v['face_lips_ok']}/16 · {v['face_eyes_ok']}/16</td>"
            f"<td>{v['hand_prompt_tokens']:.0f}</td><td>{v['hand_mean_sec']:.2f}s</td><td><b>{v['est_q4_gpu_hours_10k']:.1f} h</b></td></tr>"
        )

    chart_lat = svg_bar_chart(
        "端到端单样本平均耗时对比 (秒 / 对，越低越快)",
        [
            ("Q0 整图", pe["Q0"]["mean_sec"], "#94a3b8"),
            ("Q1 多ROI", pe["Q1"]["mean_sec"], "#64748b"),
            ("Q4 按需局部", pe["Q4"]["mean_sec"], "#16a34a"),
            ("Q2 分任务", pe["Q2"]["mean_sec"], "#3b82f6"),
            ("Q3 全手+几何", pe["Q3"]["mean_sec"], "#2563eb"),
            ("G0 Glimmer整图", pe["G0"]["mean_sec"], "#f59e0b"),
            ("G1 Glimmer局部", pe["G1"]["mean_sec"], "#dc2626"),
        ],
        "s",
    )
    chart_vram = svg_bar_chart(
        "同卡实测峰值显存增量 (RTX 6000D GPU 0，GB)",
        [
            ("Q4_K_M (512tok)", sw["512"]["vram_delta_peak_gb"], "#16a34a"),
            ("Q4_K_M (256tok)", sw["256"]["vram_delta_peak_gb"], "#22c55e"),
            ("Q4_K_M (1024tok)", sw["1024"]["vram_delta_peak_gb"], "#3b82f6"),
            ("Glimmer 30B Q8_0", rt["vram_glimmer_peak_delta_gb"], "#dc2626"),
        ],
        " GB",
    )
    chart_enc = svg_bar_chart(
        "视觉 Token 预算扫频：面部视觉编码耗时 prompt_ms (ms)",
        [
            ("min_tok=1024 (1281pt)", sw["1024"]["face_prompt_ms"], "#3b82f6"),
            ("min_tok=512  (764pt)", sw["512"]["face_prompt_ms"], "#16a34a"),
            ("min_tok=256  (504pt)", sw["256"]["face_prompt_ms"], "#10b981"),
        ],
        " ms",
    )

    body = f"""
    <h1>06 · 推理成本、显存与视觉 Token 预算扫频对照</h1>
    <div class="kpi-row">
      <div class="kpi"><div class="k">Q4_K_M 单实例显存 (常驻/峰值)</div><div class="v">8.15 / 9.85 GB</div><div class="s">512tok 下峰值仅 8.27 GB；仅为 Glimmer 30B 的 26%</div></div>
      <div class="kpi"><div class="k">Q4 单样本均耗时 / P95</div><div class="v">{pe['Q4']['mean_sec']:.2f}s / {pe['Q4']['p95_sec']:.2f}s</div><div class="s">比 Glimmer 局部 G1 (48.95s) 快 3.65×</div></div>
      <div class="kpi"><div class="k">Q4 每万对预计 GPU 小时</div><div class="v">{pe['Q4']['gpu_hours_per_10k_pairs']:.1f} GPU-h</div><div class="s">3× Source A 复用 Target SHA 缓存降至 {pe['Q4']['gpu_hours_per_10k_with_3x_sha_cache']:.1f} GPU-h</div></div>
      <div class="kpi"><div class="k">Token 预算 1024→256 收益</div><div class="v">-61% Token / 0 掉点</div><div class="s">面部 16/16 全保持，编码降 57%，瓶颈在文本解码 (~2.6s)</div></div>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:14px;margin-bottom:16px">{chart_lat}{chart_vram}{chart_enc}</div>

    <h2>一、完整重写流程成本对照（Q0–Q4 / G0 / G1）</h2>
    <table>
      <thead><tr><th>组别</th><th>均调用</th><th>均耗时</th><th>P50</th><th>P95</th><th>常驻/峰值显存</th><th>均 Prompt Tokens</th><th>均解码 Tokens</th><th>重试率</th><th>每万对 GPU-h</th><th>3× SHA缓存 GPU-h</th></tr></thead>
      <tbody>{"".join(p_rows)}</tbody>
    </table>

    <h2>二、局部 ROI 视觉 Token 预算扫频（--image-min-tokens: 1024 vs 512 vs 256）</h2>
    <div class="card">
      <b>核心诊断：</b>小尺寸局部 ROI（F2 仅 119–698 px，H2 仅 200–480 px）在默认 <code>--image-min-tokens 1024</code> 下被强制上采样到 ~1281 prompt tokens，造成 <b>+1.58 GB 额外峰值显存</b> 与 <b>+532 ms/次 无谓视觉编码开销</b>。降至 <code>512</code> 或 <code>256</code> 后，<b>面部 5 项核心指标依然全部 16/16 (0 掉点)</b>，视觉编码从 934 ms 降至 402 ms（-57%），峰值显存回落至 8.27 GB。同时耗时拆解表明：单次请求 <b>75%–84% 的时间耗在文本解码（~2.6s）</b> 而非视觉编码，因此后续将手部自然语言 <code>max_tokens</code> 从 220 收紧至 90–100 词，可再削减 ~40% 端到端耗时！
    </div>
    <table>
      <thead><tr><th>视觉 Token 预算</th><th>热启动耗时</th><th>常驻/峰值显存</th><th>面部 Prompt Tok</th><th>面部编码 (prompt_ms)</th><th>面部解码 (pred_ms)</th><th>面部总耗时</th><th>面部 露齿/嘴唇/眼态</th><th>手部 Prompt Tok</th><th>手部总耗时</th><th>预计 Q4 每万对</th></tr></thead>
      <tbody>{"".join(sw_rows)}</tbody>
    </table>"""
    (REPORT / "06_推理成本对照.html").write_text(page_shell("06_推理成本对照.html", "06 推理成本对照", body), encoding="utf-8")


# =============================================================================
# PAGE 07: 随机盲评 (隐藏方案名 + 交互评分 + JSON导出 + 揭晓)
# =============================================================================
def build_page_07(samples: list[dict], pipe: dict, zh: dict) -> None:
    rng = random.Random(20261222)
    groups = ["Q0", "Q1", "Q2", "Q3", "Q4", "G0", "G1"]
    letters = ["A", "B", "C", "D", "E", "F", "G"]
    blind_key: dict[str, dict[str, str]] = {}
    cards = []

    for idx, s in enumerate(samples, start=1):
        pid, sid = s["pair_id"], s["short_id"]
        order = list(groups)
        rng.shuffle(order)
        mapping = dict(zip(letters, order))
        blind_key[pid] = mapping

        imgs = img_tag(s["target_full_preview"], "Target 原图", small=True) + img_tag(s["face_f2"]["path"], "F2 头部", small=True)
        if s["h3_interaction"]:
            imgs += img_tag(s["h3_interaction"]["path"], f"H3 {s['h3_interaction']['kind']}", small=True)
        else:
            for h in s["hands"]:
                if not h["quality"]["suspected_false_crop"]:
                    imgs += img_tag(h["h2"]["path"], f"H{h['hand_id']} 2.2×", small=True)

        opt_rows = []
        for ltr, g in zip(letters, order):
            en_txt = pipe[g][pid]["final_prompt"]
            zh_txt = zh.get(f"{g}::{pid}", "")
            opt_rows.append(
                f'<tr><td style="width:95px"><b>方案 {ltr}</b>'
                f'<div class="reveal-badge" data-pid="{pid}" data-ltr="{ltr}" style="display:none;margin-top:4px"><span class="tag info">{g}</span></div>'
                f'<div style="margin-top:6px"><label><input type="radio" name="best_{pid}" value="{ltr}" onchange="saveState()"> 最佳</label></div>'
                f'<div style="margin-top:4px"><select data-score="{pid}:{ltr}" onchange="saveState()">'
                f'<option value="">打分</option><option value="5">5 极佳</option><option value="4">4 良好</option>'
                f'<option value="3">3 一般</option><option value="2">2 较差</option><option value="1">1 严重错误</option></select></div></td>'
                f'<td><div class="zh">{html.escape(zh_txt)}</div><div class="en">{html.escape(en_txt)}</div></td></tr>'
            )

        cards.append(
            f'<div class="card"><h3>#{idx:02d} · 样本 {sid} ({html.escape(pid)})</h3>'
            f'<div class="img-strip" style="margin-bottom:10px">{imgs}</div>'
            f'<table><thead><tr><th>盲评选项</th><th>动作描述（中文译文 + 最终英文提示词）</th></tr></thead>'
            f'<tbody>{"".join(opt_rows)}</tbody></table></div>'
        )

    # Save reproducible blind key JSON on disk too
    (EVAL / "blind_review_key.json").write_text(json.dumps(blind_key, indent=2) + "\n", encoding="utf-8")

    js = f"""<script>
const BLIND_KEY = {json.dumps(blind_key)};
const STORE_KEY = "q4km_local_blind_review_v1";
function collectState() {{
  const best = {{}}, scores = {{}};
  document.querySelectorAll('input[type=radio]:checked').forEach(el => {{ best[el.name.replace('best_','')] = el.value; }});
  document.querySelectorAll('select[data-score]').forEach(el => {{ if (el.value) scores[el.dataset.score] = Number(el.value); }});
  return {{ best, scores }};
}}
function saveState() {{ localStorage.setItem(STORE_KEY, JSON.stringify(collectState())); }}
function loadState() {{
  try {{
    const st = JSON.parse(localStorage.getItem(STORE_KEY) || '{{}}');
    if (st.best) Object.entries(st.best).forEach(([pid, ltr]) => {{
      const el = document.querySelector(`input[name="best_${{pid}}"][value="${{ltr}}"]`);
      if (el) el.checked = true;
    }});
    if (st.scores) Object.entries(st.scores).forEach(([k, v]) => {{
      const el = document.querySelector(`select[data-score="${{k}}"]`);
      if (el) el.value = String(v);
    }});
  }} catch (e) {{}}
}}
function toggleReveal() {{
  const badges = document.querySelectorAll('.reveal-badge');
  const show = badges.length && badges[0].style.display === 'none';
  badges.forEach(b => b.style.display = show ? 'block' : 'none');
  const box = document.getElementById('reveal-summary');
  if (!show) {{ box.style.display = 'none'; return; }}
  const st = collectState();
  const wins = {{}}, sum = {{}}, cnt = {{}};
  Object.entries(st.best).forEach(([pid, ltr]) => {{ const g = BLIND_KEY[pid][ltr]; wins[g] = (wins[g]||0)+1; }});
  Object.entries(st.scores).forEach(([k, v]) => {{ const [pid, ltr] = k.split(':'); const g = BLIND_KEY[pid][ltr]; sum[g]=(sum[g]||0)+v; cnt[g]=(cnt[g]||0)+1; }});
  const gs = ['Q0','Q1','Q2','Q3','Q4','G0','G1'];
  box.innerHTML = '<b>揭晓统计：</b> ' + gs.map(g => `${{g}}: 最佳 ${{wins[g]||0}} 次, 均分 ${{cnt[g]?(sum[g]/cnt[g]).toFixed(2):'-'}}`).join(' | ');
  box.style.display = 'block';
}}
function exportJson() {{
  const payload = {{ exported_at: new Date().toISOString(), responses: collectState(), blind_key: BLIND_KEY }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'blind_review_val16.json'; a.click();
}}
loadState();
</script>"""

    body = f"""
    <h1>07 · 随机盲评（隐藏模型与方案名，val_16 × 7 方案）</h1>
    <div class="card">
      <p style="margin:0 0 10px">每个样本的 7 组方案（Q0/Q1/Q2/Q3/Q4/G0/G1）均已用固定随机种子独立洗牌为「方案 A–G」，评分自动保存在浏览器本地。评审完成后可导出 JSON 或点击「揭晓对应关系」查看各方案得分。</p>
      <button class="btn" onclick="exportJson()">导出盲评结果 JSON</button>
      <button class="btn sec" onclick="toggleReveal()" style="margin-left:8px">揭晓 / 隐藏盲评对应关系</button>
      <div id="reveal-summary" style="display:none;margin-top:10px;padding:8px 10px;background:#eef6ff;border-radius:6px;font-size:13px"></div>
    </div>
    {"".join(cards)}"""
    (REPORT / "07_随机盲评.html").write_text(page_shell("07_随机盲评.html", "07 随机盲评", body, js), encoding="utf-8")


def verify_html_links() -> None:
    broken = []
    for hp in sorted(REPORT.glob("*.html")):
        txt = hp.read_text(encoding="utf-8")
        for m in re.finditer(r'(?:src|href)="(\.\./[^"]+)"', txt):
            target = (REPORT / m.group(1)).resolve()
            if not target.is_file():
                broken.append((hp.name, m.group(1)))
    if broken:
        raise RuntimeError(f"Broken image links found: {broken[:10]}")
    print(f"LINK_AUDIT_PASS: all {len(list(REPORT.glob('*.html')))} HTML pages verified with 0 broken links.")


def main() -> None:
    stage0 = json.loads((DATA / "stage0_rois_geom.json").read_text(encoding="utf-8"))
    samples = stage0["samples"]
    gt = json.loads((DATA / "gt_val16.json").read_text(encoding="utf-8"))["samples"]
    face = json.loads((RES / "face_F0_F5.json").read_text(encoding="utf-8"))
    hand = json.loads((RES / "hand_H0_H5.json").read_text(encoding="utf-8"))
    pipe = json.loads((RES / "pipeline_Q0_Q4_G0_G1.json").read_text(encoding="utf-8"))
    summary = json.loads((EVAL / "eval_summary.json").read_text(encoding="utf-8"))
    zh = load_all_zh()
    print(f"Loaded {len(zh)} Chinese translations.")

    build_page_01(samples)
    build_page_02(samples, gt, face, summary, zh)
    build_page_03(samples, gt, hand, summary, zh)
    build_page_04(samples, gt, pipe, summary, zh)
    build_page_05(samples, gt, face, hand, pipe, zh)
    build_page_06(summary)
    build_page_07(samples, pipe, zh)
    verify_html_links()


if __name__ == "__main__":
    main()
