#!/usr/bin/env python3
"""Print Stage 0 audit summary, build 2 contact sheets for visual QA, and generate 01_局部裁剪质量审阅.html."""
from __future__ import annotations

import html
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ROIS = ROOT / "output/rois"
DATA = ROOT / "data"
REPORT = ROOT / "report"


def rel_name(server_path: str | None) -> str | None:
    if not server_path:
        return None
    return Path(server_path).name


def thumb(path: Path, box_wh: tuple[int, int]) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail(box_wh, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", box_wh, (28, 32, 38))
    ox = (box_wh[0] - im.width) // 2
    oy = (box_wh[1] - im.height) // 2
    canvas.paste(im, (ox, oy))
    return canvas


def build_contact_sheets(samples: list[dict]) -> list[Path]:
    out_paths = []
    cell_w, cell_h = 220, 220
    cols = 7  # Overlay, F1, F2, H1_1.5, H1_2.2, H2_2.2, H3
    for page_idx, chunk in enumerate((samples[:8], samples[8:]), start=1):
        W = cols * cell_w + 16
        H = len(chunk) * (cell_h + 24) + 36
        sheet = Image.new("RGB", (W, H), (18, 20, 24))
        draw = ImageDraw.Draw(sheet)
        headers = ["Overlay", "F1 1.3x", "F2 1.8x", "H1 1.5x", "H1 2.2x", "H2 2.2x", "H3 Inter"]
        for c, htxt in enumerate(headers):
            draw.text((8 + c * cell_w + 6, 8), htxt, fill=(220, 235, 255))
        for r, s in enumerate(chunk):
            y0 = 32 + r * (cell_h + 24)
            sid = s["short_id"]
            h1 = s["hands"][0] if len(s["hands"]) >= 1 else None
            h2 = s["hands"][1] if len(s["hands"]) >= 2 else None
            h3 = s["h3_interaction"]
            lbl = f"{sid} | F1={s['face_f1']['wh']} F2={s['face_f2']['wh']} | H3={h3['kind'] if h3 else 'none'}"
            draw.text((10, y0), lbl, fill=(255, 225, 130))
            imgs = [
                ROIS / rel_name(s["overlay_path"]),
                ROIS / rel_name(s["face_f1"]["path"]),
                ROIS / rel_name(s["face_f2"]["path"]),
                ROIS / rel_name(h1["h1"]["path"]) if h1 else None,
                ROIS / rel_name(h1["h2"]["path"]) if h1 else None,
                ROIS / rel_name(h2["h2"]["path"]) if h2 else None,
                ROIS / rel_name(h3["path"]) if h3 else None,
            ]
            for c, p in enumerate(imgs):
                if p and p.is_file():
                    sheet.paste(thumb(p, (cell_w - 6, cell_h - 6)), (8 + c * cell_w + 3, y0 + 18))
        out_p = ROOT / "output" / f"stage0_audit_sheet_{page_idx}.jpg"
        sheet.save(out_p, quality=88)
        out_paths.append(out_p)
    return out_paths


def build_page01(samples: list[dict]) -> Path:
    rows_html = []
    for s in samples:
        sid = s["short_id"]
        gg = s["global_geom"]
        rp = s["routing_plan_q4"]
        ov = rel_name(s["overlay_path"])
        orig = rel_name(s["target_full_preview"])
        f1 = rel_name(s["face_f1"]["path"])
        f2 = rel_name(s["face_f2"]["path"])

        def img_card(fname: str | None, cap: str, badge: str = "") -> str:
            if not fname:
                return '<div class="empty">无</div>'
            return (
                f'<div class="cell-img"><a href="../output/rois/{html.escape(fname)}" target="_blank">'
                f'<img loading="lazy" src="../output/rois/{html.escape(fname)}"></a>'
                f'<div class="cap">{html.escape(cap)} {badge}</div></div>'
            )

        h_cells = []
        for idx in range(2):
            if idx < len(s["hands"]):
                h = s["hands"][idx]
                q, g = h["quality"], h["geom"]
                tier = q["tier"]
                cls = "ok" if tier == "high" else ("warn" if tier == "medium_occluded" else "bad")
                badge = f'<span class="tag {cls}">{tier}</span>'
                info = (
                    f"H{h['hand_id']} | k={q['valid_kpts_030']}/21 | span={q['raw_span_wh'][0]:.0f}x{q['raw_span_wh'][1]:.0f}px "
                    f"| conf={q['mean_conf']:.2f} | pos={g['screen_position']} | d_face={g['d_face_over_T']}"
                )
                if q["flags"]:
                    info += " | " + ", ".join(q["flags"])
                h_cells.append(
                    '<div class="hand-pair">'
                    + img_card(rel_name(h["h1"]["path"]), f"H1 1.5x {h['h1']['wh']}")
                    + img_card(rel_name(h["h2"]["path"]), f"H2 2.2x {h['h2']['wh']}", badge)
                    + f'<div class="meta">{html.escape(info)}</div></div>'
                )
            else:
                h_cells.append('<div class="empty">未检出</div>')

        h3 = s["h3_interaction"]
        h3_html = (
            img_card(rel_name(h3["path"]), f"H3 {h3['kind']} {h3['wh']} hands={h3['involved_hand_ids']}")
            if h3
            else '<div class="empty">无需交互裁剪</div>'
        )

        risk_badge = '<span class="tag bad">多人/前景风险</span>' if gg["bystander_risk"] else '<span class="tag ok">单人</span>'
        geom_html = (
            f"<b>{html.escape(sid)}</b> {risk_badge}<br>"
            f"<small>{html.escape(s['pair_id'])}</small><br>"
            f"原图: {s['target_hw'][1]}×{s['target_hw'][0]}<br>"
            f"检出人数: raw={gg['raw_persons_detected']} / fg={gg['fg_persons_detected']}<br>"
            f"头部侧倾: {gg['head_roll_deg']}° ({gg['head_tilt_geom']})<br>"
            f"2D 偏航提示: {gg['head_yaw_geom_hint']}<br>"
            f"原始人脸: {s['face_f1']['raw_face_wh'][0]:.0f}×{s['face_f1']['raw_face_wh'][1]:.0f}px<br>"
            f"Q4 路由: <b>{rp['total_calls']} 次</b> ({html.escape(rp['scenario'])})<br>"
            f"SDPose 一致性误差: {s['sdpose_cross_check_max_diff_px']} px"
        )
        f1_cap = f"F1 1.3x {s['face_f1']['wh']} oob={s['face_f1']['oob_ratio']}"
        f2_cap = f"F2 1.8x {s['face_f2']['wh']} oob={s['face_f2']['oob_ratio']}"
        rows_html.append(
            f"<tr>"
            f"<td>{geom_html}</td>"
            f"<td>{img_card(ov, 'SDPose+ROI叠图')}{img_card(orig, 'Target B 原图')}</td>"
            f"<td>{img_card(f1, f1_cap)}</td>"
            f"<td>{img_card(f2, f2_cap)}</td>"
            f"<td>{h_cells[0]}</td>"
            f"<td>{h_cells[1]}</td>"
            f"<td>{h3_html}</td>"
            f"</tr>"
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>01 局部裁剪质量审阅（val_16 Stage 0）</title>
<style>
  body {{ font: 14px/1.5 system-ui, -apple-system, sans-serif; margin: 20px; background: #f6f8fa; color: #1f2937; }}
  h1 {{ margin: 0 0 8px; }}
  .nav {{ margin-bottom: 16px; display: flex; flex-wrap: wrap; gap: 8px; }}
  .nav a {{ text-decoration: none; padding: 6px 12px; border-radius: 6px; background: #e5edf7; color: #1d4ed8; font-weight: 600; }}
  .nav a.active {{ background: #1d4ed8; color: #fff; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; box-shadow: 0 1px 4px rgba(0,0,0,.06); }}
  th, td {{ border: 1px solid #d8e1ea; padding: 8px; vertical-align: top; }}
  th {{ position: sticky; top: 0; background: #e8f1fb; z-index: 2; text-align: left; }}
  img {{ max-width: 170px; max-height: 190px; border-radius: 4px; border: 1px solid #cbd5e1; display: block; }}
  .cell-img {{ margin-bottom: 6px; }}
  .cap {{ font-size: 12px; color: #475569; margin-top: 2px; }}
  .meta {{ font-size: 11px; color: #334155; background: #f8fafc; padding: 4px 6px; border-radius: 4px; margin-top: 4px; }}
  .empty {{ color: #94a3b8; font-style: italic; padding: 12px 4px; }}
  .tag {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .tag.ok {{ background: #dcfce7; color: #166534; }}
  .tag.warn {{ background: #fef3c7; color: #92400e; }}
  .tag.bad {{ background: #fee2e2; color: #991b1b; }}
  .hand-pair {{ display: flex; flex-direction: column; gap: 4px; }}
</style>
</head>
<body>
<div class="nav">
  <a class="active" href="01_局部裁剪质量审阅.html">01 局部裁剪质量审阅</a>
  <a href="02_面部动作识别对照.html">02 面部动作识别对照</a>
  <a href="03_手部动作识别对照.html">03 手部动作识别对照</a>
  <a href="04_完整提示词重写对照.html">04 完整提示词重写对照</a>
  <a href="05_错误案例分析.html">05 错误案例分析</a>
  <a href="06_推理成本对照.html">06 推理成本对照</a>
  <a href="07_随机盲评.html">07 随机盲评</a>
</div>
<h1>01 · Stage 0 局部裁剪质量审阅（val_16，共 16 对）</h1>
<p>全部 ROI 均从 Target B 原图分辨率直接裁剪，保持原始像素纵横比与真实头部旋转角（不做五点正脸对齐、不做美颜/锐化/超分），越界部分补黑边并记录有效区域。点击任意缩略图查看原尺寸。</p>
<table>
  <thead>
    <tr>
      <th style="width:210px">样本与 SDPose 几何</th>
      <th>Target 原图 &amp; 关键点叠图</th>
      <th>F1 面部紧裁 (1.3×)</th>
      <th>F2 完整头部 (1.8×)</th>
      <th>手 1（画面偏左）H1 / H2</th>
      <th>手 2（画面偏右）H1 / H2</th>
      <th>H3 交互区域</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</body>
</html>"""
    out_p = REPORT / "01_局部裁剪质量审阅.html"
    out_p.write_text(page, encoding="utf-8")
    return out_p


def main() -> None:
    d = json.loads((DATA / "stage0_rois_geom.json").read_text(encoding="utf-8"))
    samples = d["samples"]
    for s in samples:
        sid = s["short_id"]
        gg = s["global_geom"]
        print(
            f"[{sid}] diff={s['sdpose_cross_check_max_diff_px']}px raw_p={gg['raw_persons_detected']} "
            f"roll={gg['head_roll_deg']}({gg['head_tilt_geom']}) yaw={gg['head_yaw_geom_hint']} "
            f"F1={s['face_f1']['wh']} F2={s['face_f2']['wh']}"
        )
        for h in s["hands"]:
            q, g = h["quality"], h["geom"]
            print(
                f"   H{h['hand_id']}({h['anat_internal_only']}) {q['tier']} k={q['valid_kpts_030']}(0.1:{q['valid_kpts_010']}) "
                f"span={q['raw_span_wh']} conf={q['mean_conf']}(med={q['median_conf']},w={q['wrist_body_conf']},r={q['hand_root_conf']}) "
                f"wgap={q['wrist_gap_over_T']} oob={q['oob_ratio_h1']}/{q['oob_ratio_h2']} pos={g['screen_position']} "
                f"above={g['above_head']} dface={g['d_face_over_T']} flags={q['flags']}"
            )
        if s["h3_interaction"]:
            h3 = s["h3_interaction"]
            print(f"   H3={h3['kind']} wh={h3['wh']} involved={h3['involved_hand_ids']}")

    sheets = build_contact_sheets(samples)
    p01 = build_page01(samples)
    print("\nBuilt contact sheets:", [str(p) for p in sheets])
    print("Built Page 01:", p01)


if __name__ == "__main__":
    main()
