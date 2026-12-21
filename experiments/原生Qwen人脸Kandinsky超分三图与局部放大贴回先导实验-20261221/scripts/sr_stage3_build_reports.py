#!/usr/bin/env python3
"""Stage 3: Build offline interactive HTML visual comparison pages, CSV, and summary.json.

Reuses locked zero-SR baselines (Base-512 A, Base-1024 E, Base-Native D) directly from:
  experiments/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221/output/
so every HTML opens 100% offline with zero broken links.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from statistics import mean

LOCAL_EXP_ROOT = Path(
    r"d:\codeplus\pictureedit\experiments\原生Qwen人脸Kandinsky超分三图与局部放大贴回先导实验-20261221"
)
LOCAL_HR_ROOT = Path(
    r"d:\codeplus\pictureedit\experiments\原生Qwen高分辨率姿态编辑与人脸身份保持-20261221"
)

PILOT6_IDS = [
    "pair_1122_6aa38162",
    "pair_293_6846b316",
    "pair_349_6aec48bf",
    "pair_518_6acccb62",
    "pair_847_690c877b",
    "pair_079_6aaf5958",
]

# Columns for Face ROI comparison (in exact comparison order!)
ARM_COLS = [
    ("BASE_A", "Base-512 (原A)", "hr", "1_输入512输出512"),
    ("K1", "K1: 512三图SR", "sr", "1_512三图Kandinsky超分人脸"),
    ("BASE_E", "Base-1024 (原E)", "hr", "5_输入1024输出1024"),
    ("K2", "K2: 1024三图SR", "sr", "2_1024三图Kandinsky超分人脸"),
    ("K3", "K3: 1024原框SR贴回", "sr", "3_1024原框SR贴回"),
    ("K4", "K4: 1024放大SR贴回", "sr", "4_1024局部放大SR贴回"),
    ("K4S", "K4缩回还原(贴1024)", "sr", "4b_1024局部放大SR贴回_缩回还原"),
    ("BASE_D", "Base-原图 (原D)", "hr", "4_原图输入原图输出"),
]


def rel_from_report(target: Path, report_dir: Path) -> str:
    return Path(target).relative_to(LOCAL_EXP_ROOT.parent).as_posix() if False else os_relpath(target, report_dir)


def os_relpath(target: Path, start: Path) -> str:
    import os
    return os.path.relpath(str(target), str(start)).replace("\\", "/")


def fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def safe_mean(vals):
    xs = [x for x in vals if x is not None]
    return round(mean(xs), 4) if xs else None


def load_arm_record(source: str, folder: str, pid: str) -> dict:
    if source == "hr":
        p = LOCAL_HR_ROOT / "output" / folder / f"{pid}.json"
        rec = json.loads(p.read_text(encoding="utf8"))
        pose_p = LOCAL_HR_ROOT / "output" / folder / "pose.json"
        pose = (json.loads(pose_p.read_text(encoding="utf8")).get("rows") or {}).get(pid, {}) if pose_p.is_file() else {}
        rec["_pose"] = pose
        return rec
    if folder == "4b_1024局部放大SR贴回_缩回还原":
        k4 = json.loads((LOCAL_EXP_ROOT / "output/4_1024局部放大SR贴回" / f"{pid}.json").read_text(encoding="utf8"))
        sh = k4.get("k4_shrunk_restored") or {}
        return {
            "pair_id": pid,
            "final_unpadded_hw": k4["final_unpadded_hw"],
            "target_face_tokens": k4.get("target_face_tokens"),
            "resources": k4.get("resources"),
            "face": sh.get("face"),
            "_pose": {},
        }
    p = LOCAL_EXP_ROOT / "output" / folder / f"{pid}.json"
    rec = json.loads(p.read_text(encoding="utf8"))
    pose_p = LOCAL_EXP_ROOT / "output" / folder / "pose.json"
    pose = (json.loads(pose_p.read_text(encoding="utf8")).get("rows") or {}).get(pid, {}) if pose_p.is_file() else {}
    rec["_pose"] = pose
    return rec


def common_css() -> str:
    return """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; margin: 16px; background: #111318; color: #e8ecf2; }
    h1 { font-size: 20px; margin: 0 0 8px 0; }
    .sub { color: #9aa4b2; font-size: 13px; margin-bottom: 12px; line-height: 1.5; }
    .toolbar { position: sticky; top: 0; z-index: 50; background: #181c24; border: 1px solid #2b3240; border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    .toolbar label { font-size: 13px; color: #cbd5e1; }
    .toolbar select, .toolbar button { background: #232936; color: #e8ecf2; border: 1px solid #3a4458; border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 13px; }
    .toolbar button.active { background: #2563eb; border-color: #3b82f6; }
    .table-wrap { overflow-x: auto; border: 1px solid #2b3240; border-radius: 8px; }
    table { border-collapse: separate; border-spacing: 0; width: max-content; background: #151922; }
    th, td { border-right: 1px solid #262c38; border-bottom: 1px solid #262c38; padding: 8px; vertical-align: top; text-align: center; }
    th { position: sticky; top: 0; z-index: 10; background: #1d2330; font-size: 12px; color: #dbe4f0; }
    th.sticky-col-0, td.sticky-col-0 { position: sticky; left: 0; z-index: 12; background: #171c26; min-width: 145px; text-align: left; }
    th.sticky-col-1, td.sticky-col-1 { position: sticky; left: 162px; z-index: 12; background: #171c26; }
    th.sticky-col-2, td.sticky-col-2 { position: sticky; left: calc(162px + var(--roi-size, 224px) + 17px); z-index: 12; background: #171c26; }
    th.sticky-col-0, th.sticky-col-1, th.sticky-col-2 { z-index: 20; background: #202736; }
    .roi-img { width: var(--roi-size, 224px); height: var(--roi-size, 224px); object-fit: contain; background: #090b10; border-radius: 4px; cursor: zoom-in; display: block; margin: 0 auto; }
    .full-img { width: var(--full-w, 240px); height: auto; max-height: 380px; object-fit: contain; background: #090b10; border-radius: 4px; cursor: zoom-in; display: block; margin: 0 auto; }
    .meta { font-size: 11px; color: #9aa4b2; margin-top: 5px; line-height: 1.4; text-align: left; max-width: var(--roi-size, 224px); margin-left: auto; margin-right: auto; }
    .meta b { color: #e2e8f0; }
    .badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; background: #263147; color: #93c5fd; margin: 1px 2px 1px 0; }
    .good { color: #4ade80; font-weight: 600; }
    .warn { color: #fbbf24; font-weight: 600; }
    .bad { color: #f87171; font-weight: 600; }
    .hide-scores .score-line { display: none; }
    .modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); z-index: 200; align-items: center; justify-content: center; flex-direction: column; padding: 20px; }
    .modal.open { display: flex; }
    .modal img { max-width: 95vw; max-height: 86vh; object-fit: contain; border: 1px solid #3a4458; border-radius: 6px; }
    .modal-cap { color: #e2e8f0; font-size: 13px; margin-top: 8px; }
    """


def modal_js() -> str:
    return """
    <div id="modal" class="modal" onclick="this.classList.remove('open')">
      <img id="modal-img" src="" />
      <div id="modal-cap" class="modal-cap"></div>
    </div>
    <script>
    function openModal(src, cap) {
      document.getElementById('modal-img').src = src;
      document.getElementById('modal-cap').textContent = cap || src;
      document.getElementById('modal').classList.add('open');
    }
    document.addEventListener('keydown', e => { if (e.key === 'Escape') document.getElementById('modal').classList.remove('open'); });
    </script>
    """


def build_html_01_pasteback(report_dir: Path, pb_audit: dict, sr_manifest: dict) -> None:
    """HTML 01: Direct comparison between Original Source and Kandinsky SR x2_c0 / Paste-back variants."""
    cols = [
        ("orig_source", "原图 Source (R0)"),
        ("sr_face_x2_c0", "Kandinsky SR ×2 裸裁图"),
        ("pasteback_native_samebox", "原图原框 SR 贴回"),
        ("source_1024_orig", "1024 原图 Source"),
        ("source_1024_sr_samebox", "1024 原框 SR 贴回 (K3输入)"),
        ("source_1024_sr_magnified", "1024 局部放大 SR 贴回 (K4输入)"),
    ]
    rows_html = []
    for pid in PILOT6_IDS:
        pa = pb_audit[pid]
        sr = sr_manifest["pairs"][pid]
        tags_html = "".join(f'<span class="badge">{html.escape(t)}</span>' for t in pa["tags"])
        tds = [
            f'<td class="sticky-col-0"><b>{pid}</b><br/>{tags_html}<br/>'
            f'<div class="meta">原框外最大像素差: <b>{pa["native_pasteback_outside_box_max_diff"]}</b><br/>'
            f'原框内 MAE(/255): <b>{pa["native_pasteback_inside_box_mae_255"]}</b><br/>'
            f'K4 放大倍率: <b>{pa["zoom_factor"]}×</b><br/>'
            f'SR 耗时: <b>{sr["sr_sec"]}s</b><br/>'
            f'Crop→SR: <b>{sr["orig_crop_wh"][0]}→{sr["sr_face_wh"][0]}px</b></div></td>'
        ]
        for idx, (vkey, vlabel) in enumerate(cols):
            v = pa["variants"][vkey]
            roi_a256 = LOCAL_EXP_ROOT / "output/贴回对比" / pid / f"{vkey}_aligned256.png"
            roi_raw = LOCAL_EXP_ROOT / "output/贴回对比" / pid / f"{vkey}_raw.png"
            if vkey == "orig_source":
                full_p = LOCAL_HR_ROOT / "output/参考图与重建" / pid / "source_R0_原图RGB.png"
            elif vkey == "sr_face_x2_c0":
                full_p = LOCAL_EXP_ROOT / "output/sr_inputs" / pid / "sr_face_x2_c0.png"
            elif vkey == "pasteback_native_samebox":
                full_p = LOCAL_EXP_ROOT / "output/sr_inputs" / pid / "source_sr_pasteback_native.png"
            else:
                full_p = LOCAL_EXP_ROOT / "output/sr_inputs" / pid / f"{vkey}.png"

            if not roi_raw.is_file():
                roi_raw = full_p
            if not roi_a256.is_file():
                roi_a256 = roi_raw

            r_a256 = os_relpath(roi_a256, report_dir)
            r_raw = os_relpath(roi_raw, report_dir)
            r_full = os_relpath(full_p, report_dir)
            cls = "sticky-col-1" if idx == 0 else ""
            g_s = fmt(v["glint_vs_orig"], 4)
            w_s = fmt(v["w600k_vs_orig"], 4)
            psnr_s = fmt(v["psnr_a256_vs_orig"], 2) if v["psnr_a256_vs_orig"] is not None else "∞"
            lp_s = fmt(v["lpips_a256_vs_orig"], 4)
            tds.append(
                f'<td class="{cls}">'
                f'<img class="roi-img" data-a256="{r_a256}" data-raw="{r_raw}" src="{r_raw}" '
                f'onclick="openModal(\'{r_full}\', \'{pid} | {vlabel} ({v["image_wh"][0]}x{v["image_wh"][1]})\')" />'
                f'<div class="meta">'
                f'图尺寸: <b>{v["image_wh"][0]}×{v["image_wh"][1]}</b> | 脸宽: <b>{fmt(v["face_w_px"],1)}px</b><br/>'
                f'<span class="score-line">w600k/Glint vs 原图: <b>{w_s} / {g_s}</b><br/>'
                f'Lap256: <b>{fmt(v["lap256"],1)}</b> | PSNR: <b>{psnr_s}</b> | LPIPS: <b>{lp_s}</b></span>'
                f'</div></td>'
            )
        rows_html.append("<tr>" + "".join(tds) + "</tr>")

    ths = ['<th class="sticky-col-0">样本 / 贴回审计</th>'] + [
        f'<th class="{"sticky-col-1" if i == 0 else ""}">{html.escape(lbl)}</th>'
        for i, (_, lbl) in enumerate(cols)
    ]

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>01 · 贴回图与原图局部超分对比（Kandinsky-ImageSR-2.0 x2_c0）</title>
<style>{common_css()}</style></head>
<body>
<h1>01 · 贴回图与原图局部超分直接对比（Kandinsky-ImageSR-2.0 x2_c0）</h1>
<div class="sub">直接对比原始 Source 与 Kandinsky SR ×2 超分裸图、原图原框羽化贴回、1024 原图、1024 原框贴回（K3 输入）与 1024 局部放大贴回（K4 输入）。点击任意 ROI 可查看对应完整原图 / 贴回全图。</div>
<div class="toolbar">
  <label>ROI 显示尺寸:
    <select onchange="document.documentElement.style.setProperty('--roi-size', this.value+'px')">
      <option value="160">160px</option><option value="224" selected>224px</option><option value="320">320px</option><option value="420">420px</option>
    </select>
  </label>
  <label>裁剪模式:
    <select onchange="document.querySelectorAll('.roi-img').forEach(im=>im.src=im.dataset[this.value])">
      <option value="raw" selected>原始像素 ROI (raw)</option>
      <option value="a256">256×256 五点对齐 (aligned256)</option>
    </select>
  </label>
  <button onclick="document.body.classList.toggle('hide-scores'); this.classList.toggle('active')">隐藏/显示自动指标</button>
</div>
<div class="table-wrap"><table>
  <thead><tr>{"".join(ths)}</tr></thead>
  <tbody>{"".join(rows_html)}</tbody>
</table></div>
{modal_js()}
</body></html>"""
    (report_dir / "01_贴回图与原图局部超分对比.html").write_text(doc, encoding="utf8")


def build_html_02_face_roi(report_dir: Path, samples: dict, arm_records: dict) -> None:
    """HTML 02: Main Face ROI comparison across Baselines (512/1024/Native) and K1..K4."""
    ths = [
        '<th class="sticky-col-0">样本</th>',
        '<th class="sticky-col-1">高清 Source (R0)</th>',
        '<th class="sticky-col-2">高清 Target GT (R0)</th>',
    ] + [f"<th>{html.escape(lbl)}</th>" for _, lbl, _, _ in ARM_COLS]

    rows_html = []
    for pid in PILOT6_IDS:
        sp = samples[pid]
        tags_html = "".join(f'<span class="badge">{html.escape(t)}</span>' for t in sp["tags"])
        src_fw = round(sp["source_bbox_xyxy"][2] - sp["source_bbox_xyxy"][0], 1)
        tgt_fw = round(sp["target_bbox_xyxy"][2] - sp["target_bbox_xyxy"][0], 1)

        src_raw = os_relpath(LOCAL_HR_ROOT / "output/参考图与重建" / pid / "roi/source_R0_原图RGB_raw.png", report_dir)
        src_a256 = os_relpath(LOCAL_HR_ROOT / "output/参考图与重建" / pid / "roi/source_R0_原图RGB_aligned256.png", report_dir)
        src_full = os_relpath(LOCAL_HR_ROOT / "output/参考图与重建" / pid / "source_R0_原图RGB.png", report_dir)

        gt_raw = os_relpath(LOCAL_HR_ROOT / "output/参考图与重建" / pid / "roi/target_R0_原图RGB_raw.png", report_dir)
        gt_a256 = os_relpath(LOCAL_HR_ROOT / "output/参考图与重建" / pid / "roi/target_R0_原图RGB_aligned256.png", report_dir)
        gt_full = os_relpath(LOCAL_HR_ROOT / "output/参考图与重建" / pid / "target_R0_原图RGB.png", report_dir)

        tds = [
            f'<td class="sticky-col-0"><b>{pid}</b><br/>{tags_html}<br/>'
            f'<div class="meta">原图 Src: {sp["source_rgb"]["hw"][1]}×{sp["source_rgb"]["hw"][0]}<br/>'
            f'原图 Tgt: {sp["target_rgb"]["hw"][1]}×{sp["target_rgb"]["hw"][0]}<br/>'
            f'原脸宽 Src/Tgt: <b>{src_fw} / {tgt_fw} px</b></div></td>',
            f'<td class="sticky-col-1"><img class="roi-img" data-raw="{src_raw}" data-a256="{src_a256}" data-fixed="{src_raw}" src="{src_raw}" '
            f'onclick="openModal(\'{src_full}\', \'{pid} | Source R0\')" /><div class="meta">Src 脸宽: <b>{src_fw}px</b></div></td>',
            f'<td class="sticky-col-2"><img class="roi-img" data-raw="{gt_raw}" data-a256="{gt_a256}" data-fixed="{gt_raw}" src="{gt_raw}" '
            f'onclick="openModal(\'{gt_full}\', \'{pid} | Target GT R0\')" /><div class="meta">GT 脸宽: <b>{tgt_fw}px</b></div></td>',
        ]

        for code, lbl, source, folder in ARM_COLS:
            rec = arm_records[code][pid]
            face = rec.get("face") or {}
            pose = rec.get("_pose") or {}
            base_root = LOCAL_HR_ROOT if source == "hr" else LOCAL_EXP_ROOT
            roi_dir = base_root / "output/人脸ROI" / folder
            full_p = base_root / "output" / folder / f"{pid}.png"

            raw_p = roi_dir / f"{pid}_raw.png"
            a256_p = roi_dir / f"{pid}_aligned256.png"
            fix_p = roi_dir / f"{pid}_fixedbox.png"
            use_raw = raw_p if raw_p.is_file() else fix_p
            use_a256 = a256_p if a256_p.is_file() else fix_p

            r_raw = os_relpath(use_raw, report_dir)
            r_a256 = os_relpath(use_a256, report_dir)
            r_fix = os_relpath(fix_p, report_dir)
            r_full = os_relpath(full_p, report_dir)

            w_val = face.get("w600k")
            g_val = face.get("glint")
            lap_val = (face.get("sharpness_std256") or {}).get("laplacian_var")
            b17 = pose.get("body17")
            h42 = pose.get("hands42")
            res = rec.get("resources") or {}
            hw = rec.get("final_unpadded_hw") or ["?", "?"]

            tds.append(
                f'<td>'
                f'<img class="roi-img" data-raw="{r_raw}" data-a256="{r_a256}" data-fixed="{r_fix}" src="{r_raw}" '
                f'onclick="openModal(\'{r_full}\', \'{pid} | {lbl} ({hw[1]}x{hw[0]})\')" />'
                f'<div class="meta">'
                f'输出: <b>{hw[1]}×{hw[0]}</b> | 脸宽: <b>{fmt(face.get("face_w_px"),1)}px</b><br/>'
                f'脸Tok: <b>{rec.get("target_face_tokens","—")}</b> | 耗时: <b>{fmt(res.get("total_sec"),1)}s</b><br/>'
                f'<span class="score-line">w600k: <b>{fmt(w_val,4)}</b> | Glint: <b>{fmt(g_val,4)}</b><br/>'
                f'Lap256: <b>{fmt(lap_val,1)}</b> | NME: <b>{fmt(face.get("nme"),4)}</b><br/>'
                f'Body17: <b>{fmt(b17,3)}</b> | Hands42: <b>{fmt(h42,3)}</b></span>'
                f'</div></td>'
            )
        rows_html.append("<tr>" + "".join(tds) + "</tr>")

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>02 · Kandinsky SR 三图与局部放大贴回人脸 ROI 对照（先导 6 对）</title>
<style>{common_css()}</style></head>
<body>
<h1>02 · Kandinsky SR 三图与局部放大贴回人脸 ROI 对照（先导 6 对，纯 Qwen-Image-2.1 零 Adapter）</h1>
<div class="sub">横向并排对比 512 基线、K1（512三图SR）、1024 基线、K2（1024三图SR）、K3（1024原框SR贴回）、K4（1024局部放大SR贴回原始与缩回还原）及 原图上限（D）。点击任意人脸 ROI 可查看完整生成图。</div>
<div class="toolbar">
  <label>ROI 显示尺寸:
    <select onchange="document.documentElement.style.setProperty('--roi-size', this.value+'px')">
      <option value="112">112px</option><option value="224" selected>224px</option><option value="336">336px</option><option value="448">448px</option>
    </select>
  </label>
  <label>ROI 裁剪模式:
    <select onchange="document.querySelectorAll('.roi-img').forEach(im=>im.src=im.dataset[this.value])">
      <option value="raw" selected>原始像素 ROI (raw)</option>
      <option value="a256">256×256 五点对齐 (aligned256)</option>
      <option value="fixed">固定目标框裁剪 (fixedbox)</option>
    </select>
  </label>
  <button onclick="document.body.classList.toggle('hide-scores'); this.classList.toggle('active')">隐藏/显示自动指标</button>
</div>
<div class="table-wrap"><table>
  <thead><tr>{"".join(ths)}</tr></thead>
  <tbody>{"".join(rows_html)}</tbody>
</table></div>
{modal_js()}
</body></html>"""
    (report_dir / "02_三图SR与局部放大贴回人脸ROI对照.html").write_text(doc, encoding="utf8")


def build_html_03_full_images(report_dir: Path, samples: dict, arm_records: dict) -> None:
    """HTML 03: Full-image pose, proportion, hat/clothing, and K4 magnified-skeleton & pasteback check."""
    full_cols = [
        ("SRC", "原图 Source"),
        ("POSE", "目标姿态骨架"),
        ("K4_SRC", "K4放大贴回源图"),
        ("K4_POSE", "K4放大目标骨架"),
        ("GT", "Target GT"),
        ("BASE_E", "Base-1024 (原E)"),
        ("K1", "K1: 512三图SR"),
        ("K2", "K2: 1024三图SR"),
        ("K3", "K3: 1024原框SR贴回"),
        ("K4", "K4: 1024放大SR(原始)"),
        ("K4S", "K4: 缩回还原(贴1024)"),
        ("BASE_D", "Base-原图 (原D)"),
    ]
    ths = ['<th class="sticky-col-0">样本</th>'] + [f"<th>{html.escape(lbl)}</th>" for _, lbl in full_cols]
    rows_html = []
    for pid in PILOT6_IDS:
        sp = samples[pid]
        tags_html = "".join(f'<span class="badge">{html.escape(t)}</span>' for t in sp["tags"])
        tds = [f'<td class="sticky-col-0"><b>{pid}</b><br/>{tags_html}</td>']
        for key, lbl in full_cols:
            if key == "SRC":
                p = LOCAL_HR_ROOT / "output/参考图与重建" / pid / "source_R0_原图RGB.png"
                note = "原图"
            elif key == "POSE":
                p = LOCAL_HR_ROOT / "output/参考图与重建" / pid / "target_pose_raw.png"
                note = "原骨架"
            elif key == "K4_SRC":
                p = LOCAL_EXP_ROOT / "output/sr_inputs" / pid / "source_1024_sr_magnified.png"
                note = "K4输入源图"
            elif key == "K4_POSE":
                p = LOCAL_EXP_ROOT / "output/sr_inputs" / pid / "pose_1024_magnified.png"
                note = "K4放大骨架"
            elif key == "GT":
                p = LOCAL_HR_ROOT / "output/参考图与重建" / pid / "target_R0_原图RGB.png"
                note = "目标真值"
            else:
                src_type, folder = next((s, f) for c, _, s, f in ARM_COLS if c == key)
                base_root = LOCAL_HR_ROOT if src_type == "hr" else LOCAL_EXP_ROOT
                p = base_root / "output" / folder / f"{pid}.png"
                rec = arm_records[key][pid]
                pose = rec.get("_pose") or {}
                face = rec.get("face") or {}
                note = f'w600k={fmt(face.get("w600k"),3)} | B17={fmt(pose.get("body17"),3)} | ppl={pose.get("people","—")}'
            rp = os_relpath(p, report_dir)
            tds.append(
                f'<td><img class="full-img" src="{rp}" onclick="openModal(\'{rp}\', \'{pid} | {lbl}\')" />'
                f'<div class="meta"><span class="score-line">{note}</span></div></td>'
            )
        rows_html.append("<tr>" + "".join(tds) + "</tr>")

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>03 · 完整图片与姿态结构对照（含 K4 放大输入/骨架与缩回还原）</title>
<style>{common_css()}</style></head>
<body>
<h1>03 · 完整图片与姿态结构对照（检查头身比例、姿态跟随、衣帽与贴边自然度）</h1>
<div class="sub">展示 K4 局部放大贴回源图与同倍率放大骨架，以及 K1–K4 完整出图与 Base-1024 / Base-原图并排对照。点击图片放大查看原始像素。</div>
<div class="toolbar">
  <label>单列宽度:
    <select onchange="document.documentElement.style.setProperty('--full-w', this.value+'px')">
      <option value="180">180px</option><option value="240" selected>240px</option><option value="320">320px</option><option value="420">420px</option>
    </select>
  </label>
  <button onclick="document.body.classList.toggle('hide-scores'); this.classList.toggle('active')">隐藏/显示自动指标</button>
</div>
<div class="table-wrap"><table>
  <thead><tr>{"".join(ths)}</tr></thead>
  <tbody>{"".join(rows_html)}</tbody>
</table></div>
{modal_js()}
</body></html>"""
    (report_dir / "03_完整图片与姿态结构对照.html").write_text(doc, encoding="utf8")


def main() -> None:
    report_dir = LOCAL_EXP_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    sr_manifest = json.loads((LOCAL_EXP_ROOT / "data/sr_manifest.json").read_text(encoding="utf8"))
    pb_audit = json.loads((LOCAL_EXP_ROOT / "output/metrics/pasteback_source_audit.json").read_text(encoding="utf8"))
    samples_list = json.loads((LOCAL_EXP_ROOT / "data/pilot6_samples.json").read_text(encoding="utf8"))
    samples = {s["pair_id"]: s for s in samples_list}

    arm_records = {}
    for code, _, source, folder in ARM_COLS:
        arm_records[code] = {pid: load_arm_record(source, folder, pid) for pid in PILOT6_IDS}

    build_html_01_pasteback(report_dir, pb_audit, sr_manifest)
    build_html_02_face_roi(report_dir, samples, arm_records)
    build_html_03_full_images(report_dir, samples, arm_records)

    # Export summary.json and per-sample CSV (UTF-8 no BOM)
    summary = {"pilot6_ids": PILOT6_IDS, "pasteback_source_summary": {}, "arms_summary": {}}

    # Pasteback summary
    for vkey in ("orig_source", "sr_face_x2_c0", "pasteback_native_samebox", "source_1024_orig", "source_1024_sr_samebox", "source_1024_sr_magnified"):
        vs = [pb_audit[pid]["variants"][vkey] for pid in PILOT6_IDS]
        summary["pasteback_source_summary"][vkey] = {
            "glint_vs_orig": safe_mean([v["glint_vs_orig"] for v in vs]),
            "w600k_vs_orig": safe_mean([v["w600k_vs_orig"] for v in vs]),
            "face_w_px": safe_mean([v["face_w_px"] for v in vs]),
            "lap256": safe_mean([v["lap256"] for v in vs]),
            "ten256": safe_mean([v["ten256"] for v in vs]),
            "psnr_a256": safe_mean([v["psnr_a256_vs_orig"] for v in vs]),
            "ssim_a256": safe_mean([v["ssim_a256_vs_orig"] for v in vs]),
            "lpips_a256": safe_mean([v["lpips_a256_vs_orig"] for v in vs]),
        }

    # Arms summary + CSV rows
    csv_rows = []
    for code, lbl, _, _ in ARM_COLS:
        recs = [arm_records[code][pid] for pid in PILOT6_IDS]
        summary["arms_summary"][code] = {
            "label": lbl,
            "detected_rate": round(sum(1 for r in recs if (r.get("face") or {}).get("assigned")) / len(recs), 4),
            "glint": safe_mean([(r.get("face") or {}).get("glint") for r in recs]),
            "w600k": safe_mean([(r.get("face") or {}).get("w600k") for r in recs]),
            "nme": safe_mean([(r.get("face") or {}).get("nme") for r in recs]),
            "face_w_px": safe_mean([(r.get("face") or {}).get("face_w_px") for r in recs]),
            "target_face_tokens": safe_mean([r.get("target_face_tokens") for r in recs]),
            "lap256": safe_mean([((r.get("face") or {}).get("sharpness_std256") or {}).get("laplacian_var") for r in recs]),
            "body17_pck": safe_mean([(r.get("_pose") or {}).get("body17") for r in recs]),
            "hands42_pck": safe_mean([(r.get("_pose") or {}).get("hands42") for r in recs]),
            "head5_pck": safe_mean([(r.get("_pose") or {}).get("head5") for r in recs]),
            "single_person_rate": safe_mean([1.0 if (r.get("_pose") or {}).get("people") == 1 else (0.0 if (r.get("_pose") or {}).get("people") is not None else None) for r in recs]),
            "total_sec": safe_mean([(r.get("resources") or {}).get("total_sec") for r in recs]),
            "peak_alloc_gib": safe_mean([(r.get("resources") or {}).get("peak_allocated_gib") for r in recs]),
        }
        for pid in PILOT6_IDS:
            r = arm_records[code][pid]
            f = r.get("face") or {}
            p = r.get("_pose") or {}
            res = r.get("resources") or {}
            csv_rows.append({
                "pair_id": pid,
                "arm_code": code,
                "arm_label": lbl,
                "assigned": f.get("assigned"),
                "glint": f.get("glint"),
                "w600k": f.get("w600k"),
                "nme": f.get("nme"),
                "face_w_px": f.get("face_w_px"),
                "target_face_tokens": r.get("target_face_tokens"),
                "lap256": (f.get("sharpness_std256") or {}).get("laplacian_var"),
                "body17_pck": p.get("body17"),
                "hands42_pck": p.get("hands42"),
                "head5_pck": p.get("head5"),
                "gen_people_count": p.get("people"),
                "total_sec": res.get("total_sec"),
                "peak_alloc_gib": res.get("peak_allocated_gib"),
            })

    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    with (report_dir / "逐样本对比.csv").open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("=== HTML & SUMMARY BUILT ===")
    for k, v in summary["arms_summary"].items():
        print(f"  {k:7s} | w600k={fmt(v['w600k'])} glint={fmt(v['glint'])} lap256={fmt(v['lap256'],1)} "
              f"B17={fmt(v['body17_pck'],3)} H42={fmt(v['hands42_pck'],3)} t={fmt(v['total_sec'],1)}s")


if __name__ == "__main__":
    main()
