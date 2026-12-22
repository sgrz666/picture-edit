#!/usr/bin/env python3
"""Aggregate Group A / B / C + Multi-Seed results into 6 offline HTML panels, CSV, summary.json, and visual contact sheets.

Generates:
  report/01_高清人脸参考对照.html
  report/02_局部重绘人脸对照.html
  report/03_完整图片对照.html
  report/04_随机盲评.html
  report/05_正确与错误身份对照.html
  report/06_V2原图分辨率诊断.html
  report/逐样本评分.csv
  report/盲评答案.csv
  report/summary.json
  output/visual_sheets/*.jpg   (compact contact sheets for visual auditing)
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (  # noqa: E402
    GROUP_A_ARMS,
    GROUP_A_BY_CODE,
    GROUP_B_ARMS,
    GROUP_B_BY_CODE,
    GROUP_C_ARMS,
    GROUP_C_BY_CODE,
    PILOT8_IDS,
    SERVER_EXP_ROOT,
    write_json,
)


COMMON_CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
       background: #0f1117; color: #e6edf3; margin: 0; padding: 18px 22px; }
h1 { font-size: 20px; margin: 0 0 8px; }
.sub { color: #9aa4b2; font-size: 13px; margin-bottom: 14px; line-height: 1.5; }
.bar { position: sticky; top: 0; z-index: 20; background: #161b22; border: 1px solid #30363d;
       border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; display: flex; flex-wrap: wrap;
       gap: 10px 16px; align-items: center; font-size: 13px; }
.bar label { color: #9aa4b2; }
.bar select, .bar button { background: #21262d; color: #e6edf3; border: 1px solid #30363d;
                           border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 13px; }
.bar button.active { background: #1f6feb; border-color: #388bfd; }
.tbl-wrap { overflow-x: auto; border: 1px solid #30363d; border-radius: 8px; }
table { border-collapse: collapse; width: max-content; min-width: 100%; }
th, td { border: 1px solid #262c36; padding: 8px; vertical-align: top; text-align: center; }
th { background: #161b22; position: sticky; top: 56px; z-index: 10; font-size: 12px; color: #c9d1d9; }
td.sticky-0, th.sticky-0 { position: sticky; left: 0; z-index: 12; background: #131720; min-width: 150px; text-align: left; }
td.sticky-1, th.sticky-1 { position: sticky; left: 150px; z-index: 11; background: #131720; }
td.sticky-2, th.sticky-2 { position: sticky; left: 390px; z-index: 11; background: #131720; }
.roi-img { width: var(--roi-size, 224px); height: var(--roi-size, 224px); object-fit: contain;
           background: #090b10; border-radius: 4px; cursor: zoom-in; display: block; margin: 0 auto; }
.full-img { width: var(--full-size, 240px); height: auto; border-radius: 4px; cursor: zoom-in; display: block; margin: 0 auto; }
.proc-img { width: 176px; height: 176px; object-fit: contain; background: #090b10; border-radius: 4px; cursor: zoom-in; display: block; margin: 0 auto; }
.meta { font-size: 11px; color: #9aa4b2; margin-top: 5px; line-height: 1.45; }
.meta b { color: #e6edf3; }
.tag { display: inline-block; background: #21262d; border: 1px solid #30363d; border-radius: 4px;
       padding: 1px 6px; font-size: 11px; margin: 2px 2px 0 0; color: #a5d6ff; }
.good { color: #3fb950; }
.bad { color: #f85149; }
.warn { color: #d29922; }
.hide-scores .score-box { display: none !important; }
.summary-table { width: 100%; margin: 12px 0 18px; border: 1px solid #30363d; }
.summary-table th, .summary-table td { padding: 6px 10px; font-size: 12px; position: static; }
#lightbox { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.92); z-index: 999;
            align-items: center; justify-content: center; flex-direction: column; padding: 20px; }
#lightbox.open { display: flex; }
#lightbox img { max-width: 96vw; max-height: 88vh; object-fit: contain; border: 1px solid #444; }
#lightbox .cap { margin-top: 8px; font-size: 13px; color: #c9d1d9; }
"""

LIGHTBOX_JS = """
<div id="lightbox" onclick="this.classList.remove('open')">
  <img id="lb-img" src="" />
  <div class="cap" id="lb-cap"></div>
</div>
<script>
function openLB(src, cap) {
  document.getElementById('lb-img').src = src;
  document.getElementById('lb-cap').textContent = cap || '';
  document.getElementById('lightbox').classList.add('open');
}
function setRoiSize(px) {
  document.documentElement.style.setProperty('--roi-size', px + 'px');
}
function setFullSize(px) {
  document.documentElement.style.setProperty('--full-size', px + 'px');
}
function toggleScores(cb) {
  document.body.classList.toggle('hide-scores', !cb.checked);
}
function filterSet(val) {
  document.querySelectorAll('tr[data-pilot8]').forEach(tr => {
    if (val === 'all') tr.style.display = '';
    else if (val === 'pilot8') tr.style.display = tr.dataset.pilot8 === '1' ? '' : 'none';
    else tr.style.display = tr.dataset.pilot8 === '0' ? '' : 'none';
  });
}
function switchRoiMode(mode) {
  document.querySelectorAll('img[data-raw]').forEach(img => {
    const src = img.dataset[mode] || img.dataset.aligned256 || img.dataset.raw || img.dataset.fixedbox;
    if (src) img.src = src;
  });
}
</script>
"""


def rel_from_report(exp_root: Path, path_str: str | None) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    try:
        rel = p.relative_to(exp_root)
        return ("../" + rel.as_posix())
    except ValueError:
        return p.as_posix()


def load_arm_records(exp_root: Path, folder: str) -> tuple[dict, dict]:
    arm_dir = exp_root / "output" / folder
    recs = {}
    pose = {}
    if not arm_dir.is_dir():
        return recs, pose
    pose_p = arm_dir / "pose.json"
    if pose_p.is_file():
        pose = json.loads(pose_p.read_text(encoding="utf8")).get("rows", {})
    for p in sorted(arm_dir.glob("pair_*.json")):
        r = json.loads(p.read_text(encoding="utf8"))
        recs[r["pair_id"]] = r
    return recs, pose


def fmt_num(v, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return "—"
    return f"{v:.{digits}f}"


def compute_swap_delta(corr_face: dict | None, swap_face: dict | None, key: str) -> float | None:
    if not corr_face or not swap_face:
        return None
    dk = f"{key}_vs_donor"
    if any(x is None for x in (corr_face.get(key), corr_face.get(dk), swap_face.get(key), swap_face.get(dk))):
        return None
    return round((swap_face[dk] - swap_face[key]) - (corr_face[dk] - corr_face[key]), 5)


def make_diff_heatmap(path_a: str | None, path_b: str | None, out_path: Path) -> str:
    if not path_a or not path_b:
        return ""
    pa, pb = Path(path_a), Path(path_b)
    if not (pa.is_file() and pb.is_file()):
        return ""
    a = np.asarray(Image.open(pa).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(pb).convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    diff = np.abs(a - b).mean(axis=2)
    amp = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(amp, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heat).save(out_path)
    return str(out_path)


def copy_ref_full_thumbs(exp_root: Path, specs: list[dict]):
    """Copy Source RGB, Target GT RGB, and Raw Skeleton into exp_root/output/参考整图 for 100% offline HTML."""
    ref_dir = exp_root / "output/参考整图"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for sp in specs:
        pid = sp["pair_id"]
        for key, suf in (("source_rgb", "src"), ("target_rgb", "gt"), ("raw_skeleton", "skel")):
            dst = ref_dir / f"{pid}_{suf}.jpg"
            if not dst.is_file():
                src_p = Path(sp[key]["path"])
                if src_p.is_file():
                    im = Image.open(src_p).convert("RGB")
                    # Save high-res JPEG (q=92) strictly for HTML full-image viewing (never affects PNG metrics!)
                    im.save(dst, quality=92)


def make_roi_cell(exp_root: Path, rec: dict | None, pose_row: dict | None, a0_rec: dict | None, arm_label: str) -> str:
    if rec is None:
        return "<td><div class='meta'>未运行</div></td>"
    fe = rec.get("face") or {}
    rois = fe.get("roi_paths") or {}
    r_raw = rel_from_report(exp_root, rois.get("raw"))
    r_a256 = rel_from_report(exp_root, rois.get("aligned256"))
    r_a112 = rel_from_report(exp_root, rois.get("aligned112"))
    r_fix = rel_from_report(exp_root, rois.get("fixedbox"))
    full_rel = rel_from_report(exp_root, rec.get("final_image_path"))
    init_src = r_a256 or r_raw or r_fix
    w = fe.get("w600k")
    g = fe.get("glint")
    nme = fe.get("nme")
    lap = (fe.get("sharpness_std256") or {}).get("laplacian_var")
    lap_raw = (fe.get("sharpness_raw_roi") or {}).get("laplacian_var")
    nf = rec.get("nonface_vs_a0") or {}
    out_l1 = nf.get("outside_face_l1")
    b17 = (pose_row or {}).get("body17")
    h42 = (pose_row or {}).get("hands42")
    ppl = (pose_row or {}).get("people")

    a0_w = (a0_rec.get("face") or {}).get("w600k") if a0_rec else None
    dw_cls = ""
    if w is not None and a0_w is not None:
        dw_cls = "good" if (w - a0_w) >= 0.015 else ("bad" if (w - a0_w) <= -0.015 else "")

    det_warn = "<div class='bad'>⚠ 未检出人脸</div>" if not fe.get("assigned") else ""
    cap = html.escape(f"{rec['pair_id']} | {arm_label} | w600k={fmt_num(w)} glint={fmt_num(g)} B17={fmt_num(b17,3)}")
    return (
        f"<td>"
        f"<img class='roi-img' src='{init_src}' data-raw='{r_raw}' data-aligned256='{r_a256}' "
        f"data-aligned112='{r_a112}' data-fixedbox='{r_fix}' onclick=\"openLB('{full_rel}','{cap}')\" />"
        f"{det_warn}"
        f"<div class='meta score-box'>"
        f"<span class='{dw_cls}'>w600k <b>{fmt_num(w)}</b></span> | Glint <b>{fmt_num(g)}</b><br>"
        f"NME {fmt_num(nme)} | Lap256 {fmt_num(lap,1)} (Raw {fmt_num(lap_raw,1)})<br>"
        f"B17 {fmt_num(b17,3)} | H42 {fmt_num(h42,3)} | 人数 {ppl if ppl is not None else '—'} | 脸外L1 {fmt_num(out_l1,4)}"
        f"</div></td>"
    )


def summarize_arm(specs: list[dict], recs: dict, pose: dict, a0_recs: dict) -> dict:
    w_list, g_list, nme_list, lap256_list, lapraw_list, b17_list, h42_list, out_l1_list, in_l1_list = (
        [], [], [], [], [], [], [], [], []
    )
    sec_list, vram_list = [], []
    det_ok = 0
    ppl1 = 0
    ppl_n = 0
    win = tie = loss = 0
    n_present = 0
    for sp in specs:
        pid = sp["pair_id"]
        r = recs.get(pid)
        if not r:
            continue
        n_present += 1
        fe = r.get("face") or {}
        if fe.get("assigned"):
            det_ok += 1
            if fe.get("w600k") is not None:
                w_list.append(fe["w600k"])
            if fe.get("glint") is not None:
                g_list.append(fe["glint"])
            if fe.get("nme") is not None:
                nme_list.append(fe["nme"])
            if fe.get("sharpness_std256"):
                lap256_list.append(fe["sharpness_std256"]["laplacian_var"])
            if fe.get("sharpness_raw_roi"):
                lapraw_list.append(fe["sharpness_raw_roi"]["laplacian_var"])
        a0w = ((a0_recs.get(pid) or {}).get("face") or {}).get("w600k")
        curw = fe.get("w600k")
        if a0w is not None and curw is not None:
            if curw - a0w > 0.01:
                win += 1
            elif curw - a0w < -0.01:
                loss += 1
            else:
                tie += 1
        pr = pose.get(pid) or {}
        if pr.get("body17") is not None:
            b17_list.append(pr["body17"])
        if pr.get("hands42") is not None:
            h42_list.append(pr["hands42"])
        if pr.get("people") is not None:
            ppl_n += 1
            if pr["people"] == 1:
                ppl1 += 1
        nf = r.get("nonface_vs_a0") or {}
        if nf.get("outside_face_l1") is not None:
            out_l1_list.append(nf["outside_face_l1"])
        if nf.get("inside_face_l1") is not None:
            in_l1_list.append(nf["inside_face_l1"])
        res = r.get("resources") or {}
        t_val = res.get("total_sec") or res.get("denoise_and_decode_sec")
        if t_val is not None:
            sec_list.append(t_val)
        if res.get("peak_allocated_gib") is not None:
            vram_list.append(res["peak_allocated_gib"])

    def avg_or_none(xs, d=4):
        return round(float(mean(xs)), d) if xs else None

    return {
        "n_samples": n_present,
        "face_det_rate": round(det_ok / max(1, n_present), 4) if n_present else None,
        "w600k_mean": avg_or_none(w_list, 4),
        "glint_mean": avg_or_none(g_list, 4),
        "nme_mean": avg_or_none(nme_list, 4),
        "lap256_mean": avg_or_none(lap256_list, 2),
        "lap_raw_mean": avg_or_none(lapraw_list, 2),
        "body17_mean": avg_or_none(b17_list, 4),
        "hands42_mean": avg_or_none(h42_list, 4),
        "single_person_rate": round(ppl1 / max(1, ppl_n), 4) if ppl_n else None,
        "outside_face_l1_mean": avg_or_none(out_l1_list, 5),
        "inside_face_l1_mean": avg_or_none(in_l1_list, 5),
        "vs_a0_w600k_wtl": {"win": win, "tie": tie, "loss": loss},
        "avg_sec": avg_or_none(sec_list, 2),
        "peak_vram_gib_max": round(max(vram_list), 2) if vram_list else None,
    }


def build_contact_sheet(exp_root: Path, title: str, specs: list[dict], arm_list: list[tuple[str, dict]], out_jpg: Path, mode: str = "aligned256", cell_px: int = 200):
    """Build compact JPEG contact sheet for subagent visual audit (Source | GT | arms...)."""
    cols = 2 + len(arm_list)
    rows = len(specs)
    if rows == 0 or len(arm_list) == 0:
        return
    hdr_h = 34
    label_h = 24
    pad = 4
    w = cols * (cell_px + pad) + pad + 120
    h = hdr_h + rows * (cell_px + label_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(235, 240, 245))
    col_names = ["Source", "Target GT"] + [a[0] for a in arm_list]
    for ci, cn in enumerate(col_names):
        x = 120 + pad + ci * (cell_px + pad)
        draw.text((x + 4, 14), cn[:22], fill=(160, 210, 255))

    ref_roi_dir = exp_root / "output/人脸ROI/参考真值"
    for ri, sp in enumerate(specs):
        pid = sp["pair_id"]
        y = hdr_h + pad + ri * (cell_px + label_h + pad)
        short_id = pid.replace("pair_", "")
        draw.text((6, y + 6), short_id, fill=(240, 240, 240))
        draw.text((6, y + 24), f"s:{int(sp['source_bbox_xyxy'][2]-sp['source_bbox_xyxy'][0])} t:{int(sp['target_bbox_xyxy'][2]-sp['target_bbox_xyxy'][0])}", fill=(170, 175, 185))

        imgs_row = [
            (ref_roi_dir / f"{pid}_src_{mode}.png", "Src"),
            (ref_roi_dir / f"{pid}_gt_{mode}.png", "GT"),
        ]
        for acode, arecs in arm_list:
            rec = arecs.get(pid)
            if rec:
                rois = (rec.get("face") or {}).get("roi_paths") or {}
                p_str = rois.get(mode) or rois.get("aligned256") or rois.get("fixedbox")
                w_val = (rec.get("face") or {}).get("w600k")
                lbl = f"w={w_val:.3f}" if w_val is not None else "NO_DET"
                imgs_row.append((Path(p_str) if p_str else None, lbl))
            else:
                imgs_row.append((None, "N/A"))

        for ci, (ip, lbl) in enumerate(imgs_row):
            x = 120 + pad + ci * (cell_px + pad)
            if ip and ip.is_file():
                im = Image.open(ip).convert("RGB")
                im.thumbnail((cell_px, cell_px), Image.Resampling.LANCZOS)
                ox = x + (cell_px - im.width) // 2
                oy = y + (cell_px - im.height) // 2
                canvas.paste(im, (ox, oy))
            draw.text((x + 4, y + cell_px + 3), lbl, fill=(210, 220, 230))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=88)


def build_full_contact_sheet(exp_root: Path, title: str, specs: list[dict], arm_list: list[tuple[str, dict]], out_jpg: Path, cell_w: int = 160, cell_h: int = 220):
    """Build compact full-image JPEG contact sheet (Source | Pose | GT | arms...)."""
    cols = 3 + len(arm_list)
    rows = len(specs)
    if rows == 0 or len(arm_list) == 0:
        return
    hdr_h = 34
    label_h = 22
    pad = 4
    w = cols * (cell_w + pad) + pad + 110
    h = hdr_h + rows * (cell_h + label_h + pad) + pad
    canvas = Image.new("RGB", (w, h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(235, 240, 245))
    col_names = ["Source", "Target Pose", "Target GT"] + [a[0] for a in arm_list]
    for ci, cn in enumerate(col_names):
        x = 110 + pad + ci * (cell_w + pad)
        draw.text((x + 4, 14), cn[:20], fill=(160, 210, 255))

    ref_dir = exp_root / "output/参考整图"
    for ri, sp in enumerate(specs):
        pid = sp["pair_id"]
        y = hdr_h + pad + ri * (cell_h + label_h + pad)
        draw.text((6, y + 6), pid.replace("pair_", ""), fill=(240, 240, 240))
        imgs_row = [
            (ref_dir / f"{pid}_src.jpg", "Src"),
            (ref_dir / f"{pid}_skel.jpg", "Pose"),
            (ref_dir / f"{pid}_gt.jpg", "GT"),
        ]
        for acode, arecs in arm_list:
            rec = arecs.get(pid)
            if rec:
                p_str = rec.get("final_image_path") or rec.get("final_image")
                w_val = (rec.get("face") or {}).get("w600k")
                lbl = f"w={w_val:.3f}" if w_val is not None else "NO_DET"
                imgs_row.append((Path(p_str) if p_str else None, lbl))
            else:
                imgs_row.append((None, "N/A"))
        for ci, (ip, lbl) in enumerate(imgs_row):
            x = 110 + pad + ci * (cell_w + pad)
            if ip and ip.is_file():
                im = Image.open(ip).convert("RGB")
                im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
                ox = x + (cell_w - im.width) // 2
                oy = y + (cell_h - im.height) // 2
                canvas.paste(im, (ox, oy))
            draw.text((x + 4, y + cell_h + 2), lbl, fill=(210, 220, 230))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SERVER_EXP_ROOT)
    args = ap.parse_args()
    exp_root = args.out
    report_dir = exp_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    samples_doc = json.loads((exp_root / "data/samples.json").read_text(encoding="utf8"))
    specs = samples_doc["val_16"]
    pilot8_specs = [sp for sp in specs if sp["pair_id"] in PILOT8_IDS]
    copy_ref_full_thumbs(exp_root, specs)

    # Load all arms (seed 42 + stability seeds 43/44 if present)
    all_arm_defs = GROUP_A_ARMS + GROUP_B_ARMS + GROUP_C_ARMS
    arm_data = {}
    arm_pose = {}
    for a in all_arm_defs:
        recs, pose = load_arm_records(exp_root, a["folder"])
        arm_data[a["code"]] = recs
        arm_pose[a["code"]] = pose

    # Discover any seed43 / seed44 folders
    seed_arms = {}
    for d in sorted((exp_root / "output").iterdir()):
        if d.is_dir() and ("_seed43" in d.name or "_seed44" in d.name):
            recs, pose = load_arm_records(exp_root, d.name)
            if recs:
                seed_arms[d.name] = {"recs": recs, "pose": pose}

    a0_recs = arm_data["A0"]

    # --- Compute summary.json and 逐样本评分.csv ---
    summary = {
        "experiment": "原生Qwen原图分辨率人脸参考与局部重绘消融-20261222",
        "pilot8_summary": {},
        "val16_summary": {},
        "swap_id_causal_shift": {},
        "multiseed_summary": {},
    }
    for a in all_arm_defs:
        c = a["code"]
        if arm_data[c]:
            summary["pilot8_summary"][c] = summarize_arm(pilot8_specs, arm_data[c], arm_pose[c], a0_recs)
            summary["val16_summary"][c] = summarize_arm(specs, arm_data[c], arm_pose[c], a0_recs)

    for sname, sbundle in seed_arms.items():
        summary["multiseed_summary"][sname] = {
            "pilot8": summarize_arm(pilot8_specs, sbundle["recs"], sbundle["pose"], a0_recs),
            "val16": summarize_arm(specs, sbundle["recs"], sbundle["pose"], a0_recs),
        }

    # Swap-ID causal shifts (A5 vs A6, C1 vs C2)
    for tag, corr_code, swap_code in (("GroupA_A5_vs_A6", "A5", "A6"), ("GroupC_C1_vs_C2", "C1", "C2")):
        rows_sw = []
        for sp in specs:
            pid = sp["pair_id"]
            rc, rs = arm_data[corr_code].get(pid), arm_data[swap_code].get(pid)
            if rc and rs:
                dw = compute_swap_delta(rc.get("face"), rs.get("face"), "w600k")
                dg = compute_swap_delta(rc.get("face"), rs.get("face"), "glint")
                rows_sw.append({"pair_id": pid, "delta_w600k": dw, "delta_glint": dg})
        valid_w = [r["delta_w600k"] for r in rows_sw if r["delta_w600k"] is not None]
        valid_g = [r["delta_glint"] for r in rows_sw if r["delta_glint"] is not None]
        summary["swap_id_causal_shift"][tag] = {
            "n": len(rows_sw),
            "mean_delta_w600k": round(float(mean(valid_w)), 5) if valid_w else None,
            "mean_delta_glint": round(float(mean(valid_g)), 5) if valid_g else None,
            "per_pair": rows_sw,
        }

    v2_audit_p = exp_root / "output/metrics/v2_native_residual_audit.json"
    if v2_audit_p.is_file():
        summary["v2_native_residual_audit"] = json.loads(v2_audit_p.read_text(encoding="utf8")).get("layer_summary")

    write_json(report_dir / "summary.json", summary)

    # Write 逐样本评分.csv
    csv_fields = [
        "pair_id", "is_pilot8", "arm_code", "seed", "assigned", "detected_count",
        "w600k", "glint", "w600k_vs_donor", "glint_vs_donor", "nme", "center_err_norm",
        "face_w_px", "face_h_px", "lap256", "lap_raw", "body17", "hands42", "head5", "people",
        "outside_face_l1", "inside_face_l1", "total_sec", "peak_vram_gib", "final_sha256",
    ]
    with (report_dir / "逐样本评分.csv").open("w", encoding="utf8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=csv_fields)
        wtr.writeheader()
        for a in all_arm_defs:
            c = a["code"]
            for sp in specs:
                pid = sp["pair_id"]
                r = arm_data[c].get(pid)
                if not r:
                    continue
                fe = r.get("face") or {}
                pr = arm_pose[c].get(pid) or {}
                nf = r.get("nonface_vs_a0") or {}
                res = r.get("resources") or {}
                wtr.writerow({
                    "pair_id": pid, "is_pilot8": int(pid in PILOT8_IDS), "arm_code": c, "seed": r.get("seed", 42),
                    "assigned": int(bool(fe.get("assigned"))), "detected_count": fe.get("detected_count"),
                    "w600k": fe.get("w600k"), "glint": fe.get("glint"),
                    "w600k_vs_donor": fe.get("w600k_vs_donor"), "glint_vs_donor": fe.get("glint_vs_donor"),
                    "nme": fe.get("nme"), "center_err_norm": fe.get("center_err_norm"),
                    "face_w_px": fe.get("face_w_px"), "face_h_px": fe.get("face_h_px"),
                    "lap256": (fe.get("sharpness_std256") or {}).get("laplacian_var"),
                    "lap_raw": (fe.get("sharpness_raw_roi") or {}).get("laplacian_var"),
                    "body17": pr.get("body17"), "hands42": pr.get("hands42"), "head5": pr.get("head5"), "people": pr.get("people"),
                    "outside_face_l1": nf.get("outside_face_l1"), "inside_face_l1": nf.get("inside_face_l1"),
                    "total_sec": res.get("total_sec") or res.get("denoise_and_decode_sec"),
                    "peak_vram_gib": res.get("peak_allocated_gib"),
                    "final_sha256": r.get("final_sha256"),
                })
        for sname, sbundle in seed_arms.items():
            for sp in specs:
                pid = sp["pair_id"]
                r = sbundle["recs"].get(pid)
                if not r:
                    continue
                fe = r.get("face") or {}
                pr = sbundle["pose"].get(pid) or {}
                nf = r.get("nonface_vs_a0") or {}
                res = r.get("resources") or {}
                wtr.writerow({
                    "pair_id": pid, "is_pilot8": int(pid in PILOT8_IDS), "arm_code": sname, "seed": r.get("seed"),
                    "assigned": int(bool(fe.get("assigned"))), "detected_count": fe.get("detected_count"),
                    "w600k": fe.get("w600k"), "glint": fe.get("glint"),
                    "w600k_vs_donor": fe.get("w600k_vs_donor"), "glint_vs_donor": fe.get("glint_vs_donor"),
                    "nme": fe.get("nme"), "center_err_norm": fe.get("center_err_norm"),
                    "face_w_px": fe.get("face_w_px"), "face_h_px": fe.get("face_h_px"),
                    "lap256": (fe.get("sharpness_std256") or {}).get("laplacian_var"),
                    "lap_raw": (fe.get("sharpness_raw_roi") or {}).get("laplacian_var"),
                    "body17": pr.get("body17"), "hands42": pr.get("hands42"), "head5": pr.get("head5"), "people": pr.get("people"),
                    "outside_face_l1": nf.get("outside_face_l1"), "inside_face_l1": nf.get("inside_face_l1"),
                    "total_sec": res.get("total_sec") or res.get("denoise_and_decode_sec"),
                    "peak_vram_gib": res.get("peak_allocated_gib"),
                    "final_sha256": r.get("final_sha256"),
                })

    ref_roi_dir = exp_root / "output/人脸ROI/参考真值"

    def ref_pair_cells(sp: dict) -> str:
        pid = sp["pair_id"]
        sfw = int(round(sp["source_bbox_xyxy"][2] - sp["source_bbox_xyxy"][0]))
        tfw = int(round(sp["target_bbox_xyxy"][2] - sp["target_bbox_xyxy"][0]))
        tags = "".join(f"<span class='tag'>{html.escape(t)}</span>" for t in sp["tags"])
        note = f"<div class='warn'>{html.escape(sp.get('pilot8_note',''))}</div>" if sp.get("pilot8_note") else ""
        src_full = f"../output/参考整图/{pid}_src.jpg"
        gt_full = f"../output/参考整图/{pid}_gt.jpg"
        s_raw = f"../output/人脸ROI/参考真值/{pid}_src_raw.png"
        s_256 = f"../output/人脸ROI/参考真值/{pid}_src_aligned256.png"
        s_112 = f"../output/人脸ROI/参考真值/{pid}_src_aligned112.png"
        g_raw = f"../output/人脸ROI/参考真值/{pid}_gt_raw.png"
        g_256 = f"../output/人脸ROI/参考真值/{pid}_gt_aligned256.png"
        g_112 = f"../output/人脸ROI/参考真值/{pid}_gt_aligned112.png"
        return (
            f"<td class='sticky-0'><b>{pid}</b><br>"
            f"<div class='meta'>源 {sp['source_rgb']['hw'][1]}×{sp['source_rgb']['hw'][0]} (脸宽 {sfw}px)<br>"
            f"目 {sp['target_rgb']['hw'][1]}×{sp['target_rgb']['hw'][0]} (脸宽 {tfw}px)</div>{note}<div>{tags}</div></td>"
            f"<td class='sticky-1'><img class='roi-img' src='{s_256}' data-raw='{s_raw}' data-aligned256='{s_256}' "
            f"data-aligned112='{s_112}' data-fixedbox='{s_raw}' onclick=\"openLB('{src_full}','{pid} Source 原图')\" />"
            f"<div class='meta'><b>Source 原脸</b> ({sfw}px)</div></td>"
            f"<td class='sticky-2'><img class='roi-img' src='{g_256}' data-raw='{g_raw}' data-aligned256='{g_256}' "
            f"data-aligned112='{g_112}' data-fixedbox='{g_raw}' onclick=\"openLB('{gt_full}','{pid} Target GT')\" />"
            f"<div class='meta'><b>Target GT</b> ({tfw}px)</div></td>"
        )

    # =========================================================================
    # HTML 01: 高清人脸参考对照 (Group A)
    # =========================================================================
    a_rows_html = []
    for sp in specs:
        pid = sp["pair_id"]
        is_p8 = "1" if pid in PILOT8_IDS else "0"
        cells = [ref_pair_cells(sp)]
        for a in GROUP_A_ARMS:
            cells.append(make_roi_cell(exp_root, arm_data[a["code"]].get(pid), arm_pose[a["code"]].get(pid), a0_recs.get(pid), a["label"]))
        a_rows_html.append(f"<tr data-pilot8='{is_p8}'>" + "".join(cells) + "</tr>")

    # Multi-seed stability summary table for HTML 01
    ms_tbl = ""
    if seed_arms:
        ms_rows = []
        for base_code in ("A0", "A4", "A5"):
            if arm_data.get(base_code):
                s42 = summary["pilot8_summary"].get(base_code, {})
                ms_rows.append(
                    f"<tr><td>{base_code}</td><td>42</td><td>{s42.get('n_samples',0)}</td>"
                    f"<td>{s42.get('w600k_mean','—')}</td><td>{s42.get('glint_mean','—')}</td>"
                    f"<td>{s42.get('lap256_mean','—')}</td><td>{s42.get('body17_mean','—')}</td>"
                    f"<td>{s42.get('hands42_mean','—')}</td><td>{s42.get('single_person_rate','—')}</td></tr>"
                )
            for sname, sbundle in sorted(seed_arms.items()):
                if sname.startswith(f"{base_code}_"):
                    sd_tag = "43" if "_seed43" in sname else ("44" if "_seed44" in sname else "?")
                    sp8 = summary["multiseed_summary"][sname]["pilot8"]
                    ms_rows.append(
                        f"<tr><td>{base_code}</td><td>{sd_tag}</td><td>{sp8.get('n_samples',0)}</td>"
                        f"<td>{sp8.get('w600k_mean','—')}</td><td>{sp8.get('glint_mean','—')}</td>"
                        f"<td>{sp8.get('lap256_mean','—')}</td><td>{sp8.get('body17_mean','—')}</td>"
                        f"<td>{sp8.get('hands42_mean','—')}</td><td>{sp8.get('single_person_rate','—')}</td></tr>"
                    )
        if ms_rows:
            ms_tbl = (
                "<h2 style='margin-top:24px;'>多 Seed 稳定性汇总（pilot8: Seed 42 / 43 / 44）</h2>"
                "<table class='summary-table'><thead><tr><th>组别</th><th>Seed</th><th>样本数</th>"
                "<th>w600k ↑</th><th>GlintR100 ↑</th><th>Lap256 ↑</th><th>Body17 ↑</th>"
                "<th>Hands42 ↑</th><th>单人率 ↑</th></tr></thead>"
                f"<tbody>{''.join(ms_rows)}</tbody></table>"
            )

    a_hdrs = "".join(f"<th>{html.escape(a['label'])}</th>" for a in GROUP_A_ARMS)
    html_01 = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>01 · 高清人脸参考增强对照 (Group A)</title><style>{COMMON_CSS}</style></head><body>
<h1>01 · 第一组实验：原生 Qwen-Image-2.1 原图分辨率高清人脸参考对照 (A0–A6)</h1>
<div class="sub">严格零 Adapter / 零 LoRA / 原图分辨率 (native_pad 32 对齐) / 40 步 ODE / seed=42（含 A0/A4/A5 多 Seed 43/44 稳定性复查）。点击任意人脸查看完整原尺寸生成图。</div>
<div class="bar">
  <label>样本集:</label>
  <select onchange="filterSet(this.value)"><option value="all">全部 val_16 (16对)</option><option value="pilot8" selected>先导 pilot8 (8对)</option><option value="rest8">扩展 rest8 (8对)</option></select>
  <label>ROI 裁剪:</label>
  <select onchange="switchRoiMode(this.value)"><option value="aligned256">高清五点对齐 256×256</option><option value="raw">原始像素无缩放 ROI</option><option value="fixedbox">固定目标框裁剪</option><option value="aligned112">标准 112×112</option></select>
  <label>显示尺寸:</label>
  <select onchange="setRoiSize(this.value)"><option value="160">160px</option><option value="224" selected>224px</option><option value="320">320px</option><option value="420">420px</option></select>
  <label><input type="checkbox" checked onchange="toggleScores(this)"> 显示自动指标</label>
</div>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本</th><th class="sticky-1">Source 原脸</th><th class="sticky-2">Target GT</th>{a_hdrs}</tr></thead>
<tbody>{''.join(a_rows_html)}</tbody></table></div>
{ms_tbl}
{LIGHTBOX_JS}
<script>filterSet('pilot8');</script>
</body></html>"""
    (report_dir / "01_高清人脸参考对照.html").write_text(html_01, encoding="utf8")

    # =========================================================================
    # HTML 02: 局部重绘人脸对照 + 面板五（局部重绘过程） (Group B)
    # =========================================================================
    b_rows_html = []
    proc_blocks = []
    for sp in specs:
        pid = sp["pair_id"]
        is_p8 = "1" if pid in PILOT8_IDS else "0"
        cells = [ref_pair_cells(sp)]
        for a in GROUP_B_ARMS:
            cells.append(make_roi_cell(exp_root, arm_data[a["code"]].get(pid), arm_pose[a["code"]].get(pid), a0_recs.get(pid), a["label"]))
        b_rows_html.append(f"<tr data-pilot8='{is_p8}'>" + "".join(cells) + "</tr>")

        # Process strip for B3 (or B4 / B3n / B2 if present)
        for pcode in ("B3", "B4", "B3n", "B2", "B5"):
            rec = arm_data[pcode].get(pid)
            if not rec:
                continue
            afolder = GROUP_B_BY_CODE[pcode]["folder"]
            pdir = f"../output/{afolder}/process"
            final_roi = rel_from_report(exp_root, ((rec.get("face") or {}).get("roi_paths") or {}).get("aligned256"))
            ctx = rec.get("local_context") or {}
            steps_imgs = [
                ("原图裁剪 crop_raw", f"{pdir}/{pid}_crop_raw.png"),
                (f"工作画布 {ctx.get('work_size',768)}", f"{pdir}/{pid}_crop_768.png"),
                (f"重绘Mask (避手{ctx.get('hand_excluded_px',0)}px)", f"{pdir}/{pid}_mask_768.png"),
                ("羽化融合 Alpha", f"{pdir}/{pid}_blend_alpha_768.png"),
                ("局部重绘原图 (768)", f"{pdir}/{pid}_local_gen_768.png"),
                ("融合后局部", f"{pdir}/{pid}_blended_crop.png"),
                ("最终原图 ROI", final_roi),
            ]
            imgs_td = "".join(
                f"<td><img class='proc-img' src='{u}' onclick=\"openLB('{u}','{pid} {pcode} {lbl}')\" /><div class='meta'>{lbl}</div></td>"
                for lbl, u in steps_imgs if u
            )
            proc_blocks.append(f"<tr data-pilot8='{is_p8}'><td class='sticky-0'><b>{pid}</b><br><span class='tag'>{pcode}</span><div class='meta'>放大 {ctx.get('upscale_factor','—')}×<br>块外最大差 {(rec.get('blend_stats') or {}).get('outside_blend_mask_max_diff','—')}</div></td>{imgs_td}</tr>")

    b_hdrs = "".join(f"<th>{html.escape(a['label'])}</th>" for a in GROUP_B_ARMS)
    html_02 = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>02 · 局部重绘人脸对照与过程面板 (Group B)</title><style>{COMMON_CSS}</style></head><body>
<h1>02 · 第二组实验：目标人脸局部高清重绘对照 + 过程拆解 (B0–B5 + B3n)</h1>
<div class="sub">采用官方 <b>Qwen-Image-2.1-Fun-Controlnet-Union</b>（129 通道原生掩码重绘 + 可选 Source Face / 局部骨架）及纯原生 Qwen 局部编辑对照 (B3n)，避开 SDPose 手部遮挡区，在最终融合后的原图尺寸上评价。</div>
<div class="bar">
  <label>样本集:</label>
  <select onchange="filterSet(this.value)"><option value="all">全部 val_16</option><option value="pilot8" selected>先导 pilot8</option><option value="rest8">扩展 rest8</option></select>
  <label>ROI 裁剪:</label>
  <select onchange="switchRoiMode(this.value)"><option value="aligned256">高清五点对齐 256×256</option><option value="raw">原始像素 ROI</option><option value="fixedbox">固定目标框</option><option value="aligned112">标准 112</option></select>
  <label>显示尺寸:</label>
  <select onchange="setRoiSize(this.value)"><option value="160">160px</option><option value="224" selected>224px</option><option value="320">320px</option></select>
  <label><input type="checkbox" checked onchange="toggleScores(this)"> 显示自动指标</label>
</div>
<h2>面板一：局部重绘人脸 ROI 对照</h2>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本</th><th class="sticky-1">Source</th><th class="sticky-2">Target GT</th>{b_hdrs}</tr></thead>
<tbody>{''.join(b_rows_html)}</tbody></table></div>
<h2 style="margin-top:26px;">面板五：局部重绘全过程拆解（裁剪 → 放大 → 避手 Mask → 羽化 Alpha → 重绘 → 融合 → 最终 ROI）</h2>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本/组别</th><th>原图裁剪</th><th>768 工作画布</th><th>避手重绘 Mask</th><th>羽化 Alpha</th><th>局部重绘原图</th><th>融合后局部</th><th>最终原图 ROI</th></tr></thead>
<tbody>{''.join(proc_blocks)}</tbody></table></div>
{LIGHTBOX_JS}
<script>filterSet('pilot8');</script>
</body></html>"""
    (report_dir / "02_局部重绘人脸对照.html").write_text(html_02, encoding="utf8")

    # =========================================================================
    # HTML 03: 完整图片对照 (Panel 2)
    # =========================================================================
    full_arms = [a for a in all_arm_defs if arm_data[a["code"]]]
    f_rows = []
    for sp in specs:
        pid = sp["pair_id"]
        is_p8 = "1" if pid in PILOT8_IDS else "0"
        row_tds = [
            f"<td class='sticky-0'><b>{pid}</b><div class='meta'>{html.escape(sp.get('pilot8_note',''))}</div></td>",
            f"<td><img class='full-img' src='../output/参考整图/{pid}_src.jpg' onclick=\"openLB('../output/参考整图/{pid}_src.jpg','{pid} Source')\" /><div class='meta'>Source 原图</div></td>",
            f"<td><img class='full-img' src='../output/参考整图/{pid}_skel.jpg' onclick=\"openLB('../output/参考整图/{pid}_skel.jpg','{pid} Target Skeleton')\" /><div class='meta'>Target SDPose</div></td>",
            f"<td><img class='full-img' src='../output/参考整图/{pid}_gt.jpg' onclick=\"openLB('../output/参考整图/{pid}_gt.jpg','{pid} Target GT')\" /><div class='meta'>Target GT</div></td>",
        ]
        for a in full_arms:
            rec = arm_data[a["code"]].get(pid)
            pr = arm_pose[a["code"]].get(pid) or {}
            if rec and rec.get("final_image_path"):
                rel = rel_from_report(exp_root, rec["final_image_path"])
                row_tds.append(
                    f"<td><img class='full-img' src='{rel}' onclick=\"openLB('{rel}','{pid} {a['code']}')\" />"
                    f"<div class='meta score-box'><b>{a['code']}</b> | w={fmt_num((rec.get('face') or {}).get('w600k'),3)} "
                    f"B17={fmt_num(pr.get('body17'),3)} H42={fmt_num(pr.get('hands42'),3)} 人={pr.get('people','—')}</div></td>"
                )
            else:
                row_tds.append("<td><div class='meta'>—</div></td>")
        f_rows.append(f"<tr data-pilot8='{is_p8}'>" + "".join(row_tds) + "</tr>")

    f_hdrs = "".join(f"<th>{html.escape(a['code'])}</th>" for a in full_arms)
    html_03 = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>03 · 完整图片对照 (姿态/手部/背景/分身/边界)</title><style>{COMMON_CSS}</style></head><body>
<h1>03 · 完整图片对照（全原图分辨率）</h1>
<div class="sub">重点检查整体动作、头部朝向、手部结构与遮挡、服装与背景、重复人物/分身、以及局部重绘融合边界。点击图片看原始像素。</div>
<div class="bar">
  <label>样本集:</label>
  <select onchange="filterSet(this.value)"><option value="all">全部 val_16</option><option value="pilot8" selected>先导 pilot8</option><option value="rest8">扩展 rest8</option></select>
  <label>整图宽度:</label>
  <select onchange="setFullSize(this.value)"><option value="180">180px</option><option value="240" selected>240px</option><option value="340">340px</option></select>
  <label><input type="checkbox" checked onchange="toggleScores(this)"> 显示自动指标</label>
</div>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本</th><th>Source</th><th>Target 骨架</th><th>Target GT</th>{f_hdrs}</tr></thead>
<tbody>{''.join(f_rows)}</tbody></table></div>
{LIGHTBOX_JS}
<script>filterSet('pilot8');</script>
</body></html>"""
    (report_dir / "03_完整图片对照.html").write_text(html_03, encoding="utf8")

    # =========================================================================
    # HTML 04: 随机盲评 (Panel 3) + 盲评答案.csv
    # =========================================================================
    rng = random.Random(20261222)
    cand_pool = [c for c in ("A0", "A2", "A3", "A4", "A5", "B2", "B3", "B4", "B3n", "B5") if arm_data[c]]
    blind_rows = []
    answer_rows = []
    for sp in specs:
        pid = sp["pair_id"]
        avail = [c for c in cand_pool if pid in arm_data[c]]
        if len(avail) < 2:
            continue
        shuffled = list(avail)
        rng.shuffle(shuffled)
        is_p8 = "1" if pid in PILOT8_IDS else "0"
        tds = [ref_pair_cells(sp)]
        for idx_c, code in enumerate(shuffled, 1):
            label_blind = f"候选 {idx_c}"
            rec = arm_data[code][pid]
            rois = (rec.get("face") or {}).get("roi_paths") or {}
            r256 = rel_from_report(exp_root, rois.get("aligned256"))
            rraw = rel_from_report(exp_root, rois.get("raw"))
            rfix = rel_from_report(exp_root, rois.get("fixedbox"))
            full_rel = rel_from_report(exp_root, rec.get("final_image_path"))
            tds.append(
                f"<td><img class='roi-img' src='{r256}' data-raw='{rraw}' data-aligned256='{r256}' data-fixedbox='{rfix}' "
                f"onclick=\"openLB('{full_rel}','{pid} {label_blind}')\" /><div class='meta'><b>{label_blind}</b></div></td>"
            )
            answer_rows.append({"pair_id": pid, "blind_slot": label_blind, "true_arm": code, "w600k": (rec.get("face") or {}).get("w600k")})
        vote_opts = "".join(f"<option value='C{i}'>候选 {i}</option>" for i in range(1, len(shuffled) + 1))
        vote_opts += "<option value='tie'>平局</option><option value='none'>全部不满意</option><option value='unsure'>无法判断</option>"
        tds.append(
            f"<td style='text-align:left;min-width:210px;font-size:12px;'>"
            f"1.最像本人: <select data-q='id' data-pid='{pid}'><option value=''>—</option>{vote_opts}</select><br>"
            f"2.五官自然: <select data-q='detail' data-pid='{pid}'><option value=''>—</option>{vote_opts}</select><br>"
            f"3.姿态表情: <select data-q='pose' data-pid='{pid}'><option value=''>—</option>{vote_opts}</select><br>"
            f"4.最终交付: <select data-q='deliver' data-pid='{pid}'><option value=''>—</option>{vote_opts}</select>"
            f"</td>"
        )
        blind_rows.append(f"<tr data-pilot8='{is_p8}'>" + "".join(tds) + "</tr>")

    with (report_dir / "盲评答案.csv").open("w", encoding="utf8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=["pair_id", "blind_slot", "true_arm", "w600k"])
        wtr.writeheader()
        wtr.writerows(answer_rows)

    max_cands = max((len([c for c in cand_pool if sp["pair_id"] in arm_data[c]]) for sp in specs), default=0)
    b_cand_hdrs = "".join(f"<th>候选 {i}</th>" for i in range(1, max_cands + 1))
    html_04 = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>04 · 随机人脸 ROI 盲评</title><style>{COMMON_CSS}</style></head><body>
<h1>04 · 面板三：随机人脸 ROI 盲评（隐藏方法名与自动指标）</h1>
<div class="sub">每行独立随机打乱候选次序（固定种子 20261222），答案存于 <code>report/盲评答案.csv</code>。评审人可在右侧选择后一键导出 CSV。</div>
<div class="bar">
  <label>样本集:</label>
  <select onchange="filterSet(this.value)"><option value="all">全部 val_16</option><option value="pilot8" selected>先导 pilot8</option><option value="rest8">扩展 rest8</option></select>
  <label>ROI 裁剪:</label>
  <select onchange="switchRoiMode(this.value)"><option value="aligned256">高清对齐 256</option><option value="raw">原始像素 ROI</option><option value="fixedbox">固定目标框</option></select>
  <label>尺寸:</label>
  <select onchange="setRoiSize(this.value)"><option value="180">180px</option><option value="224" selected>224px</option><option value="300">300px</option></select>
  <button onclick="exportBlindCSV()">导出人工盲评 CSV</button>
</div>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本</th><th class="sticky-1">Source</th><th class="sticky-2">Target GT</th>{b_cand_hdrs}<th>人工盲评投票</th></tr></thead>
<tbody>{''.join(blind_rows)}</tbody></table></div>
{LIGHTBOX_JS}
<script>
filterSet('pilot8');
function exportBlindCSV() {{
  const rows = [['pair_id','q1_id','q2_detail','q3_pose','q4_deliver']];
  const byPid = {{}};
  document.querySelectorAll('select[data-pid]').forEach(s => {{
    byPid[s.dataset.pid] = byPid[s.dataset.pid] || {{}};
    byPid[s.dataset.pid][s.dataset.q] = s.value;
  }});
  Object.keys(byPid).forEach(pid => {{
    const d = byPid[pid];
    rows.push([pid, d.id||'', d.detail||'', d.pose||'', d.deliver||'']);
  }});
  const blob = new Blob([rows.map(r => r.join(',')).join('\\n')], {{type:'text/csv;charset=utf-8;'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = '人工盲评记录.csv'; a.click();
}}
</script>
</body></html>"""
    (report_dir / "04_随机盲评.html").write_text(html_04, encoding="utf8")

    # =========================================================================
    # HTML 05: 正确与错误身份对照 (Panel 4: A5 vs A6 AND C1 vs C2 vs C3)
    # =========================================================================
    heat_dir = exp_root / "output/人脸ROI/身份差热图"
    sw_rows_a = []
    sw_rows_c = []
    for sp in specs:
        pid = sp["pair_id"]
        did = sp["donor_id"]
        is_p8 = "1" if pid in PILOT8_IDS else "0"
        s256 = f"../output/人脸ROI/参考真值/{pid}_src_aligned256.png"
        d256 = f"../output/人脸ROI/参考真值/{did}_src_aligned256.png"

        # Group A: A5 vs A6
        r_a5, r_a6 = arm_data["A5"].get(pid), arm_data["A6"].get(pid)
        if r_a5 or r_a6:
            p5 = ((r_a5 or {}).get("face") or {}).get("roi_paths", {}).get("aligned256")
            p6 = ((r_a6 or {}).get("face") or {}).get("roi_paths", {}).get("aligned256")
            hp = make_diff_heatmap(p5, p6, heat_dir / f"{pid}__A5_vs_A6.png")
            dw = compute_swap_delta((r_a5 or {}).get("face"), (r_a6 or {}).get("face"), "w600k")
            dg = compute_swap_delta((r_a5 or {}).get("face"), (r_a6 or {}).get("face"), "glint")
            fe5, fe6 = (r_a5 or {}).get("face") or {}, (r_a6 or {}).get("face") or {}
            sw_rows_a.append(
                f"<tr data-pilot8='{is_p8}'>"
                f"<td class='sticky-0'><b>{pid}</b><div class='meta'>Donor: {did}<br>"
                f"<b>ΔS_w600k = {fmt_num(dw)}</b><br><b>ΔS_Glint = {fmt_num(dg)}</b></div></td>"
                f"<td><img class='roi-img' src='{s256}' /><div class='meta'>Source 本人</div></td>"
                f"<td><img class='roi-img' src='{d256}' /><div class='meta'>Donor 他人</div></td>"
                f"{make_roi_cell(exp_root, a0_recs.get(pid), arm_pose['A0'].get(pid), a0_recs.get(pid), 'A0 无第三图')}"
                f"<td><img class='roi-img' src='{rel_from_report(exp_root, p5)}' /><div class='meta score-box'><b>A5 正确人脸</b><br>对本人 w={fmt_num(fe5.get('w600k'))} g={fmt_num(fe5.get('glint'))}<br>对他人 w={fmt_num(fe5.get('w600k_vs_donor'))} g={fmt_num(fe5.get('glint_vs_donor'))}</div></td>"
                f"<td><img class='roi-img' src='{rel_from_report(exp_root, p6)}' /><div class='meta score-box'><b>A6 他人人脸</b><br>对本人 w={fmt_num(fe6.get('w600k'))} g={fmt_num(fe6.get('glint'))}<br>对他人 w={fmt_num(fe6.get('w600k_vs_donor'))} g={fmt_num(fe6.get('glint_vs_donor'))}</div></td>"
                f"<td><img class='roi-img' src='{rel_from_report(exp_root, hp)}' /><div class='meta'>|A5 - A6| ×4 差值热图</div></td></tr>"
            )

        # Group C: C1 vs C2 vs C3
        r_c1, r_c2, r_c3 = arm_data["C1"].get(pid), arm_data["C2"].get(pid), arm_data["C3"].get(pid)
        if r_c1 or r_c2:
            pc1 = ((r_c1 or {}).get("face") or {}).get("roi_paths", {}).get("aligned256")
            pc2 = ((r_c2 or {}).get("face") or {}).get("roi_paths", {}).get("aligned256")
            hpc = make_diff_heatmap(pc1, pc2, heat_dir / f"{pid}__C1_vs_C2.png")
            dw_c = compute_swap_delta((r_c1 or {}).get("face"), (r_c2 or {}).get("face"), "w600k")
            dg_c = compute_swap_delta((r_c1 or {}).get("face"), (r_c2 or {}).get("face"), "glint")
            fc1, fc2, fc3 = (r_c1 or {}).get("face") or {}, (r_c2 or {}).get("face") or {}, (r_c3 or {}).get("face") or {}
            sw_rows_c.append(
                f"<tr data-pilot8='{is_p8}'>"
                f"<td class='sticky-0'><b>{pid}</b><div class='meta'>Donor: {did}<br>"
                f"<b>ΔS_w600k = {fmt_num(dw_c)}</b><br><b>ΔS_Glint = {fmt_num(dg_c)}</b></div></td>"
                f"<td><img class='roi-img' src='{s256}' /><div class='meta'>Source 本人</div></td>"
                f"<td><img class='roi-img' src='{d256}' /><div class='meta'>Donor 他人</div></td>"
                f"<td><img class='roi-img' src='{rel_from_report(exp_root, pc1)}' /><div class='meta score-box'><b>C1 V2正确ID</b><br>对本人 w={fmt_num(fc1.get('w600k'))} g={fmt_num(fc1.get('glint'))}<br>对他人 w={fmt_num(fc1.get('w600k_vs_donor'))}</div></td>"
                f"<td><img class='roi-img' src='{rel_from_report(exp_root, pc2)}' /><div class='meta score-box'><b>C2 V2他人ID</b><br>对本人 w={fmt_num(fc2.get('w600k'))} g={fmt_num(fc2.get('glint'))}<br>对他人 w={fmt_num(fc2.get('w600k_vs_donor'))}</div></td>"
                f"<td><img class='roi-img' src='{rel_from_report(exp_root, ((r_c3 or {}).get('face') or {}).get('roi_paths', {}).get('aligned256'))}' /><div class='meta score-box'><b>C3 V2零ID</b><br>对本人 w={fmt_num(fc3.get('w600k'))} g={fmt_num(fc3.get('glint'))}</div></td>"
                f"<td><img class='roi-img' src='{rel_from_report(exp_root, hpc)}' /><div class='meta'>|C1 - C2| ×4 差值热图</div></td></tr>"
            )

    sw_a_stat = summary["swap_id_causal_shift"]["GroupA_A5_vs_A6"]
    sw_c_stat = summary["swap_id_causal_shift"]["GroupC_C1_vs_C2"]
    html_05 = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>05 · 正确身份与错误身份对照 (A5 vs A6 & C1 vs C2)</title><style>{COMMON_CSS}</style></head><body>
<h1>05 · 面板四：正确身份与错误身份因果对照（验证模型是否真正读取身份条件）</h1>
<div class="sub">因果偏移量定义：ΔS_ID = [S(G_swap, D) - S(G_swap, S)] - [S(G_correct, D) - S(G_correct, S)]（正值越大说明越明显向替换人物偏移）。<br>
<b>Group A（原生三图 A5 vs A6，n={sw_a_stat['n']}）</b>：均值 ΔS_w600k = <b>{fmt_num(sw_a_stat['mean_delta_w600k'])}</b>，ΔS_Glint = <b>{fmt_num(sw_a_stat['mean_delta_glint'])}</b><br>
<b>Group C（原图 V2 C1 vs C2，n={sw_c_stat['n']}）</b>：均值 ΔS_w600k = <b>{fmt_num(sw_c_stat['mean_delta_w600k'])}</b>，ΔS_Glint = <b>{fmt_num(sw_c_stat['mean_delta_glint'])}</b></div>
<div class="bar">
  <label>样本集:</label>
  <select onchange="filterSet(this.value)"><option value="all">全部</option><option value="pilot8" selected>先导 pilot8</option><option value="rest8">扩展 rest8</option></select>
  <label>尺寸:</label>
  <select onchange="setRoiSize(this.value)"><option value="180">180px</option><option value="224" selected>224px</option><option value="300">300px</option></select>
  <label><input type="checkbox" checked onchange="toggleScores(this)"> 显示分数</label>
</div>
<h2>一、原生 Qwen 第三张参考图身份敏感性（A5 正确人脸 vs A6 他人人脸）</h2>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本 / ΔS_ID</th><th>Source 本人</th><th>Donor 他人</th><th>A0 无第三图</th><th>A5 正确人脸 (512)</th><th>A6 他人人脸 (512)</th><th>|A5 - A6| 差值热图</th></tr></thead>
<tbody>{''.join(sw_rows_a)}</tbody></table></div>
<h2 style="margin-top:26px;">二、历史 V2 Adapter 在原图分辨率下的身份敏感性（C1 正确 ID vs C2 他人 ID vs C3 零 ID）</h2>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本 / ΔS_ID</th><th>Source 本人</th><th>Donor 他人</th><th>C1 V2 正确 ID</th><th>C2 V2 他人 ID</th><th>C3 V2 零 ID</th><th>|C1 - C2| 差值热图</th></tr></thead>
<tbody>{''.join(sw_rows_c)}</tbody></table></div>
{LIGHTBOX_JS}
<script>filterSet('pilot8');</script>
</body></html>"""
    (report_dir / "05_正确与错误身份对照.html").write_text(html_05, encoding="utf8")

    # =========================================================================
    # HTML 06: V2 原图分辨率诊断 (Group C)
    # =========================================================================
    c_rows_html = []
    for sp in specs:
        pid = sp["pair_id"]
        is_p8 = "1" if pid in PILOT8_IDS else "0"
        cells = [ref_pair_cells(sp)]
        for a in GROUP_C_ARMS:
            cells.append(make_roi_cell(exp_root, arm_data[a["code"]].get(pid), arm_pose[a["code"]].get(pid), a0_recs.get(pid), a["label"]))
        c_rows_html.append(f"<tr data-pilot8='{is_p8}'>" + "".join(cells) + "</tr>")

    v2_tbl = ""
    if v2_audit_p.is_file():
        v2a = json.loads(v2_audit_p.read_text(encoding="utf8"))["layer_summary"]
        tr_l = "".join(
            f"<tr><td>L{l}</td><td>{d['rms_correct_mean']}</td><td><b>{d['cos_correct_vs_donor_mean']}</b></td>"
            f"<td>{d['cos_correct_vs_zero_mean']}</td><td>{d['rel_l2_correct_vs_donor_mean']}</td></tr>"
            for l, d in v2a.items()
        )
        v2_tbl = (
            "<h2>V2 原图分辨率离线残差塌缩审计（val_16 全量均值）</h2>"
            "<table class='summary-table'><thead><tr><th>注入层</th><th>正确 ID 残差 RMS</th>"
            "<th>cos(正确 ID, 他人 ID)</th><th>cos(正确 ID, 零 ID)</th><th>相对 L2 差异</th></tr></thead>"
            f"<tbody>{tr_l}</tbody></table>"
        )

    c_hdrs = "".join(f"<th>{html.escape(a['label'])}</th>" for a in GROUP_C_ARMS)
    html_06 = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>06 · V2 原图分辨率复查诊断 (Group C)</title><style>{COMMON_CSS}</style></head><body>
<h1>06 · 第三组实验：历史 Face-ID Adapter V2 (sft4000) 原图分辨率复查诊断 (C0–C6)</h1>
<div class="sub">锁定历史权重 <code>update_04000.pt</code>（SHA256 <code>32b9abca...</code>，512 训练直接迁移至原图推理，存在分辨率分布变化，仅作诊断不代表高分重训上限）。</div>
{v2_tbl}
<div class="bar">
  <label>样本集:</label>
  <select onchange="filterSet(this.value)"><option value="all">全部</option><option value="pilot8" selected>先导 pilot8</option><option value="rest8">扩展 rest8</option></select>
  <label>ROI 裁剪:</label>
  <select onchange="switchRoiMode(this.value)"><option value="aligned256">高清对齐 256</option><option value="raw">原始像素 ROI</option><option value="fixedbox">固定目标框</option><option value="aligned112">标准 112</option></select>
  <label>尺寸:</label>
  <select onchange="setRoiSize(this.value)"><option value="180">180px</option><option value="224" selected>224px</option><option value="300">300px</option></select>
  <label><input type="checkbox" checked onchange="toggleScores(this)"> 显示自动指标</label>
</div>
<div class="tbl-wrap"><table><thead><tr><th class="sticky-0">样本</th><th class="sticky-1">Source</th><th class="sticky-2">Target GT</th>{c_hdrs}</tr></thead>
<tbody>{''.join(c_rows_html)}</tbody></table></div>
{LIGHTBOX_JS}
<script>filterSet('pilot8');</script>
</body></html>"""
    (report_dir / "06_V2原图分辨率诊断.html").write_text(html_06, encoding="utf8")

    # Build compact contact sheets for subagent visual inspection
    sheets_dir = exp_root / "output/visual_sheets"
    rest8_specs = [sp for sp in specs if sp["pair_id"] not in PILOT8_IDS]
    ga_present = [(a["code"], arm_data[a["code"]]) for a in GROUP_A_ARMS if arm_data[a["code"]]]
    gb_present = [(a["code"], arm_data[a["code"]]) for a in GROUP_B_ARMS if arm_data[a["code"]]]
    gc_present = [(a["code"], arm_data[a["code"]]) for a in GROUP_C_ARMS if arm_data[a["code"]]]
    if ga_present:
        build_contact_sheet(exp_root, "Group A Pilot8 (Aligned256)", pilot8_specs, ga_present, sheets_dir / "group_a_pilot8_a256.jpg", mode="aligned256")
        ga_rest = [(c, d) for c, d in ga_present if any(sp["pair_id"] in d for sp in rest8_specs)]
        if len(ga_rest) > 1:
            build_contact_sheet(exp_root, "Group A Rest8 (Aligned256)", rest8_specs, ga_rest, sheets_dir / "group_a_rest8_a256.jpg", mode="aligned256")
            build_full_contact_sheet(exp_root, "Group A Rest8 (Full Images)", rest8_specs, ga_rest, sheets_dir / "group_a_rest8_full.jpg")
    if gb_present and len(gb_present) > 1:
        build_contact_sheet(exp_root, "Group B Pilot8 (Aligned256)", pilot8_specs, gb_present, sheets_dir / "group_b_pilot8_a256.jpg", mode="aligned256")
        gb_rest = [(c, d) for c, d in gb_present if any(sp["pair_id"] in d for sp in rest8_specs)]
        if len(gb_rest) > 1:
            build_contact_sheet(exp_root, "Group B Rest8 (Aligned256)", rest8_specs, gb_rest, sheets_dir / "group_b_rest8_a256.jpg", mode="aligned256")
    if gc_present and len(gc_present) > 1:
        build_contact_sheet(exp_root, "Group C Pilot8 (Aligned256)", pilot8_specs, gc_present, sheets_dir / "group_c_pilot8_a256.jpg", mode="aligned256")
    if seed_arms:
        ms_cols = []
        for bc in ("A0", "A4", "A5"):
            if arm_data.get(bc):
                ms_cols.append((f"{bc}_s42", arm_data[bc]))
            for sd in (43, 44):
                for sname, sbundle in sorted(seed_arms.items()):
                    if sname.startswith(f"{bc}_") and f"_seed{sd}" in sname:
                        ms_cols.append((f"{bc}_s{sd}", sbundle["recs"]))
        if len(ms_cols) > 3:
            build_contact_sheet(exp_root, "Multi-Seed Stability Pilot8 (Aligned256)", pilot8_specs, ms_cols, sheets_dir / "multiseed_pilot8_a256.jpg", mode="aligned256")

    print(f"[REPORTS BUILT] 6 HTMLs + CSV + summary.json + visual sheets -> {report_dir}", flush=True)


if __name__ == "__main__":
    main()
