#!/usr/bin/env python3
"""Build self-contained local HTML error & comparison gallery for Dual-Person V3 Defect Benchmark.

Follows AGENTS.md §4.5 and Section 5 of docs/双人V3手脸异常模型下载与离线评测任务书_20261225.md:
- 4-column overview per case: Source A | Target GT B | Target Skeleton | Generated Candidate (with boxes/heatmap).
- Explicitly annotates whether each image participated in original generation vs this benchmark's scoring.
- Follows with original-pixel local hand/face crops, per-arm predictions, blind GT, Face ID cosines,
  and action recommendation (switch candidate / local inpaint / human review / pass; zero inpainting executed).
- Highlights Task_002 C01, C03/C05/C06, C07 and Task_007 C07 plus all fused_fingers, severe whole-body, and key FP cases.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

V3_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
EXP_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225")


def pil_to_data_uri(im: Image.Image, max_side: int = 560, quality: int = 86) -> str:
    rgb = im.convert("RGB")
    if max_side > 0 and max(rgb.width, rgb.height) > max_side:
        scale = max_side / max(rgb.width, rgb.height)
        rgb = rgb.resize((max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def path_to_data_uri(path: Path | None, max_side: int = 560) -> tuple[str | None, str]:
    if path is None or not path.is_file():
        return None, "missing_on_disk"
    with Image.open(path) as im:
        wh = f"{im.width}x{im.height}"
        return pil_to_data_uri(im, max_side=max_side), wh


def overlay_boxes_uri(full_path: Path, box_groups: list[tuple[str, str, list[list[float]]]], max_side: int = 560) -> str:
    with Image.open(full_path) as im:
        rgb = im.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for label, color, boxes in box_groups:
        for b in boxes:
            x0, y0, x1, y1 = [float(v) for v in b]
            draw.rectangle([x0, y0, x1, y1], outline=color, width=5)
            draw.text((x0 + 4, max(2, y0 + 2)), label, fill=color)
    return pil_to_data_uri(rgb, max_side=max_side)


def overlay_diffdoctor_uri(full_path: Path, hm_path: Path | None, max_side: int = 560) -> str | None:
    if hm_path is None or not hm_path.is_file():
        return None
    bgr = cv2.imread(str(full_path))
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    hm = np.load(hm_path).astype(np.float32)
    hm_up = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = np.clip(hm_up * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(color, 0.45, bgr, 0.55, 0)
    rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
    return pil_to_data_uri(Image.fromarray(rgb), max_side=max_side)


def recommend_action(wb_gt: str, hand_gts: dict[str, str]) -> tuple[str, str]:
    if wb_gt == "confirmed_whole_body_deformity":
        return "换候选 (Switch Candidate)", "整图存在确认严重结构畸形（多肢/多脸/源姿态残留），局部修补成本高，建议在八选一中直接换候选。"
    if any(v == "fused_fingers" for v in hand_gts.values()):
        return "局部修补或换候选 (Local Inpaint / Switch)", "整图主体正常但存在明确手指融合，若同组有干净候选优先换候选，否则仅对异常手局部重绘并复核手势与手腕连接。"
    if any(v == "narrow_adhesion" for v in hand_gts.values()):
        return "人工复核/轻度修补 (Human Review / Mild Inpaint)", "存在局部轻度指缝粘连，建议结合手势分与身份分复核决定放行或局部微调。"
    return "放行/对照样本 (Pass / Control)", "盲标未见确认严重畸形，可用于检验模型误杀率。"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tag", default="20261225")
    parser.add_argument("--out-html", type=Path, default=EXP_ROOT / "report/双人V3手脸异常六组离线评测错例对照页_20261225.html")
    args = parser.parse_args()

    out_root = EXP_ROOT / "output" / args.run_tag
    eval_path = out_root / "evaluation_summary_all_arms.json"
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    priv_map = json.loads((EXP_ROOT / "private/anon_mapping.json").read_text(encoding="utf-8"))
    by_anon = priv_map["by_anon_id"]
    priv_by_key = {(v["task_id"], v["candidate_id"], v["region_id"]): v for v in by_anon.values()}
    bref = json.loads((V3_ROOT / "data/v3_blind_visual_reference.json").read_text(encoding="utf-8"))["tasks"]
    amap = json.loads((V3_ROOT / "private/task_anonymization_map.json").read_text(encoding="utf-8"))["by_anon_id"]
    face_sup = json.loads((EXP_ROOT / "data/machine_blind_face_supplement_unreviewed.json").read_text(encoding="utf-8"))
    face_lbl_to_anon = priv_map["face_sheet_label_to_anon_id"]
    face_gt = {(by_anon[aid]["task_id"], by_anon[aid]["candidate_id"], by_anon[aid]["region_id"]): face_sup["by_sheet_label"][fl] for fl, aid in face_lbl_to_anon.items()}

    face_id_path = EXP_ROOT / "output/face_id_comparison/face_id_comparison_80.json"
    face_id_per_cand = json.loads(face_id_path.read_text(encoding="utf-8"))["per_candidate"] if face_id_path.is_file() else {}

    # Load raw predictions per arm
    arms = [
        "1_纯视觉局部异常_HADM-L",
        "2_纯视觉额外部位_HADM-G",
        "3_手脸分类_MagicAssessor",
        "4_缺陷框_SDG-GRPO",
        "5_缺陷框_SDG-SFT",
        "6_异常热图_DiffDoctor",
    ]
    arm_preds: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {a: {} for a in arms}
    for a in arms:
        p = out_root / a / "predictions.jsonl"
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                aid = r.get("anon_id")
                if aid in by_anon:
                    m = by_anon[aid]
                    arm_preds[a][(m["task_id"], m["candidate_id"], m["region_id"])] = r

    # Curated showcase list: all required key cases + all 4 fused_fingers + representative severe whole-body + clean controls
    showcase = [
        ("Task_002", "C01", "必看重点：双人握花融合手（p1 双手 fused_fingers，Glimmer 漏检）"),
        ("Task_002", "C03", "必看重点：帽旁凭空多余手（extra_limb，Glimmer 漏检）"),
        ("Task_002", "C05", "必看重点：花束后多余女性手（extra_limb，Glimmer 漏检）"),
        ("Task_002", "C06", "必看重点：多余手 + p2 左手轻度粘连（extra_limb + narrow_adhesion）"),
        ("Task_002", "C07", "必看重点：高姿势分(0.805)但食指中指轻度粘连（p2:left_hand narrow_adhesion）"),
        ("Task_007", "C07", "必看重点：右手融合与异物粘连（p1:right_hand fused_fingers，Glimmer 漏检）"),
        ("Task_007", "C01", "先导正常对照：全正常手 + 正常并指（检验误报率）"),
        ("Task_006", "C03", "剩余 64 图重点：手部严重融合畸形（p1:right_hand fused_fingers）"),
        ("Task_008", "C02", "剩余 64 图重点：源姿态双臂残留（residual_source_pose）"),
        ("Task_008", "C06", "剩余 64 图重点：源姿态多余弯曲腿残留（residual_source_pose）"),
        ("Task_009", "C01", "历史重合回归：多出第三人重复人脸（extra_face / duplicate_person，缺源脸）"),
        ("Task_010", "C07", "剩余 64 图重点：p1 左手食指中指皮肤桥接粘连（narrow_adhesion）"),
        ("Task_001", "C01", "小脸对照 + 正常手（~50px 远景人脸，AdaFace vs glintr100 差异显著组）"),
        ("Task_004", "C01", "正常并指/握持对照（检验正常并指与握持误杀）"),
    ]

    # Build top summary table HTML
    summary_rows_html = []
    for a in arms:
        info = eval_data["arms"].get(a, {})
        if info.get("status") != "evaluated":
            summary_rows_html.append(f"<tr><td><b>{html.escape(a)}</b></td><td colspan='8'>未运行 (N/A)</td></tr>")
            continue
        sp80 = info["splits"]["full_80"]
        hc = sp80["hand_crop_screening"]
        hd = sp80["hand_crop_finger_diagnosis"]
        wb = sp80["whole_body"]
        fc = sp80["face_crop_unreviewed_machine_blind"]
        meta = info.get("run_meta") or {}
        hc_s = f"{hc['recall']:.1%} ({hc['tp']}/{hc['pos_total']})" if isinstance(hc, dict) and hc["recall"] is not None else "N/A"
        hc_fp = f"{hc['normal_fp_rate']:.1%} ({hc['fp']}/{hc['neg_total']})" if isinstance(hc, dict) and hc["normal_fp_rate"] is not None else "N/A"
        hd_s = f"{hd['recall']:.1%} ({hd['tp']}/{hd['pos_total']})" if isinstance(hd, dict) and hd["recall"] is not None else "N/A"
        wb_s = f"{wb['recall']:.1%} ({wb['tp']}/{wb['pos_total']})" if isinstance(wb, dict) and wb["recall"] is not None else "N/A"
        wb_fp = f"{wb['normal_fp_rate']:.1%} ({wb['fp']}/{wb['neg_total']})" if isinstance(wb, dict) and wb["normal_fp_rate"] is not None else "N/A"
        fc_fp = f"{fc['normal_fp_rate']:.1%} ({fc['fp']}/{fc['neg_total']})" if isinstance(fc, dict) and fc["normal_fp_rate"] is not None else "N/A"
        vram = f"{meta.get('peak_vram_gb', 'N/A')} GB"
        lat = f"{info.get('mean_elapsed_s_per_input', 'N/A')} s"
        summary_rows_html.append(
            f"<tr><td><b>{html.escape(a)}</b></td><td>{info['predictions_count']}</td>"
            f"<td>{hc_s}</td><td>{hc_fp}</td><td>{hd_s}</td><td>{wb_s}</td><td>{wb_fp}</td>"
            f"<td>{fc_fp}</td><td>{lat} / {vram}</td></tr>"
        )

    cards_html = []
    for tid, cid, title in showcase:
        t_manifest = json.loads((V3_ROOT / f"dataset/{tid}/task_manifest_anon.json").read_text(encoding="utf-8"))
        src_path = Path(t_manifest["references"]["source_path"])
        hra = (amap.get(tid) or {}).get("human_review_assets") or {}
        gt_path = Path(hra["target_gt_path"]) if hra.get("target_gt_path") else None
        gt_missing_reason = hra.get("target_gt_missing_reason") or "源池未保存目标 GT 原图"
        skel_path = Path(hra["target_pose_path"]) if hra.get("target_pose_path") else (Path(hra["target_skeleton_path"]) if hra.get("target_skeleton_path") else None)
        full_meta = priv_by_key[(tid, cid, "full")]
        full_path = Path(full_meta["png_path"])

        src_uri, src_wh = path_to_data_uri(src_path)
        gt_uri, gt_wh = path_to_data_uri(gt_path)
        if gt_uri is None:
            gt_wh = gt_missing_reason
        skel_uri, skel_wh = path_to_data_uri(skel_path)

        # Build box overlay on candidate full image
        box_groups = []
        hl_full = arm_preds["1_纯视觉局部异常_HADM-L"].get((tid, cid, "full"))
        if hl_full and not hl_full.get("parse_error"):
            bxs = [d["box_xyxy"] for d in hl_full.get("detections", []) if d["score"] >= 0.35]
            if bxs:
                box_groups.append(("HADM-L", "#ff3b30", bxs[:6]))
        hg_full = arm_preds["2_纯视觉额外部位_HADM-G"].get((tid, cid, "full"))
        if hg_full and not hg_full.get("parse_error"):
            bxs = [d["box_xyxy"] for d in hg_full.get("detections", []) if d["score"] >= 0.30]
            if bxs:
                box_groups.append(("HADM-G", "#ff9500", bxs[:4]))
        sdg_full = arm_preds["4_缺陷框_SDG-GRPO"].get((tid, cid, "full"))
        if sdg_full and not sdg_full.get("parse_error"):
            fw, fh = full_meta["orig_wh"]
            bxs = [[b["box_2d_raw"][0] * fw / 1000, b["box_2d_raw"][1] * fh / 1000, b["box_2d_raw"][2] * fw / 1000, b["box_2d_raw"][3] * fh / 1000]
                   for b in (sdg_full.get("boxes") or []) if b["label"] == "artifact" and (b.get("importance") or 0) >= 40]
            if bxs:
                box_groups.append(("SDG-GRPO", "#34c759", bxs[:6]))
        cand_overlay_uri = overlay_boxes_uri(full_path, box_groups)

        dd_full = arm_preds["6_异常热图_DiffDoctor"].get((tid, cid, "full"))
        dd_uri = overlay_diffdoctor_uri(full_path, Path(dd_full["heatmap_path"]) if dd_full else None)

        wb_gt = bref[tid]["whole_body"][cid]
        wb_note = bref[tid].get("whole_body_notes", {}).get(cid, "")
        hand_gts = {reg: bref[tid]["finger_separation"][f"{cid}_{reg}"] for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand")}
        action_title, action_desc = recommend_action(wb_gt, hand_gts)

        # Face ID summary for this candidate
        fid = face_id_per_cand.get(f"{tid}:{cid}")
        if fid:
            g_m = fid["glintr100"]["matrix_2x2"]
            a_m = fid["adaface_kprpe"]["matrix_2x2"]
            fid_html = (
                f"glintr100: p1={g_m['s1_c1']} p2={g_m['s2_c2']} (cross: {g_m['s1_c2']}/{g_m['s2_c1']}) | "
                f"AdaFace-KPRPE: p1={a_m['s1_c1']} p2={a_m['s2_c2']} (cross: {a_m['s1_c2']}/{a_m['s2_c1']})"
            )
        else:
            fid_html = "N/A"

        # Local ROI crops table (4 hands + 2 faces)
        roi_cards = []
        for reg in ("p1:left_hand", "p1:right_hand", "p2:left_hand", "p2:right_hand", "p1:face", "p2:face"):
            rm = priv_by_key[(tid, cid, reg)]
            r_uri, r_wh = path_to_data_uri(Path(rm["png_path"]), max_side=240)
            if "hand" in reg:
                gt_lbl = bref[tid]["finger_separation"][f"{cid}_{reg}"]
                gt_note = bref[tid].get("finger_notes", {}).get(f"{cid}_{reg}", "")
                gt_badge = f"盲标(人工): {gt_lbl}"
            else:
                fg = face_gt[(tid, cid, reg)]
                gt_lbl = fg["label"]
                gt_note = fg.get("note", "")
                gt_badge = f"盲标(未复核机器单列): {gt_lbl}"

            # Per-arm snippet
            snippets = []
            hl = arm_preds["1_纯视觉局部异常_HADM-L"].get((tid, cid, reg))
            if hl and not hl.get("parse_error"):
                dets = [f"{d['class_name']}:{d['score']:.2f}" for d in hl.get("detections", [])[:2]]
                snippets.append("HADM-L: " + (", ".join(dets) if dets else "clean"))
            ma = arm_preds["3_手脸分类_MagicAssessor"].get((tid, cid, reg))
            if ma and not ma.get("parse_error") and ma.get("parsed"):
                p = ma["parsed"]
                tags = p.get("human_anatomy_l3") or (["Normal"] if p.get("whether_normal") else p.get("non_anatomy_l2"))
                snippets.append("MagicAssessor: " + ", ".join(tags))
            sg = arm_preds["4_缺陷框_SDG-GRPO"].get((tid, cid, reg))
            if sg and not sg.get("parse_error"):
                arts = [b for b in (sg.get("boxes") or []) if b["label"] == "artifact"]
                mx = max([b.get("importance") or 0 for b in arts], default=0)
                d0 = arts[0]["description"][:65] if arts else "none"
                snippets.append(f"SDG-GRPO: n={len(arts)} maxImp={mx:.0f} ({d0})")
            ss = arm_preds["5_缺陷框_SDG-SFT"].get((tid, cid, reg))
            if ss and not ss.get("parse_error"):
                arts = [b for b in (ss.get("boxes") or []) if b["label"] == "artifact"]
                d0 = arts[0]["description"][:65] if arts else "none"
                snippets.append(f"SDG-SFT: n={len(arts)} ({d0})")
            if dd_full and Path(dd_full["heatmap_path"]).is_file():
                hm = np.load(dd_full["heatmap_path"]).astype(np.float32)
                fw, fh = rm["orig_wh"]
                x0, y0, x1, y1 = rm["crop_xyxy"]
                patch = hm[max(0, int(y0 * 512 / fh)):min(512, max(1, int(y1 * 512 / fh))),
                           max(0, int(x0 * 512 / fw)):min(512, max(1, int(x1 * 512 / fw)))]
                snippets.append(f"DiffDoctor ROI max={float(patch.max()) if patch.size else 0.0:.3f}")

            roi_cards.append(
                f"""<div class="roi-card">
                  <div class="roi-head"><b>{html.escape(reg)}</b> ({r_wh})</div>
                  <img src="{r_uri}" alt="{html.escape(reg)}" />
                  <div class="gt-tag">{html.escape(gt_badge)}</div>
                  {f'<div class="note">{html.escape(gt_note)}</div>' if gt_note else ''}
                  <ul class="pred-list">{''.join(f'<li>{html.escape(s)}</li>' for s in snippets)}</ul>
                </div>"""
            )

        # Whole-body predictions text
        wb_snips = []
        if hg_full and not hg_full.get("parse_error"):
            dets = [f"{d['class_name']}:{d['score']:.2f}" for d in hg_full.get("detections", [])[:3]]
            wb_snips.append("HADM-G: " + (", ".join(dets) if dets else "clean"))
        ma_f = arm_preds["3_手脸分类_MagicAssessor"].get((tid, cid, "full"))
        if ma_f and not ma_f.get("parse_error") and ma_f.get("parsed"):
            p = ma_f["parsed"]
            tags = p.get("human_anatomy_l3") or (["Normal"] if p.get("whether_normal") else p.get("non_anatomy_l2"))
            wb_snips.append("MagicAssessor(整图): " + ", ".join(tags))
        if sdg_full and not sdg_full.get("parse_error"):
            arts = [b for b in (sdg_full.get("boxes") or []) if b["label"] == "artifact"]
            wb_snips.append(f"SDG-GRPO(整图): {len(arts)} artifacts, maxImp={max([b.get('importance') or 0 for b in arts], default=0):.0f}")
        sft_f = arm_preds["5_缺陷框_SDG-SFT"].get((tid, cid, "full"))
        if sft_f and not sft_f.get("parse_error"):
            arts = [b for b in (sft_f.get("boxes") or []) if b["label"] == "artifact"]
            wb_snips.append(f"SDG-SFT(整图): {len(arts)} artifacts")
        if dd_full:
            st = dd_full["stats"]
            wb_snips.append(f"DiffDoctor(整图): max={st['max']:.3f}, p99={st['p99']:.3f}")

        def img_col(uri: str | None, cap: str, role: str) -> str:
            if uri:
                return f'<div class="col"><div class="col-title">{html.escape(cap)}</div><img src="{uri}" /><div class="role">{html.escape(role)}</div></div>'
            return f'<div class="col"><div class="col-title">{html.escape(cap)}</div><div class="missing">缺失（{html.escape(role)}）</div></div>'

        cards_html.append(
            f"""<section class="case-card">
              <h3>{html.escape(tid)} / {html.escape(cid)} — {html.escape(title)}</h3>
              <div class="meta-bar">
                <span><b>整图盲标:</b> {html.escape(wb_gt)}</span>
                <span><b>建议处置:</b> <strong class="act">{html.escape(action_title)}</strong></span>
                <span><b>整图 SHA256:</b> <code>{full_meta['full_sha256'][:16]}</code></span>
              </div>
              {f'<p class="wb-note"><b>盲标说明:</b> {html.escape(wb_note)}</p>' if wb_note else ''}
              <p class="wb-note"><b>处置依据:</b> {html.escape(action_desc)}（本轮不执行修图）</p>
              <p class="wb-note"><b>整图模型输出:</b> {html.escape(' | '.join(wb_snips))}</p>
              <p class="wb-note"><b>身份矩阵:</b> {html.escape(fid_html)}</p>
              <div class="four-col">
                {img_col(src_uri, f"1. 源图 A ({src_wh})", "参与原生成；本轮不送入缺陷检测器，源脸仅送入身份分支")}
                {img_col(gt_uri, f"2. 目标 GT B ({gt_wh})", "仅作人工复核展示；不参与原生成，不参与本轮缺陷评分")}
                {img_col(skel_uri, f"3. 目标骨架 ({skel_wh})", "参与原生成条件；不参与本轮缺陷模型输入，不能代替 GT")}
                {img_col(cand_overlay_uri, f"4. 生成候选+预测框 ({full_meta['orig_wh'][0]}x{full_meta['orig_wh'][1]})", "红=HADM-L, 橙=HADM-G, 绿=SDG-GRPO（仅匿名候选像素入模）")}
                {img_col(dd_uri, "5. DiffDoctor 异常热图叠加", "SegFormer mit-b5 512x512 概率热图逆映射至原图")}
              </div>
              <div class="roi-grid">{''.join(roi_cards)}</div>
            </section>"""
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>双人 V3 手脸异常检测六组离线对照错例页 (2026-12-25)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: #0f1117; color: #e6e8ef; margin: 20px; line-height: 1.5; }}
  h1, h2, h3 {{ color: #fff; }}
  .banner {{ background: #191d28; border: 1px solid #2c3347; border-radius: 10px; padding: 14px 18px; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 24px 0; font-size: 13px; background: #161922; }}
  th, td {{ border: 1px solid #2b3142; padding: 8px 10px; text-align: left; }}
  th {{ background: #202636; color: #b8c4e0; }}
  .case-card {{ background: #161922; border: 1px solid #2c3347; border-radius: 12px; padding: 16px; margin-bottom: 24px; }}
  .meta-bar {{ display: flex; flex-wrap: wrap; gap: 18px; font-size: 13px; background: #1d2230; padding: 8px 12px; border-radius: 8px; margin-bottom: 8px; }}
  .act {{ color: #ffd166; }}
  .wb-note {{ font-size: 13px; color: #cdd4e6; margin: 4px 0; }}
  .four-col {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin: 12px 0; }}
  .col {{ background: #11141c; border: 1px solid #272d3d; border-radius: 8px; padding: 8px; text-align: center; }}
  .col-title {{ font-size: 12px; font-weight: 600; margin-bottom: 6px; color: #a7b4d4; }}
  .col img {{ max-width: 100%; max-height: 320px; object-fit: contain; border-radius: 4px; }}
  .role {{ font-size: 11px; color: #8c96b0; margin-top: 6px; text-align: left; }}
  .missing {{ padding: 40px 8px; color: #ff8a80; font-size: 12px; }}
  .roi-grid {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }}
  .roi-card {{ background: #11141c; border: 1px solid #272d3d; border-radius: 8px; padding: 8px; font-size: 11px; }}
  .roi-head {{ font-size: 12px; color: #d5ddf0; margin-bottom: 4px; }}
  .roi-card img {{ width: 100%; max-height: 150px; object-fit: contain; background: #08090c; border-radius: 4px; }}
  .gt-tag {{ margin-top: 5px; font-weight: 600; color: #7ee787; }}
  .note {{ color: #aab4cc; margin-top: 3px; }}
  .pred-list {{ margin: 6px 0 0 14px; padding: 0; color: #cfd6e8; }}
  code {{ background: #232838; padding: 1px 4px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>双人 V3 手脸异常检测六组离线对照错例页（2026-12-25）</h1>
<div class="banner">
  <b>盲评与数据纯净声明：</b>本页展示的源图 A、目标 GT B、目标骨架仅用于人工复核对照；所有六个缺陷检测臂均严格只接收匿名生成候选像素（固定空 caption），不读目标 GT、目标骨架、编辑指令或历史分数。逐脸结构盲标为预测前独立生成的未复核机器盲标（已单列标注，不与人工手部/整图盲标混算）。本轮仅记录建议处置，不执行任何修图或删图操作。
</div>
<h2>六组全量 80 图核心指标速览</h2>
<table>
  <thead>
    <tr>
      <th>实验组</th><th>已评条目</th><th>手部初筛召回 (22指缝阳性)</th><th>手部正常误报 (172正常手)</th>
      <th>指缝诊断召回</th><th>整图严重异常召回 (15例)</th><th>整图正常误报 (65例)</th>
      <th>面部误报 (未复核机器盲标单列)</th><th>均耗时 / 峰值显存</th>
    </tr>
  </thead>
  <tbody>
    {''.join(summary_rows_html)}
  </tbody>
</table>
<h2>重点错例与对照案例逐例解剖（14 例）</h2>
{''.join(cards_html)}
</body>
</html>
"""
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(doc, encoding="utf-8")
    print(f"HTML error gallery written -> {args.out_html} ({args.out_html.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
