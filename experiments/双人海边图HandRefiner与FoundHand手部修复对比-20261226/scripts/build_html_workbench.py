#!/usr/bin/env python3
"""Build the Chinese interactive HTML comparison workbench and export report assets.

Produces a self-contained directory `report/` containing:
  - `HandRefiner双人手部修复对照工作台.html`
  - `assets/` (original-resolution PNG/WebP images linked by relative path, so it works offline on server & Windows)
  - `summary_report.json` (all aggregated numbers, numerator/denominator ratios, and unblinded review stats)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ARCHIVE = Path("/data/shangguanrz/pic-edit-experiments/two/workflow-v2/experiments/4.beach1123-foundhand-hand-refinement")
BEACH_SRC = Path("/data/shangguanrz/pic-edit-experiments/two/workflow-v2/experiments/3.beach(11.23/results")
BEACH_SAMPLES = tuple(f"t{i:02d}" for i in range(1, 15))
ARM_NAME = "exp8_no_b_pose_depth"
FOUNDHAND_MAP = {
    "foundhand_B": "expB_gen_kpts",
    "foundhand_C": "expC_target_single",
}
STRENGTHS = ("040", "055", "075")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_asset_img(src_path: Path, dst_path: Path, quality: int = 92) -> str:
    """Save image at original resolution (lossless PNG for masks/depths/overlays, high-quality WebP/PNG for photos)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.suffix.lower() == ".png":
        if src_path.suffix.lower() == ".png":
            shutil.copy2(src_path, dst_path)
        else:
            Image.open(src_path).convert("RGB").save(dst_path, format="PNG")
    else:
        Image.open(src_path).convert("RGB").save(dst_path, format="WEBP", quality=quality, method=4)
    return dst_path.name


def save_crop_img(img: Image.Image, box: list[int], dst_path: Path, min_size: int = 256) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = box
    crop = img.crop((x0, y0, x1, y1))
    if crop.width < min_size or crop.height < min_size:
        scale = max(min_size / max(1, crop.width), min_size / max(1, crop.height))
        crop = crop.resize((int(round(crop.width * scale)), int(round(crop.height * scale))), Image.Resampling.BICUBIC)
    crop.save(dst_path, format="WEBP", quality=94, method=4)


def save_alpha_overlay(base_rgb: np.ndarray, alpha_u8: np.ndarray, box: list[int], dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = box
    sub = base_rgb[y0:y1, x0:x1].copy()
    a = alpha_u8[y0:y1, x0:x1].astype(np.float32) / 255.0
    tint = np.zeros_like(sub, dtype=np.float32)
    tint[..., 0] = 255.0
    tint[..., 1] = 120.0
    tint[..., 2] = 40.0
    vis = np.clip(sub.astype(np.float32) * (1.0 - 0.55 * a[..., None]) + tint * (0.55 * a[..., None]), 0, 255).astype(np.uint8)
    # Draw contour where alpha > 0
    cnts, _ = cv2.findContours((alpha_u8[y0:y1, x0:x1] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (0, 255, 160), 2)
    im = Image.fromarray(vis)
    if im.width < 256:
        im = im.resize((256, 256), Image.Resampling.BICUBIC)
    im.save(dst_path, format="WEBP", quality=92, method=4)


def unblind_reviews(key_data: dict[str, Any], raw_verdicts: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map anonymized blind verdicts back to (sample, roi_id, arm) and compute summary stats."""
    verdicts_by_uid = raw_verdicts.get("hands", {})
    by_hand: dict[tuple[str, str], dict[str, Any]] = {}
    arm_stats: dict[str, dict[str, Any]] = {}

    def ensure_bucket(bucket_key: str) -> dict[str, Any]:
        if bucket_key not in arm_stats:
            arm_stats[bucket_key] = {
                "total": 0, "改善": 0, "持平": 0, "恶化": 0,
                "malformed_total": 0, "malformed_improved": 0, "malformed_fixed_yes": 0, "malformed_fixed_partial": 0,
                "normal_total": 0, "normal_degraded": 0,
                "seam_or_color_count": 0,
                "interaction_total": 0, "interaction_degraded": 0,
            }
        return arm_stats[bucket_key]

    for item in key_data["items"]:
        uid = item["hand_uid"]
        cohort = item["cohort"]
        sample = item["sample"]
        roi_id = item["roi_id"]
        hv = verdicts_by_uid.get(uid)
        if not hv:
            continue
        orig_state = hv.get("orig_state", "unknown")
        orig_defect = hv.get("orig_defect", "")
        orig_note = hv.get("orig_note", "")
        opt_map = hv.get("options", {})
        per_arm = {}
        for opt in item["options"]:
            alias = opt["alias"]
            arm = opt["arm"]
            ov = opt_map.get(alias, {})
            verdict = ov.get("verdict", "持平")
            fixed = ov.get("defect_fixed", "na")
            seam = bool(ov.get("seam_or_color_issue", False))
            inter = ov.get("interaction_natural", "na")
            note = ov.get("note", "")
            per_arm[arm] = {
                "alias": alias, "verdict": verdict, "defect_fixed": fixed,
                "seam_or_color_issue": seam, "interaction_natural": inter, "note": note,
            }
            for bkey in (f"{cohort}:{arm}", f"all:{arm}"):
                b = ensure_bucket(bkey)
                b["total"] += 1
                if verdict in ("改善", "持平", "恶化"):
                    b[verdict] += 1
                if orig_state == "malformed":
                    b["malformed_total"] += 1
                    if verdict == "改善":
                        b["malformed_improved"] += 1
                    if fixed == "yes":
                        b["malformed_fixed_yes"] += 1
                    elif fixed == "partial":
                        b["malformed_fixed_partial"] += 1
                elif orig_state == "normal":
                    b["normal_total"] += 1
                    if verdict == "恶化":
                        b["normal_degraded"] += 1
                if seam:
                    b["seam_or_color_count"] += 1
                if inter in ("natural", "degraded"):
                    b["interaction_total"] += 1
                    if inter == "degraded":
                        b["interaction_degraded"] += 1

        by_hand[(sample, roi_id)] = {
            "hand_uid": uid,
            "orig_state": orig_state,
            "orig_defect": orig_defect,
            "orig_note": orig_note,
            "arms": per_arm,
        }

    # Add rates
    for b in arm_stats.values():
        b["malformed_fix_rate"] = round(b["malformed_improved"] / b["malformed_total"], 4) if b["malformed_total"] else None
        b["normal_harm_rate"] = round(b["normal_degraded"] / b["normal_total"], 4) if b["normal_total"] else None
        b["seam_or_color_rate"] = round(b["seam_or_color_count"] / b["total"], 4) if b["total"] else None
        b["improve_rate"] = round(b["改善"] / b["total"], 4) if b["total"] else None
        b["degrade_rate"] = round(b["恶化"] / b["total"], 4) if b["total"] else None
    return by_hand, arm_stats


def map_beach_roi_to_eval_hid(roi_id: str) -> str:
    # det0_L -> p0_L, det1_R -> p1_R (beach evaluation uses p0_L/p0_R/p1_L/p1_R)
    parts = roi_id.split("_")
    p_idx = parts[0].replace("det", "p")
    return f"{p_idx}_{parts[1]}"


def build_workbench(run_root: Path, out_report_dir: Path) -> None:
    eval_beach = read_json(run_root / "output/evaluation.json")
    eval_v3 = read_json(run_root / "output/evaluation_v3.json")
    telemetry = read_json(run_root / "output/telemetry_all.json")
    v3_cache = read_json(run_root / "data/v3.json")
    blind_key = read_json(run_root / "blind_review/blind_key_private.json")
    blind_verdicts_path = run_root / "blind_review/blind_verdicts.json"
    blind_verdicts = read_json(blind_verdicts_path) if blind_verdicts_path.is_file() else {"hands": {}}
    by_hand_blind, blind_stats = unblind_reviews(blind_key, blind_verdicts)

    out_report_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_report_dir / "assets"
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Copy shared beach Source A once
    shared_a_src = BEACH_SRC / "_shared_inputs/A_reference.png"
    save_asset_img(shared_a_src, assets_dir / "shared_beach_source_A.webp")

    cases_payload: list[dict[str, Any]] = []

    # --- 1. BEACH 14 CASES ---
    for sid in BEACH_SAMPLES:
        cdir = assets_dir / sid
        res = read_json(run_root / "output" / sid / "result.json")
        tel = telemetry["by_sample"][sid]
        eb = eval_beach["samples"][sid]

        b_ref = BEACH_SRC / sid / "_inputs/B_reference.png"
        t_skel = BEACH_SRC / sid / "_inputs/T_skeleton.png"
        base_p = Path(res["baseline"])
        fh_b_p = ARCHIVE / "output_i2i_0k" / FOUNDHAND_MAP["foundhand_B"] / ARM_NAME / sid / "seed_42/refined_image.png"
        fh_c_p = ARCHIVE / "output_i2i_0k" / FOUNDHAND_MAP["foundhand_C"] / ARM_NAME / sid / "seed_42/refined_image.png"

        save_asset_img(b_ref, cdir / "gt_B.webp")
        save_asset_img(t_skel, cdir / "pose.webp")
        save_asset_img(base_p, cdir / "base.webp")
        save_asset_img(fh_b_p, cdir / "foundhand_B.webp")
        save_asset_img(fh_c_p, cdir / "foundhand_C.webp")
        for a in STRENGTHS:
            save_asset_img(Path(res["outputs"][a]["path"]), cdir / f"hr_{a}.webp")
        for m in ("baseline", "foundhand_B", "foundhand_C", *STRENGTHS):
            ov_src = run_root / eb[m]["overlay"]
            save_asset_img(ov_src, cdir / f"overlay_{m}.webp")

        arm_pil = {
            "baseline": Image.open(base_p).convert("RGB"),
            "foundhand_B": Image.open(fh_b_p).convert("RGB"),
            "foundhand_C": Image.open(fh_c_p).convert("RGB"),
            "040": Image.open(res["outputs"]["040"]["path"]).convert("RGB"),
            "055": Image.open(res["outputs"]["055"]["path"]).convert("RGB"),
            "075": Image.open(res["outputs"]["075"]["path"]).convert("RGB"),
        }
        base_rgb = np.array(arm_pil["baseline"])
        alpha_u8 = cv2.imread(str(run_root / "output" / sid / "alpha.png"), cv2.IMREAD_GRAYSCALE)

        tel_roi_map = {r["id"]: r for r in tel["rois"]}
        hands_ui = []
        for roi in res["rois"]:
            rid = roi["id"]
            p_idx = int(rid.split("_")[0].replace("det", ""))
            side = rid.split("_")[1]
            eval_hid = map_beach_roi_to_eval_hid(rid)
            rdir = cdir / rid
            crops = {}
            for ak, im in arm_pil.items():
                save_crop_img(im, roi["box"], rdir / f"crop_{ak}.webp")
                crops[ak] = f"assets/{sid}/{rid}/crop_{ak}.webp"

            diag = {}
            roi_src_dir = run_root / "output" / sid / rid
            if (roi_src_dir / "depth.png").is_file():
                save_asset_img(roi_src_dir / "depth.png", rdir / "depth.png")
                diag["depth"] = f"assets/{sid}/{rid}/depth.png"
            if (roi_src_dir / "mask.png").is_file():
                save_asset_img(roi_src_dir / "mask.png", rdir / "mask.png")
                diag["mask"] = f"assets/{sid}/{rid}/mask.png"
            save_alpha_overlay(base_rgb, alpha_u8, roi["box"], rdir / "blend.webp")
            diag["blend"] = f"assets/{sid}/{rid}/blend.webp"
            for a in STRENGTHS:
                if (roi_src_dir / f"{a}.png").is_file():
                    save_asset_img(roi_src_dir / f"{a}.png", rdir / f"local_{a}.webp")
                    diag[f"local_{a}"] = f"assets/{sid}/{rid}/local_{a}.webp"

            per_arm_metrics = {}
            for m in ("baseline", "foundhand_B", "foundhand_C", *STRENGTHS):
                h_sc = eb[m]["hands"].get(eval_hid)
                app_sc = tel_roi_map.get(rid, {}).get("appearance", {}).get(m)
                per_arm_metrics[m] = {"sdpose": h_sc, "appearance": app_sc}

            hands_ui.append({
                "roi_id": rid,
                "eval_hid": eval_hid,
                "person": f"P{p_idx + 1} ({'左人' if p_idx == 0 else '右人'})",
                "person_idx": p_idx,
                "side": side,
                "side_cn": "左手" if side == "L" else "右手",
                "target_label": None,
                "status": roi["status"],
                "tags": roi.get("tags", []),
                "box": roi["box"],
                "seconds": roi.get("seconds"),
                "peak_vram_mb": roi.get("peak_vram_mb"),
                "crops": crops,
                "diag": diag,
                "metrics": per_arm_metrics,
                "blind": by_hand_blind.get((sid, rid)),
            })

        cases_payload.append({
            "id": sid,
            "title": f"海边 {sid} (exp8 / seed_42)",
            "cohort": "beach",
            "cohort_cn": "海边双人历史对照",
            "image_wh": res["image_wh"],
            "has_foundhand": True,
            "skipped": res.get("skipped", []),
            "unmatched": res.get("unmatched", []),
            "ref_note": "源图 A 与目标骨架/深度曾用于生成历史 Qwen 基线；目标 GT 原图 B 仅用于报告展示，HandRefiner 推理阶段未输入 A/B/目标骨架，仅读取 Qwen 生成整图与 SDPose 检测框。",
            "full_imgs": {
                "source": "assets/shared_beach_source_A.webp",
                "gt": f"assets/{sid}/gt_B.webp",
                "pose": f"assets/{sid}/pose.webp",
                "baseline": f"assets/{sid}/base.webp",
                "foundhand_B": f"assets/{sid}/foundhand_B.webp",
                "foundhand_C": f"assets/{sid}/foundhand_C.webp",
                "040": f"assets/{sid}/hr_040.webp",
                "055": f"assets/{sid}/hr_055.webp",
                "075": f"assets/{sid}/hr_075.webp",
            },
            "overlays": {m: f"assets/{sid}/overlay_{m}.webp" for m in ("baseline", "foundhand_B", "foundhand_C", *STRENGTHS)},
            "sample_metrics": {
                m: {
                    "hands42": eb[m]["hands42"], "placement": eb[m]["placement"],
                    "gesture": eb[m]["gesture"], "pck_002": eb[m]["pck_002"],
                    "delta_hands42": eb[m]["delta_hands42"], "wrist_delta_e": eb[m]["wrist_delta_e"],
                    "changed_pixels": eb[m]["changed_pixels"],
                    "outside_mask_changed_pixels": tel["arm_checks"].get(m, {}).get("outside_mask_changed_pixels", 0),
                    "fg_persons_detected": eb[m]["fg_persons_detected"],
                }
                for m in ("baseline", "foundhand_B", "foundhand_C", *STRENGTHS)
            },
            "hands": hands_ui,
        })

    # --- 2. V3 14 CASES ---
    for sid, v3_rec in v3_cache["records"].items():
        cdir = assets_dir / sid
        res = read_json(run_root / "output" / sid / "result.json")
        tel = telemetry["by_sample"][sid]
        ev = eval_v3["samples"][sid]
        label_by_tid = {t["id"]: t["label"] for t in v3_rec["targets"]}

        save_asset_img(Path(v3_rec["refs"]["source"]), cdir / "source_A.webp")
        save_asset_img(Path(v3_rec["refs"]["gt"]), cdir / "gt_B.webp")
        save_asset_img(Path(v3_rec["refs"]["pose"]), cdir / "pose.webp")
        base_p = Path(res["baseline"])
        save_asset_img(base_p, cdir / "base.webp")
        for a in STRENGTHS:
            save_asset_img(Path(res["outputs"][a]["path"]), cdir / f"hr_{a}.webp")
        for m in ("baseline", *STRENGTHS):
            ov_src = run_root / ev[m]["overlay"]
            save_asset_img(ov_src, cdir / f"overlay_{m}.webp")

        arm_pil = {
            "baseline": Image.open(base_p).convert("RGB"),
            "040": Image.open(res["outputs"]["040"]["path"]).convert("RGB"),
            "055": Image.open(res["outputs"]["055"]["path"]).convert("RGB"),
            "075": Image.open(res["outputs"]["075"]["path"]).convert("RGB"),
        }
        base_rgb = np.array(arm_pil["baseline"])
        alpha_u8 = cv2.imread(str(run_root / "output" / sid / "alpha.png"), cv2.IMREAD_GRAYSCALE)
        tel_roi_map = {r["id"]: r for r in tel["rois"]}

        hands_ui = []
        for roi in res["rois"]:
            rid = roi["id"]
            tid = roi.get("target")
            p_idx = int(rid.split("_")[0].replace("det", ""))
            side = rid.split("_")[1]
            rdir = cdir / rid
            crops = {}
            for ak, im in arm_pil.items():
                save_crop_img(im, roi["box"], rdir / f"crop_{ak}.webp")
                crops[ak] = f"assets/{sid}/{rid}/crop_{ak}.webp"

            diag = {}
            roi_src_dir = run_root / "output" / sid / rid
            if (roi_src_dir / "depth.png").is_file():
                save_asset_img(roi_src_dir / "depth.png", rdir / "depth.png")
                diag["depth"] = f"assets/{sid}/{rid}/depth.png"
            if (roi_src_dir / "mask.png").is_file():
                save_asset_img(roi_src_dir / "mask.png", rdir / "mask.png")
                diag["mask"] = f"assets/{sid}/{rid}/mask.png"
            save_alpha_overlay(base_rgb, alpha_u8, roi["box"], rdir / "blend.webp")
            diag["blend"] = f"assets/{sid}/{rid}/blend.webp"
            for a in STRENGTHS:
                if (roi_src_dir / f"{a}.png").is_file():
                    save_asset_img(roi_src_dir / f"{a}.png", rdir / f"local_{a}.webp")
                    diag[f"local_{a}"] = f"assets/{sid}/{rid}/local_{a}.webp"

            per_arm_metrics = {}
            for m in ("baseline", *STRENGTHS):
                h_sc = ev[m]["hands"].get(tid) if tid else None
                app_sc = tel_roi_map.get(rid, {}).get("appearance", {}).get(m)
                per_arm_metrics[m] = {"sdpose": h_sc, "appearance": app_sc}

            hands_ui.append({
                "roi_id": rid,
                "eval_hid": tid,
                "person": f"P{p_idx + 1} ({'左人' if p_idx == 0 else '右人'})",
                "person_idx": p_idx,
                "side": side,
                "side_cn": "左手" if side == "L" else "右手",
                "target_label": label_by_tid.get(tid),
                "status": roi["status"],
                "tags": roi.get("tags", []),
                "box": roi["box"],
                "seconds": roi.get("seconds"),
                "peak_vram_mb": roi.get("peak_vram_mb"),
                "crops": crops,
                "diag": diag,
                "metrics": per_arm_metrics,
                "blind": by_hand_blind.get((sid, rid)),
            })

        cases_payload.append({
            "id": sid,
            "title": f"V3 畸形手 {sid} ({', '.join(t['label'] for t in v3_rec['targets'])})",
            "cohort": "v3",
            "cohort_cn": "V3 畸形手精选",
            "image_wh": res["image_wh"],
            "has_foundhand": False,
            "skipped": res.get("skipped", []),
            "unmatched": res.get("unmatched", []),
            "ref_note": v3_rec.get("note", "源图 A、目标 GT 原图 B、目标 SDPose 骨架仅用于报告展示与量化评估，未输入 HandRefiner 修复流程。"),
            "full_imgs": {
                "source": f"assets/{sid}/source_A.webp",
                "gt": f"assets/{sid}/gt_B.webp",
                "pose": f"assets/{sid}/pose.webp",
                "baseline": f"assets/{sid}/base.webp",
                "040": f"assets/{sid}/hr_040.webp",
                "055": f"assets/{sid}/hr_055.webp",
                "075": f"assets/{sid}/hr_075.webp",
            },
            "overlays": {m: f"assets/{sid}/overlay_{m}.webp" for m in ("baseline", *STRENGTHS)},
            "sample_metrics": {
                m: {
                    "hands42": ev[m]["hands42"], "placement": ev[m]["placement"],
                    "gesture": ev[m]["gesture"], "pck_002": ev[m]["pck_002"],
                    "delta_hands42": ev[m]["delta_hands42"], "wrist_delta_e": None,
                    "changed_pixels": ev[m]["changed_pixels"],
                    "outside_mask_changed_pixels": ev[m]["outside_mask_changed_pixels"],
                    "fg_persons_detected": ev[m]["fg_persons_detected"],
                }
                for m in ("baseline", *STRENGTHS)
            },
            "hands": hands_ui,
        })

    summary_report = {
        "run_root": str(run_root),
        "model": {
            "dir": "/data/shangguanrz/models/HandRefiner",
            "ckpt": "models/inpaint_depth_control.ckpt",
            "sha256": "24f3c49d8069f283edf1d403b820ec6a6e410ba82fc7de5022d4befd5548ee50",
            "sampler": "DDIM", "steps": 50, "cfg": 9.0, "resolution": "512x512", "padding_bbox": 30,
        },
        "beach_overall": eval_beach["overall"],
        "v3_overall_target_hands": eval_v3["overall_target_defect_hands"],
        "v3_overall_all_hands": eval_v3["overall_all_hands"],
        "telemetry": telemetry["cohorts"],
        "telemetry_overall": telemetry["overall"],
        "blind_review_stats": blind_stats,
        "qa_answers": blind_verdicts.get("qa_answers", []),
    }
    (out_report_dir / "summary_report.json").write_text(
        json.dumps(summary_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    data_bundle = {"summary": summary_report, "cases": cases_payload}
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data_bundle, ensure_ascii=False))
    html_path = out_report_dir / "HandRefiner双人手部修复对照工作台.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"Workbench generated: {html_path} ({html_path.stat().st_size // 1024} KB), cases={len(cases_payload)}", flush=True)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HandRefiner 双人生成图畸形手修复对照工作台</title>
<style>
  :root {
    --bg: #0f131a; --panel: #161c26; --panel2: #1c2432; --border: #2a3548;
    --text: #e6edf7; --muted: #93a4bd; --accent: #58a6ff; --green: #3fb950;
    --amber: #d29922; --red: #f85149; --purple: #a371f7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { padding: 18px 24px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #131a26, #192233); }
  header h1 { margin: 0 0 6px; font-size: 20px; }
  header .sub { color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 14px; }
  .wrap { max-width: 1720px; margin: 0 auto; padding: 18px 22px 48px; }
  .tabs { display: flex; gap: 10px; margin-bottom: 16px; flex-wrap: wrap; }
  .tab-btn { background: var(--panel); color: var(--text); border: 1px solid var(--border); padding: 8px 16px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 600; }
  .tab-btn.active { background: var(--accent); color: #0b111b; border-color: var(--accent); }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .card h2 { margin: 0 0 12px; font-size: 16px; border-left: 3px solid var(--accent); padding-left: 10px; }
  .card h3 { margin: 14px 0 8px; font-size: 14px; color: #c7d6ec; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; }
  .kpi { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  .kpi .k-title { font-size: 12px; color: var(--muted); }
  .kpi .k-val { font-size: 22px; font-weight: 700; margin: 4px 0; }
  .kpi .k-sub { font-size: 12px; color: var(--muted); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-right: 4px; }
  .b-pass { background: rgba(63,185,80,.18); color: var(--green); border: 1px solid rgba(63,185,80,.4); }
  .b-warn { background: rgba(210,153,34,.18); color: var(--amber); border: 1px solid rgba(210,153,34,.4); }
  .b-fail { background: rgba(248,81,73,.18); color: var(--red); border: 1px solid rgba(248,81,73,.4); }
  .b-info { background: rgba(88,166,255,.15); color: var(--accent); border: 1px solid rgba(88,166,255,.35); }
  .b-tag  { background: rgba(163,113,247,.18); color: var(--purple); border: 1px solid rgba(163,113,247,.35); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
  th, td { border: 1px solid var(--border); padding: 6px 8px; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { background: var(--panel2); color: #cdd9ea; font-weight: 600; }
  tr:hover td { background: rgba(88,166,255,.05); }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; background: var(--panel); border: 1px solid var(--border); padding: 12px 14px; border-radius: 10px; margin-bottom: 14px; position: sticky; top: 0; z-index: 20; }
  .controls label { font-size: 12.5px; color: var(--muted); display: flex; align-items: center; gap: 6px; }
  .controls select, .controls button { background: var(--panel2); color: var(--text); border: 1px solid var(--border); padding: 6px 10px; border-radius: 6px; font-size: 13px; cursor: pointer; }
  .controls button:hover { border-color: var(--accent); }
  .pill-strip { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
  .case-pill { background: var(--panel2); color: var(--muted); border: 1px solid var(--border); padding: 4px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; }
  .case-pill.active { background: var(--accent); color: #09101a; font-weight: 700; border-color: var(--accent); }
  .grid-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
  .grid-6 { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
  .img-box { background: #0b0e14; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }
  .img-box .cap { padding: 6px 8px; font-size: 12px; background: var(--panel2); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .img-box img { width: 100%; height: auto; display: block; cursor: zoom-in; background: #07090d; }
  .img-box .na { flex: 1; min-height: 180px; display: flex; align-items: center; justify-content: center; color: var(--muted); font-size: 12px; }
  .hand-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-top: 14px; }
  .hand-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }
  .note-box { background: rgba(88,166,255,.08); border-left: 3px solid var(--accent); padding: 8px 12px; font-size: 12.5px; color: #c7d6ec; border-radius: 4px; margin-top: 8px; }
  .qa-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 12px; }
  .qa-item { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  .qa-item .q { font-weight: 700; color: var(--accent); margin-bottom: 6px; font-size: 13.5px; }
  .qa-item .a { font-size: 13px; color: var(--text); }
  #modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.92); z-index: 100; flex-direction: column; align-items: center; justify-content: center; padding: 16px; }
  #modal.open { display: flex; }
  #modal .m-bar { width: 100%; max-width: 1500px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; color: #fff; font-size: 14px; }
  #modal .m-img-wrap { overflow: auto; max-width: 96vw; max-height: 86vh; border: 1px solid #3c4a63; background: #000; }
  #modal img { display: block; max-width: 94vw; max-height: 84vh; }
  #modal.orig-1to1 img { max-width: none; max-height: none; }
  @media (max-width: 1100px) { .grid-5, .grid-6 { grid-template-columns: repeat(2, 1fr); } .grid-4 { grid-template-columns: repeat(2, 1fr); } }
</style>
</head>
<body>
<header>
  <h1>HandRefiner 双人生成图畸形手修复对照工作台（28 图 / 84 张修复产物）</h1>
  <div class="sub">
    <span>模型：<code>models/inpaint_depth_control.ckpt</code>（SHA256 <code>24f3c49d…48ee50</code>）</span>
    <span>参数：DDIM 50 步 / CFG 9.0 / 512×512 / padding 30 / 固定同手同噪</span>
    <span>定位与评分：SDPose-Wholebody + YOLO11x（geometry 134 槽位 / 阈值 0.30）</span>
  </div>
</header>

<div class="wrap">
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('overview', this)">总览仪表盘 &amp; 七问结论</button>
    <button class="tab-btn" onclick="switchTab('explorer', this)">逐案例 &amp; 逐手交互对照（28 例）</button>
  </div>

  <section id="tab-overview"></section>

  <section id="tab-explorer" style="display:none;">
    <div class="controls">
      <label>数据组
        <select id="f-cohort" onchange="onFilterChange()">
          <option value="all">全部（28 例）</option>
          <option value="beach">海边双人历史实验（14 例）</option>
          <option value="v3">V3 畸形手精选（14 例 / 16 缺陷）</option>
        </select>
      </label>
      <label>案例
        <select id="f-case" onchange="renderCase()"></select>
      </label>
      <button onclick="stepCase(-1)">← 上一例</button>
      <button onclick="stepCase(1)">下一例 →</button>
      <label>整图修复后显示方案
        <select id="f-arm" onchange="renderCase()">
          <option value="055" selected>E: HandRefiner 0.55（论文推荐）</option>
          <option value="040">D: HandRefiner 0.40（弱控制）</option>
          <option value="075">F: HandRefiner 0.75（强控制）</option>
          <option value="foundhand_B">B: 历史 FoundHand 生成图手势</option>
          <option value="foundhand_C">C: 历史 FoundHand 目标手势</option>
        </select>
      </label>
      <label>人物
        <select id="f-person" onchange="renderCase()">
          <option value="all">全部人物</option>
          <option value="0">P1（左人）</option>
          <option value="1">P2（右人）</option>
        </select>
      </label>
      <label>左右手
        <select id="f-side" onchange="renderCase()">
          <option value="all">全部</option>
          <option value="L">左手 L</option>
          <option value="R">右手 R</option>
        </select>
      </label>
      <label><input type="checkbox" id="f-overlay" onchange="renderCase()"> 整图叠加 SDPose 骨架</label>
    </div>
    <div id="pill-strip" class="pill-strip"></div>
    <div id="case-stage"></div>
  </section>
</div>

<div id="modal" onclick="if(event.target.id==='modal') closeModal()">
  <div class="m-bar">
    <span id="m-cap"></span>
    <div>
      <button onclick="toggleOrigSize()" style="margin-right:8px;">切换 1:1 原始像素</button>
      <button onclick="closeModal()">关闭 (Esc)</button>
    </div>
  </div>
  <div class="m-img-wrap"><img id="m-img" src=""></div>
</div>

<script>
const DATA = __DATA_JSON__;
const ARM_LABELS = {
  baseline: "A: Qwen 原始",
  foundhand_B: "B: FoundHand 生成手势",
  foundhand_C: "C: FoundHand 目标手势",
  "040": "D: HandRefiner 0.40",
  "055": "E: HandRefiner 0.55",
  "075": "F: HandRefiner 0.75"
};

function fmt(v, d=4) { return (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(d); }
function pct(num, den) { return den ? `${(100 * num / den).toFixed(1)}% (${num}/${den})` : `— (${num}/${den})`; }
function verdictBadge(v) {
  if (v === "改善") return '<span class="badge b-pass">改善</span>';
  if (v === "恶化") return '<span class="badge b-fail">恶化</span>';
  if (v === "持平") return '<span class="badge b-warn">持平</span>';
  return '<span class="badge b-info">—</span>';
}

function switchTab(name, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('tab-overview').style.display = name === 'overview' ? '' : 'none';
  document.getElementById('tab-explorer').style.display = name === 'explorer' ? '' : 'none';
}

function openModal(src, cap) {
  document.getElementById('m-img').src = src;
  document.getElementById('m-cap').textContent = cap;
  const m = document.getElementById('modal');
  m.classList.remove('orig-1to1');
  m.classList.add('open');
}
function toggleOrigSize() { document.getElementById('modal').classList.toggle('orig-1to1'); }
function closeModal() { document.getElementById('modal').classList.remove('open'); }
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });

function renderOverview() {
  const S = DATA.summary;
  const bs = S.blind_review_stats || {};
  const b055 = bs["all:055"] || {};
  const b040 = bs["all:040"] || {};
  const b075 = bs["all:075"] || {};
  const telAll = S.telemetry_overall || {};
  const beach055 = S.beach_overall["055"] || {};
  const v3t055 = S.v3_overall_target_hands["055"] || {};
  const h42DropBeach = beach055.delta_hands42 !== undefined ? -beach055.delta_hands42 : null;
  const h42DropV3 = v3t055.delta_hands42 !== undefined ? -v3t055.delta_hands42 : null;

  function statusTag(ok) { return ok ? '<span class="badge b-pass">达标</span>' : '<span class="badge b-fail">未达标</span>'; }

  const beachRows = ["baseline","foundhand_B","foundhand_C","040","055","075"].map(m => {
    const r = S.beach_overall[m] || {};
    const bl = bs[`beach:${m}`] || {};
    const app = ((S.telemetry.beach || {}).appearance_by_arm || {})[m] || {};
    return `<tr>
      <td><b>${ARM_LABELS[m]}</b></td>
      <td>${fmt(r.hands42)}</td><td>${fmt(r.delta_hands42)}</td><td>${fmt(r.placement)}</td>
      <td>${fmt(r.gesture)}</td><td>${fmt(r.pck_002)}</td><td>${fmt(r.detected_rate)}</td>
      <td>${fmt(r.wrist_delta_e, 2)}</td><td>${fmt(app.mean_skin_delta_e_vs_base, 2)}</td>
      <td>${m==="baseline"?"—":`${bl["改善"]||0} / ${bl["持平"]||0} / ${bl["恶化"]||0}`}</td>
      <td>${m==="baseline"?"—":pct(bl.malformed_improved||0, bl.malformed_total||0)}</td>
      <td>${m==="baseline"?"—":pct(bl.normal_degraded||0, bl.normal_total||0)}</td>
      <td>${m==="baseline"?"—":pct(bl.seam_or_color_count||0, bl.total||0)}</td>
    </tr>`;
  }).join("");

  const v3Rows = ["baseline","040","055","075"].map(m => {
    const rt = S.v3_overall_target_hands[m] || {};
    const ra = S.v3_overall_all_hands[m] || {};
    const bl = bs[`v3:${m}`] || {};
    const app = ((S.telemetry.v3 || {}).appearance_by_arm || {})[m] || {};
    return `<tr>
      <td><b>${ARM_LABELS[m]}</b></td>
      <td>${fmt(rt.hands42)} (${rt.n_hands||0}手)</td><td>${fmt(rt.delta_hands42)}</td>
      <td>${fmt(rt.placement)}</td><td>${fmt(rt.gesture)}</td><td>${fmt(rt.pck_002)}</td>
      <td>${fmt(ra.hands42)} (${ra.n_hands||0}手)</td>
      <td>${fmt(app.mean_skin_delta_e_vs_base, 2)}</td><td>${fmt(app.mean_seam_grad_ratio, 2)}</td>
      <td>${m==="baseline"?"—":`${bl["改善"]||0} / ${bl["持平"]||0} / ${bl["恶化"]||0}`}</td>
      <td>${m==="baseline"?"—":pct(bl.malformed_improved||0, bl.malformed_total||0)}</td>
      <td>${m==="baseline"?"—":pct(bl.seam_or_color_count||0, bl.total||0)}</td>
    </tr>`;
  }).join("");

  const allBlindRows = ["foundhand_B","foundhand_C","040","055","075"].map(m => {
    const bl = bs[`all:${m}`] || {};
    return `<tr>
      <td><b>${ARM_LABELS[m]}</b></td>
      <td>${bl.total||0}</td>
      <td>${bl["改善"]||0} (${pct(bl["改善"]||0, bl.total||0).split(' ')[0]})</td>
      <td>${bl["持平"]||0}</td>
      <td>${bl["恶化"]||0}</td>
      <td>${pct(bl.malformed_improved||0, bl.malformed_total||0)}</td>
      <td>${pct(bl.malformed_fixed_yes||0, bl.malformed_total||0)}</td>
      <td>${pct(bl.normal_degraded||0, bl.normal_total||0)}</td>
      <td>${pct(bl.seam_or_color_count||0, bl.total||0)}</td>
    </tr>`;
  }).join("");

  const qaHtml = (S.qa_answers || []).map((qa, idx) => `
    <div class="qa-item">
      <div class="q">${idx+1}. ${qa.q}</div>
      <div class="a">${qa.a}</div>
    </div>`).join("");

  document.getElementById('tab-overview').innerHTML = `
    <div class="card">
      <h2>探索性验收门槛对照（以论文推荐档 E: 0.55 为主，附 0.40 / 0.75 分子分母）</h2>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="k-title">畸形手修复成功率（目标 ≥60%）</div>
          <div class="k-val">${pct(b055.malformed_improved||0, b055.malformed_total||0)}</div>
          <div class="k-sub">${statusTag((b055.malformed_fix_rate||0) >= 0.60)} 0.40: ${pct(b040.malformed_improved||0, b040.malformed_total||0)} ｜ 0.75: ${pct(b075.malformed_improved||0, b075.malformed_total||0)}</div>
        </div>
        <div class="kpi">
          <div class="k-title">正常手误伤率（目标 ≤5%）</div>
          <div class="k-val">${pct(b055.normal_degraded||0, b055.normal_total||0)}</div>
          <div class="k-sub">${statusTag((b055.normal_harm_rate ?? 1) <= 0.05)} 0.40: ${pct(b040.normal_degraded||0, b040.normal_total||0)} ｜ 0.75: ${pct(b075.normal_degraded||0, b075.normal_total||0)}</div>
        </div>
        <div class="kpi">
          <div class="k-title">Hands42 平均下降（目标 ≤0.01）</div>
          <div class="k-val">海边 ${fmt(beach055.delta_hands42)} / V3目标 ${fmt(v3t055.delta_hands42)}</div>
          <div class="k-sub">${statusTag(h42DropBeach !== null && h42DropBeach <= 0.01 && h42DropV3 !== null && h42DropV3 <= 0.01)} 负值表示相对 Qwen 原图下降</div>
        </div>
        <div class="kpi">
          <div class="k-title">掩码外变化像素（目标 = 0）</div>
          <div class="k-val">${telAll.outside_mask_changed_pixels_total} px</div>
          <div class="k-sub">${statusTag(telAll.outside_mask_changed_pixels_total === 0)} 覆盖全部 28 图 × 3 档 = 84 张修复图严格校验</div>
        </div>
        <div class="kpi">
          <div class="k-title">明显接缝/色偏发生率（目标 ≤10%）</div>
          <div class="k-val">${pct(b055.seam_or_color_count||0, b055.total||0)}</div>
          <div class="k-sub">${statusTag((b055.seam_or_color_rate ?? 1) <= 0.10)} 0.40: ${pct(b040.seam_or_color_count||0, b040.total||0)} ｜ 0.75: ${pct(b075.seam_or_color_count||0, b075.total||0)}</div>
        </div>
        <div class="kpi">
          <div class="k-title">实用性：覆盖率 / 耗时 / 显存</div>
          <div class="k-val">${pct(telAll.rois_ok||0, telAll.rois_planned||0)}</div>
          <div class="k-sub">单手3档并行 ${fmt(telAll.mean_seconds_per_hand_3arms,2)}s（折合单档约 ${fmt(telAll.mean_seconds_per_hand_1arm_est,2)}s）｜峰值显存 ${telAll.max_peak_vram_mb} MB</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>海边双人历史对照（14 图，51 个目标可见手 / 50 个检测处理手，六组同图对照）</h2>
      <table>
        <thead><tr>
          <th>分组</th><th>Hands42</th><th>ΔHands42</th><th>Placement</th><th>Gesture</th><th>PCK@0.02</th><th>检出率(≥8pt)</th>
          <th>腕部ΔE</th><th>手区肤色ΔE</th><th>盲评 改善/持平/恶化</th><th>畸形手修复率</th><th>正常手误伤率</th><th>接缝/色偏率</th>
        </tr></thead>
        <tbody>${beachRows}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>V3 畸形手精选对照（14 图，16 处盲标粘连/融合缺陷手，四组对照）</h2>
      <table>
        <thead><tr>
          <th>分组</th><th>目标手 Hands42</th><th>目标手 ΔHands42</th><th>Placement</th><th>Gesture</th><th>PCK@0.02</th>
          <th>全手 Hands42</th><th>手区肤色ΔE</th><th>边界梯度比</th><th>盲评 改善/持平/恶化</th><th>畸形手修复率</th><th>接缝/色偏率</th>
        </tr></thead>
        <tbody>${v3Rows}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>逐手匿名视觉盲评汇总（海边 + V3 合并）</h2>
      <table>
        <thead><tr>
          <th>方案</th><th>盲评总手数</th><th>改善</th><th>持平</th><th>恶化</th>
          <th>畸形手改善率（含部分）</th><th>畸形手完全修复率</th><th>正常手误伤率</th><th>明显接缝/色偏率</th>
        </tr></thead>
        <tbody>${allBlindRows}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>七个核心问题回答</h2>
      <div class="qa-list">${qaHtml}</div>
    </div>
  `;
}

let filteredCases = DATA.cases;

function onFilterChange() {
  const c = document.getElementById('f-cohort').value;
  filteredCases = c === 'all' ? DATA.cases : DATA.cases.filter(x => x.cohort === c);
  const sel = document.getElementById('f-case');
  sel.innerHTML = filteredCases.map((x, idx) => `<option value="${idx}">${x.title}</option>`).join('');
  renderPills();
  renderCase();
}

function renderPills() {
  const curIdx = Number(document.getElementById('f-case').value || 0);
  document.getElementById('pill-strip').innerHTML = filteredCases.map((x, idx) => {
    const active = idx === curIdx ? 'active' : '';
    const extra = x.hands.length === 0 ? ' [0手]' : '';
    return `<button class="case-pill ${active}" onclick="selectCase(${idx})">${x.id}${extra}</button>`;
  }).join('');
}

function selectCase(idx) {
  document.getElementById('f-case').value = String(idx);
  renderPills();
  renderCase();
}

function stepCase(delta) {
  const sel = document.getElementById('f-case');
  const next = (Number(sel.value) + delta + filteredCases.length) % filteredCases.length;
  selectCase(next);
}

function renderCase() {
  renderPills();
  const idx = Number(document.getElementById('f-case').value || 0);
  const cs = filteredCases[idx];
  if (!cs) return;
  let arm = document.getElementById('f-arm').value;
  if (!cs.has_foundhand && (arm === 'foundhand_B' || arm === 'foundhand_C')) arm = '055';
  const personF = document.getElementById('f-person').value;
  const sideF = document.getElementById('f-side').value;
  const useOv = document.getElementById('f-overlay').checked;

  const beforeSrc = useOv ? cs.overlays.baseline : cs.full_imgs.baseline;
  const afterSrc = useOv ? cs.overlays[arm] : cs.full_imgs[arm];
  const smBase = cs.sample_metrics.baseline || {};
  const smArm = cs.sample_metrics[arm] || {};

  const hands = cs.hands.filter(h =>
    (personF === 'all' || String(h.person_idx) === personF) &&
    (sideF === 'all' || h.side === sideF)
  );

  const handsHtml = hands.length === 0
    ? `<div class="note-box">当前筛选条件下无可展示的修复手（本例 SDPose 跳过：<code>${(cs.skipped||[]).join(', ') || '无'}</code>；未匹配：<code>${(cs.unmatched||[]).join(', ') || '无'}</code>；保留原图，未做修改）。</div>`
    : hands.map(h => {
      const bl = h.blind || {};
      const blArms = bl.arms || {};
      const tagsHtml = [
        h.target_label ? `<span class="badge b-fail">V3缺陷: ${h.target_label}</span>` : '',
        h.status === 'ok' ? '<span class="badge b-pass">状态: ok</span>' : `<span class="badge b-fail">状态: ${h.status}</span>`,
        ...(h.tags || []).map(t => `<span class="badge b-tag">${t === 'hands_overlap' ? '双手交叠' : t === 'near_face' ? '贴脸保护' : t}</span>`),
        bl.orig_state ? `<span class="badge b-info">盲评基线态: ${bl.orig_state === 'malformed' ? '畸形手' : '正常手'}${bl.orig_defect ? ' ('+bl.orig_defect+')' : ''}</span>` : '',
      ].join('');

      const cropCols = [
        {k: 'baseline', label: '原始手部 (A)'},
        {k: 'foundhand_B', label: 'FoundHand B'},
        {k: 'foundhand_C', label: 'FoundHand C'},
        {k: '040', label: 'HandRefiner 0.40'},
        {k: '055', label: 'HandRefiner 0.55'},
        {k: '075', label: 'HandRefiner 0.75'},
      ].map(col => {
        const src = h.crops[col.k];
        const bInfo = blArms[col.k];
        const badge = col.k === 'baseline' ? '' : (bInfo ? verdictBadge(bInfo.verdict) : '');
        if (!src) return `<div class="img-box"><div class="cap"><span>${col.label}</span></div><div class="na">V3 组不适用</div></div>`;
        return `<div class="img-box">
          <div class="cap"><span>${col.label}</span><span>${badge}</span></div>
          <img src="${src}" onclick="openModal('${src}', '${cs.id} ${h.roi_id} - ${col.label}')">
        </div>`;
      }).join('');

      const diagCols = [
        {k: 'depth', label: '3D 重建深度图 (MeshGraphormer)'},
        {k: 'mask', label: 'HandRefiner 修复 Mask'},
        {k: 'blend', label: '羽化融合区域（绿框内有效）'},
        {k: 'local_055', label: '融合前局部 512 生成 (0.55)'},
      ].map(d => {
        const src = h.diag[d.k];
        if (!src) return `<div class="img-box"><div class="cap"><span>${d.label}</span></div><div class="na">无产物 (${h.status})</div></div>`;
        return `<div class="img-box">
          <div class="cap"><span>${d.label}</span></div>
          <img src="${src}" onclick="openModal('${src}', '${cs.id} ${h.roi_id} - ${d.label}')">
        </div>`;
      }).join('');

      const metricArms = cs.has_foundhand ? ['baseline','foundhand_B','foundhand_C','040','055','075'] : ['baseline','040','055','075'];
      const mRows = metricArms.map(m => {
        const sd = (h.metrics[m] || {}).sdpose || {};
        const ap = (h.metrics[m] || {}).appearance || {};
        const bv = blArms[m] || {};
        return `<tr>
          <td><b>${ARM_LABELS[m]}</b></td>
          <td>${fmt(sd.hands42)}</td><td>${fmt(sd.delta_hands42)}</td>
          <td>${fmt(sd.placement)}</td><td>${fmt(sd.gesture)}</td><td>${fmt(sd.pck_002)}</td>
          <td>${fmt(sd.wrist_delta_e, 2)}</td><td>${fmt(ap.skin_delta_e_vs_base, 2)}</td><td>${fmt(ap.seam_grad_ratio, 2)}</td>
          <td>${m==='baseline' ? (bl.orig_note || '—') : `${verdictBadge(bv.verdict)} ${bv.seam_or_color_issue ? '<span class="badge b-fail">接缝/色偏</span>' : ''} ${bv.note || ''}`}</td>
        </tr>`;
      }).join('');

      return `<div class="hand-card">
        <div class="hand-head">
          <div><b>${h.roi_id}</b> · ${h.person} · ${h.side_cn} ${h.eval_hid ? `(评测槽位 ${h.eval_hid})` : ''} ${tagsHtml}</div>
          <div style="font-size:12px;color:var(--muted);">ROI 框 <code>[${h.box.join(', ')}]</code> ｜ 3档耗时 <b>${h.seconds ?? '—'}s</b> ｜ 峰值显存 <b>${h.peak_vram_mb ?? '—'} MB</b></div>
        </div>
        <div class="grid-6">${cropCols}</div>
        <h3>三维重建深度图、修复 Mask、融合区域与局部生成</h3>
        <div class="grid-4">${diagCols}</div>
        <table>
          <thead><tr>
            <th>方案</th><th>Hands42</th><th>ΔHands42</th><th>Placement</th><th>Gesture</th><th>PCK@0.02</th>
            <th>腕部ΔE</th><th>肤色ΔE</th><th>边界梯度比</th><th>匿名盲评结论与视觉评注</th>
          </tr></thead>
          <tbody>${mRows}</tbody>
        </table>
      </div>`;
    }).join('');

  document.getElementById('case-stage').innerHTML = `
    <div class="card">
      <h2>${cs.title} · 整图 5 列对照（${cs.image_wh[0]}×${cs.image_wh[1]}）</h2>
      <div class="grid-5">
        <div class="img-box"><div class="cap"><span>1. 源图 A</span></div><img src="${cs.full_imgs.source}" onclick="openModal('${cs.full_imgs.source}', '${cs.id} 源图 A')"></div>
        <div class="img-box"><div class="cap"><span>2. 目标 GT 原图 B</span></div><img src="${cs.full_imgs.gt}" onclick="openModal('${cs.full_imgs.gt}', '${cs.id} 目标 GT 原图 B')"></div>
        <div class="img-box"><div class="cap"><span>3. 目标骨架</span></div><img src="${cs.full_imgs.pose}" onclick="openModal('${cs.full_imgs.pose}', '${cs.id} 目标骨架')"></div>
        <div class="img-box"><div class="cap"><span>4. Qwen 修复前 (A)</span><span>H42 ${fmt(smBase.hands42)}</span></div><img src="${beforeSrc}" onclick="openModal('${beforeSrc}', '${cs.id} Qwen 修复前')"></div>
        <div class="img-box"><div class="cap"><span>5. ${ARM_LABELS[arm]}</span><span>H42 ${fmt(smArm.hands42)} (Δ${fmt(smArm.delta_hands42)})</span></div><img src="${afterSrc}" onclick="openModal('${afterSrc}', '${cs.id} ${ARM_LABELS[arm]}')"></div>
      </div>
      <div class="note-box">
        <b>展示与输入说明：</b>${cs.ref_note}
        ｜ <b>整图变化像素：</b>${smArm.changed_pixels ?? '—'} px ｜ <b>掩码外变化像素：</b>${smArm.outside_mask_changed_pixels ?? 0} px ｜ <b>前景检出人数：</b>${smArm.fg_persons_detected ?? '—'}
      </div>
      <h3>同坐标手部放大对照（点击任意图像可查看原始分辨率）</h3>
      ${handsHtml}
    </div>
  `;
}

renderOverview();
onFilterChange();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    out_dir = (args.out or (root / "report")).resolve()
    build_workbench(root, out_dir)


if __name__ == "__main__":
    main()
