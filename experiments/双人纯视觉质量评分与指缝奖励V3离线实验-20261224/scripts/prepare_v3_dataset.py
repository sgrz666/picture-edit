#!/usr/bin/env python3
"""Prepare anonymized V3 offline visual quality & finger-separation benchmark dataset (V2 core + hard-sample pool).

Key V3 invariants:
1. Reuses V2's 5 locked tasks (40 candidates) with byte-verified native-pixel crops.
2. Ingests curated hard-sample groups from `--hard-spec` (supporting both `roi_boards` and `roi_boxes_1000`
   historical rollout workspaces) into anonymized `Task_006`..`Task_NNN`.
3. Completely strips target skeleton B (`target_pose.png`), target GT B (`target.png`), editing prompt,
   gesture tags, and action-bearing task names from ALL model-facing directories, filenames, board headers,
   and manifests (`dataset/<Task_NNN>/`).
4. Records human-review-only provenance (`target_gt_path`, `target_pose_path`, real training `masks.png`
   & `advantage.png`) strictly in `private/task_anonymization_map.json` (NEVER exposed to Gemini/Glimmer).
5. Builds BOTH 1x9 horizontal AND compact 3x3 native-pixel Stage 2 comparison boards (1:1 lossless,
   zero rescaling, byte-verified), plus 4x nearest-neighbor blind audit sheets for independent human/visual annotation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import v3_protocol as proto

DEFAULT_V2_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人RL奖励机制V2六组离线评分实验-20261222")
DEFAULT_ROLLOUT_POOL = Path("/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-run-20261221T0825Z/Rollout数据池")
DEFAULT_OUT_ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")

V2_TASK_ANON_MAP: list[tuple[str, str]] = [
    ("T1_double_v_1345", "Task_001"),
    ("T2_open_palm_bouquet_164", "Task_002"),
    ("T3_crossed_arms_occl_180", "Task_003"),
    ("T4_grip_shoulder_wrap_089", "Task_004"),
    ("T5_point_fist_palm_325", "Task_005"),
]

V2_TO_V3_ROI_MAP: list[tuple[str, str, str]] = [
    ("04_src_p1_face", "03_src_p1_face", "p1:src_face"),
    ("05_cand_p1_face", "04_cand_p1_face", "p1:face"),
    ("06_src_p2_face", "05_src_p2_face", "p2:src_face"),
    ("07_cand_p2_face", "06_cand_p2_face", "p2:face"),
    ("08_cand_p1_left_hand", "07_cand_p1_left_hand", "p1:left_hand"),
    ("09_cand_p1_right_hand", "08_cand_p1_right_hand", "p1:right_hand"),
    ("10_cand_p2_left_hand", "09_cand_p2_left_hand", "p2:left_hand"),
    ("11_cand_p2_right_hand", "10_cand_p2_right_hand", "p2:right_hand"),
    ("12_cand_interaction", "11_cand_interaction", "p1_p2:interaction"),
    ("13_cand_lower_body", "12_cand_lower_body", "lower_body"),
]

HARD_SAMPLE_CATEGORIES = [
    "narrow_or_adhered_fingers",   # 指缝过窄、异常粘连
    "normal_closed_fingers",       # 正常并指、手指自然贴合
    "fist_or_holding",             # 握拳、握持物体
    "hand_occlusion",              # 手部遮挡
    "extra_face",                  # 多余人脸
    "extra_limb",                  # 多余肢体
    "residual_source_pose",        # 原始动作残留
    "normal_body_control",         # 正常人体结构对照
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def bbox1000_to_pixels(box: Sequence[float], width: int, height: int) -> list[int]:
    """Convert normalized [x0, y0, x1, y1] in [0..1000] to clamped integer pixel coordinates."""
    x0 = max(0, min(width - 1, int(round(float(box[0]) * width / 1000.0))))
    y0 = max(0, min(height - 1, int(round(float(box[1]) * height / 1000.0))))
    x1 = max(x0 + 1, min(width, int(round(float(box[2]) * width / 1000.0))))
    y1 = max(y0 + 1, min(height, int(round(float(box[3]) * height / 1000.0))))
    return [x0, y0, x1, y1]


def save_png_lossless(im: Image.Image, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = im.convert("RGB")
    rgb.save(path, format="PNG")
    raw = path.read_bytes()
    return {
        "path": str(path),
        "width": rgb.width,
        "height": rgb.height,
        "png_sha256": sha256_bytes(raw),
        "pixels_sha256": sha256_bytes(rgb.tobytes()),
    }


def _check_zero_overlap(tile_rects: Mapping[str, list[int]]) -> None:
    items = list(tile_rects.items())
    for i, (ka, a) in enumerate(items):
        for kb, b in items[i + 1:]:
            if max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3]):
                raise RuntimeError(f"Board tile overlap detected: {ka}={a} vs {kb}={b}")


def build_stage2_board_1x9(
    columns: Sequence[tuple[str, str, Image.Image | None]],
    out_path: Path,
    title: str,
) -> dict[str, Any]:
    """Build a 1:1 native-pixel single-row comparison board (ZERO rescaling, byte-verified)."""
    pad_x, pad_y, title_h, label_h, gap_x = 14, 12, 26, 22, 12
    na_w, na_h = 112, 112
    col_widths = [im.width if im is not None else na_w for _, _, im in columns]
    max_h = max((im.height if im is not None else na_h) for _, _, im in columns)
    canvas_w = sum(col_widths) + gap_x * max(0, len(columns) - 1) + 2 * pad_x
    canvas_h = pad_y + title_h + label_h + max_h + pad_y

    board = Image.new("RGB", (canvas_w, canvas_h), "#f0f2f5")
    draw = ImageDraw.Draw(board)
    draw.text((pad_x, pad_y + 2), title, fill="#0f172a")

    tile_rects: dict[str, list[int]] = {}
    x = pad_x
    y_label = pad_y + title_h
    y_img = y_label + label_h
    for col_id, header, im in columns:
        draw.text((x + 2, y_label + 2), header, fill="#1e293b")
        if im is not None:
            rgb = im.convert("RGB")
            iy = y_img + (max_h - rgb.height) // 2
            rect = [x, iy, x + rgb.width, iy + rgb.height]
            board.paste(rgb, (x, iy))
            if board.crop(rect).tobytes() != rgb.tobytes():
                raise RuntimeError(f"1x9 board pixel mismatch for {col_id}")
            tile_rects[col_id] = rect
            x += rgb.width + gap_x
        else:
            iy = y_img + (max_h - na_h) // 2
            rect = [x, iy, x + na_w, iy + na_h]
            draw.rectangle(rect, fill="#d8dde2", outline="#64748b", width=1)
            draw.text((x + 36, iy + 46), "N/A", fill="#334155")
            tile_rects[col_id] = rect
            x += na_w + gap_x

    _check_zero_overlap(tile_rects)
    meta = save_png_lossless(board, out_path)
    meta["layout"] = "1x9"
    meta["aspect_ratio"] = round(meta["width"] / max(1, meta["height"]), 3)
    meta["tile_rects"] = tile_rects
    return meta


def build_stage2_board_3x3(
    columns: Sequence[tuple[str, str, Image.Image | None]],
    out_path: Path,
    title: str,
    *,
    grid_cols: int = 3,
) -> dict[str, Any]:
    """Build a compact 3x3 1:1 native-pixel comparison board (ZERO rescaling, byte-verified)."""
    pad_x, pad_y, title_h, label_h, gap_x, gap_y = 14, 12, 26, 22, 16, 16
    na_w, na_h = 112, 112

    rows = [list(columns[i:i + grid_cols]) for i in range(0, len(columns), grid_cols)]
    n_rows = len(rows)
    col_widths = [0] * grid_cols
    row_heights = [0] * n_rows
    for r_idx, row in enumerate(rows):
        for c_idx, (_, _, im) in enumerate(row):
            w = im.width if im is not None else na_w
            h = im.height if im is not None else na_h
            col_widths[c_idx] = max(col_widths[c_idx], w)
            row_heights[r_idx] = max(row_heights[r_idx], h)

    used_cols = max((len(r) for r in rows), default=1)
    col_widths = col_widths[:used_cols]
    canvas_w = sum(col_widths) + gap_x * max(0, used_cols - 1) + 2 * pad_x
    canvas_h = (
        pad_y + title_h
        + sum(label_h + rh for rh in row_heights)
        + gap_y * max(0, n_rows - 1)
        + pad_y
    )

    board = Image.new("RGB", (canvas_w, canvas_h), "#f0f2f5")
    draw = ImageDraw.Draw(board)
    draw.text((pad_x, pad_y + 2), title, fill="#0f172a")

    tile_rects: dict[str, list[int]] = {}
    y = pad_y + title_h
    for r_idx, row in enumerate(rows):
        rh = row_heights[r_idx]
        x = pad_x
        for c_idx, (col_id, header, im) in enumerate(row):
            cw = col_widths[c_idx]
            draw.text((x + 2, y + 2), header, fill="#1e293b")
            iy_base = y + label_h
            if im is not None:
                rgb = im.convert("RGB")
                ix = x + (cw - rgb.width) // 2
                iy = iy_base + (rh - rgb.height) // 2
                rect = [ix, iy, ix + rgb.width, iy + rgb.height]
                board.paste(rgb, (ix, iy))
                if board.crop(rect).tobytes() != rgb.tobytes():
                    raise RuntimeError(f"3x3 board pixel mismatch for {col_id}")
                tile_rects[col_id] = rect
            else:
                ix = x + (cw - na_w) // 2
                iy = iy_base + (rh - na_h) // 2
                rect = [ix, iy, ix + na_w, iy + na_h]
                draw.rectangle(rect, fill="#d8dde2", outline="#64748b", width=1)
                draw.text((ix + 36, iy + 46), "N/A", fill="#334155")
                tile_rects[col_id] = rect
            x += cw + gap_x
        y += label_h + rh + gap_y

    _check_zero_overlap(tile_rects)
    meta = save_png_lossless(board, out_path)
    meta["layout"] = "3x3"
    meta["grid"] = [n_rows, used_cols]
    meta["aspect_ratio"] = round(meta["width"] / max(1, meta["height"]), 3)
    meta["tile_rects"] = tile_rects
    return meta


def build_surviving_stage2_board(
    task_manifest_anon: Mapping[str, Any],
    dimension: str,
    surviving_cids: Sequence[str],
    out_path: Path,
    *,
    layout: str = "3x3",
) -> dict[str, Any]:
    """Build a Stage 2 board containing ONLY surviving (non-eliminated, valid) candidates."""
    anon_tid = task_manifest_anon["anon_task_id"]
    is_face = dimension.endswith(":face")
    cols: list[tuple[str, str, Image.Image | None]] = []

    if is_face:
        pid = dimension.split(":")[0]
        src_p = task_manifest_anon["references"].get(f"src_{pid}_face_path")
        src_im = Image.open(src_p).convert("RGB") if src_p and Path(src_p).exists() else None
        cols.append(("SRC", f"SRC ({pid.upper()})", src_im))

    roi_slot_for_dim = {
        "p1:face": "04_cand_p1_face",
        "p2:face": "06_cand_p2_face",
        "p1:left_hand": "07_cand_p1_left_hand",
        "p1:right_hand": "08_cand_p1_right_hand",
        "p2:left_hand": "09_cand_p2_left_hand",
        "p2:right_hand": "10_cand_p2_right_hand",
    }[dimension]

    for cid in surviving_cids:
        rmeta = task_manifest_anon["candidates"][cid]["rois"].get(roi_slot_for_dim) or {}
        im = Image.open(rmeta["path"]).convert("RGB") if rmeta.get("available") and rmeta.get("path") and Path(rmeta["path"]).exists() else None
        cols.append((cid, f"{cid} ({dimension})", im))

    title = f"V3 Stage 2 ({layout}) | {anon_tid} | {dimension} | 1:1 native-pixel"
    if layout == "3x3":
        meta = build_stage2_board_3x3(cols, out_path, title)
    else:
        meta = build_stage2_board_1x9(cols, out_path, title)
    meta["columns"] = [c[0] for c in cols]
    return meta


def build_blind_audit_sheets_for_task(tm_anon: Mapping[str, Any], sheet_dir: Path) -> dict[str, str]:
    """Build lossless blind visual audit sheets (2x4 full body + 4x nearest-neighbor hands) for independent annotation."""
    sheet_dir.mkdir(parents=True, exist_ok=True)
    anon_tid = tm_anon["anon_task_id"]
    cids = tm_anon["read_order"]
    outputs: dict[str, str] = {}

    # 1. Compact full-body audit sheet (Source + 8 candidates resized uniformly for whole-body review)
    tiles: list[tuple[str, str, Image.Image | None]] = []
    src_p = Path(tm_anon["references"]["source_path"])
    if src_p.exists():
        im = Image.open(src_p).convert("RGB")
        im.thumbnail((360, 480), Image.Resampling.LANCZOS)
        tiles.append(("SRC", "SRC (Reference)", im))
    for cid in cids:
        fp = Path(tm_anon["candidates"][cid]["full_path"])
        im = Image.open(fp).convert("RGB")
        im.thumbnail((360, 480), Image.Resampling.LANCZOS)
        tiles.append((cid, f"{cid} (Full)", im))
    fb_path = sheet_dir / "whole_body_blind_sheet.png"
    build_stage2_board_3x3(tiles, fb_path, f"Blind Audit Whole-Body | {anon_tid} (No Model Scores)")
    outputs["whole_body"] = str(fb_path)

    # 2. Per-hand 2x nearest-neighbor blind sheets (sharp pixels, zero blur)
    for slot_key, rid in (
        ("07_cand_p1_left_hand", "p1:left_hand"),
        ("08_cand_p1_right_hand", "p1:right_hand"),
        ("09_cand_p2_left_hand", "p2:left_hand"),
        ("10_cand_p2_right_hand", "p2:right_hand"),
    ):
        hcols: list[tuple[str, str, Image.Image | None]] = []
        for cid in cids:
            rm = tm_anon["candidates"][cid]["rois"].get(slot_key) or {}
            if rm.get("available") and rm.get("path") and Path(rm["path"]).exists():
                him = Image.open(rm["path"]).convert("RGB")
                scale = 2 if max(him.size) <= 220 else 1
                if scale > 1:
                    him = him.resize((him.width * scale, him.height * scale), Image.Resampling.NEAREST)
                hcols.append((cid, f"{cid} {rid}", him))
            else:
                hcols.append((cid, f"{cid} {rid}", None))
        hp = sheet_dir / f"hand_{rid.replace(':', '_')}_blind_sheet.png"
        build_stage2_board_3x3(hcols, hp, f"Blind Audit Hand | {anon_tid} | {rid} (No Model Scores)")
        outputs[rid] = str(hp)

    return outputs


def _discover_human_review_assets(
    *,
    source_dir: Path | None,
    cond_dir: Path | None,
    read_order: Sequence[str],
    v2_tdir: Path | None = None,
) -> dict[str, Any]:
    """Collect human-review-only GT B, Target Skeleton B, and real training spatial masks (NEVER sent to VLM!)."""
    target_gt = None
    target_gt_missing_reason = None
    if cond_dir and (cond_dir / "target.png").exists():
        target_gt = str(cond_dir / "target.png")
    else:
        target_gt_missing_reason = "condition_dir_or_target_png_not_available"

    target_pose = None
    target_pose_missing_reason = None
    if v2_tdir and (v2_tdir / "references/target_pose.png").exists():
        target_pose = str(v2_tdir / "references/target_pose.png")
    elif source_dir and (source_dir / "judge_workspace/references/target_pose.png").exists():
        target_pose = str(source_dir / "judge_workspace/references/target_pose.png")
    elif cond_dir and (cond_dir / "pose.png").exists():
        target_pose = str(cond_dir / "pose.png")
    else:
        target_pose_missing_reason = "target_pose_png_not_available"

    group_adv_vis = None
    group_adv_missing_reason = None
    cand_masks: dict[str, str | None] = {c: None for c in read_order}
    cand_masks_reason = None

    if source_dir and (source_dir / "advantage.png").exists():
        group_adv_vis = str(source_dir / "advantage.png")
    else:
        group_adv_missing_reason = "archived_calibration_or_no_training_advantage_png"

    mapping_path = (source_dir / "private/candidate_mapping.json") if source_dir else None
    if source_dir and mapping_path and mapping_path.exists():
        mp = json.loads(mapping_path.read_text(encoding="utf-8")).get("mapping", {})
        found_any = False
        for cid in read_order:
            info = mp.get(cid)
            if info is not None and "true_index" in info:
                mpath = source_dir / f"{int(info['true_index']):04d}/masks.png"
                if mpath.exists():
                    cand_masks[cid] = str(mpath)
                    found_any = True
        if not found_any:
            cand_masks_reason = "no_per_candidate_training_masks_png_in_source_dir"
    else:
        cand_masks_reason = "no_candidate_mapping_or_training_masks_png"

    return {
        "target_gt_path": target_gt,
        "target_gt_missing_reason": target_gt_missing_reason,
        "target_pose_path": target_pose,
        "target_pose_missing_reason": target_pose_missing_reason,
        "group_spatial_advantage_png": group_adv_vis,
        "group_spatial_advantage_missing_reason": group_adv_missing_reason,
        "candidate_training_masks_png": cand_masks,
        "candidate_training_masks_missing_reason": cand_masks_reason,
        "vlm_visibility_note": "Target GT B, Target Skeleton B, and spatial masks are STRICTLY for human review and NEVER passed to Gemini/Glimmer.",
    }


def prepare_task_from_v2(
    *,
    v2_root: Path,
    out_root: Path,
    orig_task_id: str,
    anon_task_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Migrate one locked V2 task into strictly anonymized V3 12-image + 1x9/3x3 format."""
    v2_tdir = v2_root / "dataset" / orig_task_id
    v2_tm = json.loads((v2_tdir / "task_manifest.json").read_text(encoding="utf-8"))
    v2_spec = json.loads((v2_tdir / "specialist_signals.json").read_text(encoding="utf-8"))

    tdir = out_root / "dataset" / anon_task_id
    if tdir.exists():
        shutil.rmtree(tdir)
    ref_dir = tdir / "references"
    ref_dir.mkdir(parents=True)

    src_in = v2_tdir / "references/source.png"
    src_out = ref_dir / "01_source.png"
    shutil.copy2(src_in, src_out)
    src_sha = sha256_file(src_out)
    if src_sha != v2_tm["source_sha256"]:
        raise RuntimeError(f"Source SHA mismatch for {orig_task_id}: {src_sha} != {v2_tm['source_sha256']}")

    src_face_paths: dict[str, str | None] = {}
    src_face_imgs: dict[str, Image.Image | None] = {}
    for pid in ("p1", "p2"):
        sp = v2_tdir / f"references/src_{pid}_face.png"
        if sp.exists():
            dst = ref_dir / f"src_{pid}_face.png"
            shutil.copy2(sp, dst)
            src_face_paths[f"src_{pid}_face_path"] = str(dst)
            src_face_imgs[f"{pid}:face"] = Image.open(dst).convert("RGB")
        else:
            src_face_paths[f"src_{pid}_face_path"] = None
            src_face_imgs[f"{pid}:face"] = None

    read_order = list(v2_tm["read_order"])
    stage2_crops: dict[str, list[tuple[str, str, Image.Image | None]]] = {
        "p1:face": [("SRC", "SRC (P1)", src_face_imgs["p1:face"])],
        "p2:face": [("SRC", "SRC (P2)", src_face_imgs["p2:face"])],
        "p1:left_hand": [],
        "p1:right_hand": [],
        "p2:left_hand": [],
        "p2:right_hand": [],
    }

    candidates_anon: dict[str, Any] = {}
    for cid in read_order:
        v2_cm = v2_tm["candidates"][cid]
        cdir = tdir / "candidates" / cid
        rois_dir = cdir / "rois"
        rois_dir.mkdir(parents=True)

        full_in = Path(v2_cm["full_path"])
        full_out = cdir / "02_candidate_full.png"
        shutil.copy2(full_in, full_out)
        full_sha = sha256_file(full_out)
        if full_sha != v2_cm["full_sha256"]:
            raise RuntimeError(f"Candidate full SHA mismatch for {orig_task_id}/{cid}")

        roi_meta_map: dict[str, Any] = {}
        missing_regions: dict[str, str] = {}
        v3_input_files: list[tuple[str, str]] = [
            ("01_source", str(src_out)),
            ("02_candidate_full", str(full_out)),
        ]

        for v2_key, v3_key, region_id in V2_TO_V3_ROI_MAP:
            v2_rm = v2_cm["rois"].get(v2_key) or {}
            if v2_rm.get("available") and v2_rm.get("path") and Path(v2_rm["path"]).exists():
                dst = rois_dir / f"{v3_key}.png"
                shutil.copy2(v2_rm["path"], dst)
                im = Image.open(dst).convert("RGB")
                if v2_rm.get("pixels_sha256") and sha256_bytes(im.tobytes()) != v2_rm["pixels_sha256"]:
                    raise RuntimeError(f"ROI pixel SHA mismatch for {orig_task_id}/{cid}/{v3_key}")
                roi_meta_map[v3_key] = {
                    "available": True,
                    "region_id": region_id,
                    "path": str(dst),
                    "width": im.width,
                    "height": im.height,
                    "crop_xyxy": v2_rm.get("crop_xyxy"),
                    "orig_wh": v2_rm.get("orig_wh"),
                    "png_sha256": sha256_file(dst),
                    "pixels_sha256": sha256_bytes(im.tobytes()),
                }
                v3_input_files.append((v3_key, str(dst)))
                if region_id in stage2_crops:
                    stage2_crops[region_id].append((cid, f"{cid} ({region_id})", im))
            else:
                reason = v2_rm.get("missing_reason") or "not_detected_or_not_applicable_in_source_crop_manifest"
                roi_meta_map[v3_key] = {
                    "available": False,
                    "region_id": region_id,
                    "missing_reason": reason,
                }
                missing_regions[v3_key] = reason
                if region_id in stage2_crops:
                    stage2_crops[region_id].append((cid, f"{cid} ({region_id})", None))

        candidates_anon[cid] = {
            "candidate_id": cid,
            "full_path": str(full_out),
            "full_sha256": full_sha,
            "full_wh": v2_cm["full_wh"],
            "rois": roi_meta_map,
            "missing_regions": missing_regions,
            "input_files": v3_input_files,
        }

    s2_1x9_dir = tdir / "stage2_boards_1x9"
    s2_3x3_dir = tdir / "stage2_boards_3x3"
    s2_1x9_dir.mkdir()
    s2_3x3_dir.mkdir()
    stage2_boards_1x9: dict[str, Any] = {}
    stage2_boards_3x3: dict[str, Any] = {}
    for dim, cols in stage2_crops.items():
        base = dim.replace(":", "_")
        b1 = build_stage2_board_1x9(
            cols, s2_1x9_dir / f"{base}_1x9.png",
            f"V3 Stage 2 (1x9) | {anon_task_id} | {dim} | 1:1 native-pixel",
        )
        b3 = build_stage2_board_3x3(
            cols, s2_3x3_dir / f"{base}_3x3.png",
            f"V3 Stage 2 (3x3) | {anon_task_id} | {dim} | 1:1 native-pixel",
        )
        stage2_boards_1x9[dim] = {"dimension": dim, "board_path": b1["path"], "columns": [c[0] for c in cols], **b1}
        stage2_boards_3x3[dim] = {"dimension": dim, "board_path": b3["path"], "columns": [c[0] for c in cols], **b3}

    (tdir / "specialist_signals.json").write_text(json.dumps(v2_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    task_manifest_anon = {
        "schema": "dual_rl_reward_v3_task_anon_v1",
        "anon_task_id": anon_task_id,
        "source_split": "v2_core_5tasks",
        "source_wh": v2_tm["source_wh"],
        "source_sha256": src_sha,
        "references": {"source_path": str(src_out), **src_face_paths},
        "read_order": read_order,
        "person_mapping": v2_tm.get("person_mapping", []),
        "candidates": candidates_anon,
        "stage2_boards_1x9": stage2_boards_1x9,
        "stage2_boards_3x3": stage2_boards_3x3,
        "specialist_available": bool(v2_spec.get("available")),
    }
    (tdir / "task_manifest_anon.json").write_text(
        json.dumps(task_manifest_anon, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    build_blind_audit_sheets_for_task(task_manifest_anon, out_root / "blind_audit_sheets" / anon_task_id)

    src_ws_parent = Path(v2_tm["source_workspace"]).parent if v2_tm.get("source_workspace") else None
    cond_dir = Path(v2_tm["cond_dir"]) if v2_tm.get("cond_dir") else None
    human_assets = _discover_human_review_assets(
        source_dir=src_ws_parent, cond_dir=cond_dir, read_order=read_order, v2_tdir=v2_tdir
    )

    private_entry = {
        "anon_task_id": anon_task_id,
        "orig_task_id": orig_task_id,
        "group_id": v2_tm["group_id"],
        "title_zh": v2_tm["title_zh"],
        "gesture_tags": v2_tm.get("gesture_tags", []),
        "resolution_note": v2_tm.get("resolution_note", ""),
        "original_prompt": v2_tm.get("original_prompt", ""),
        "v2_source_dir": str(v2_tdir),
        "v2_a1_results_dir": str(v2_root / "results/C1" / orig_task_id),
        "v2_a2_results_dir": str(v2_root / "results/C2" / orig_task_id),
        "v2_s2_gemini_dir": str(v2_root / "results/S2_gemini" / orig_task_id),
        "v2_s2_glimmer_dir": str(v2_root / "results/S2_glimmer" / orig_task_id),
        "source_split": "v2_core_5tasks",
        "human_review_assets": human_assets,
    }
    return task_manifest_anon, private_entry


def prepare_task_from_rollout_group(
    *,
    group_spec: Mapping[str, Any],
    out_root: Path,
    anon_task_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ingest a curated historical Rollout group (`judge_workspace`) into strictly anonymized V3 format.

    Supports both `roi_boards` (phase1 Rollout pool) and `roi_boxes_1000` (group-semantic-reward-rl).
    """
    src_dir = Path(group_spec["source_dir"])
    ws = src_dir / "judge_workspace"
    manifest = json.loads((ws / "manifest.json").read_text(encoding="utf-8"))
    read_order = list(manifest["read_order"])

    tdir = out_root / "dataset" / anon_task_id
    if tdir.exists():
        shutil.rmtree(tdir)
    ref_dir = tdir / "references"
    ref_dir.mkdir(parents=True)

    src_in = ws / "references/source.png"
    src_out = ref_dir / "01_source.png"
    shutil.copy2(src_in, src_out)
    src_im = Image.open(src_out).convert("RGB")
    src_sha = sha256_file(src_out)

    # Index roi_boards if present
    board_cells: dict[tuple[str, str], dict[str, Any]] = {}
    for _, cells in (manifest.get("roi_boards") or {}).items():
        for cell in cells:
            board_cells[(cell["column"], cell["region_id"])] = cell

    # Optional credit.json for source face reference_regions & specialist signals
    credit_path = src_dir / "credit.json"
    credit_data = json.loads(credit_path.read_text(encoding="utf-8")) if credit_path.exists() else {}

    src_face_paths: dict[str, str | None] = {}
    src_face_imgs: dict[str, Image.Image | None] = {}
    for pid in ("p1", "p2"):
        rid = f"{pid}:face"
        cell = board_cells.get(("SRC", rid))
        xyxy = None
        if cell and cell.get("crop_xyxy"):
            xyxy = list(cell["crop_xyxy"])
        else:
            # Fallback to credit.json reference_regions if present
            c0 = (credit_data.get("candidates") or [{}])[0]
            ref_regs = c0.get("reference_regions") or {}
            b1000 = ref_regs.get(f"{pid}_face") or ref_regs.get(rid)
            if isinstance(b1000, Sequence) and len(b1000) == 4:
                xyxy = bbox1000_to_pixels(b1000, src_im.width, src_im.height)
        if xyxy:
            crop = src_im.crop(xyxy)
            meta = save_png_lossless(crop, ref_dir / f"src_{pid}_face.png")
            src_face_paths[f"src_{pid}_face_path"] = meta["path"]
            src_face_imgs[rid] = crop
        else:
            src_face_paths[f"src_{pid}_face_path"] = None
            src_face_imgs[rid] = None

    stage2_crops: dict[str, list[tuple[str, str, Image.Image | None]]] = {
        "p1:face": [("SRC", "SRC (P1)", src_face_imgs["p1:face"])],
        "p2:face": [("SRC", "SRC (P2)", src_face_imgs["p2:face"])],
        "p1:left_hand": [],
        "p1:right_hand": [],
        "p2:left_hand": [],
        "p2:right_hand": [],
    }
    cand_manifest_by_id = {c["candidate_id"]: c for c in manifest["candidates"]}
    candidates_anon: dict[str, Any] = {}

    for cid in read_order:
        cdir = tdir / "candidates" / cid
        rois_dir = cdir / "rois"
        rois_dir.mkdir(parents=True)
        full_in = ws / f"candidates/{cid}/full.png"
        full_out = cdir / "02_candidate_full.png"
        shutil.copy2(full_in, full_out)
        full_im = Image.open(full_out).convert("RGB")
        full_sha = sha256_file(full_out)

        cm = cand_manifest_by_id[cid]
        boxes_1000 = cm.get("roi_boxes_1000") or {}
        roi_meta_map: dict[str, Any] = {}
        missing_regions: dict[str, str] = {}
        v3_input_files: list[tuple[str, str]] = [
            ("01_source", str(src_out)),
            ("02_candidate_full", str(full_out)),
        ]

        # Source faces (#03, #05)
        for pid, slot_key in (("p1", "03_src_p1_face"), ("p2", "05_src_p2_face")):
            sp = src_face_paths.get(f"src_{pid}_face_path")
            if sp and Path(sp).exists():
                dst = rois_dir / f"{slot_key}.png"
                shutil.copy2(sp, dst)
                im = Image.open(dst).convert("RGB")
                roi_meta_map[slot_key] = {
                    "available": True, "region_id": f"{pid}:src_face", "path": str(dst),
                    "width": im.width, "height": im.height,
                    "png_sha256": sha256_file(dst), "pixels_sha256": sha256_bytes(im.tobytes()),
                }
                v3_input_files.append((slot_key, str(dst)))
            else:
                reason = "source_face_crop_box_unavailable_in_historical_manifest"
                roi_meta_map[slot_key] = {"available": False, "region_id": f"{pid}:src_face", "missing_reason": reason}
                missing_regions[slot_key] = reason

        # Candidate faces, hands, interaction, lower_body
        cand_specs = [
            ("04_cand_p1_face", "p1:face", "p1_face"),
            ("06_cand_p2_face", "p2:face", "p2_face"),
            ("07_cand_p1_left_hand", "p1:left_hand", "p1_left_hand"),
            ("08_cand_p1_right_hand", "p1:right_hand", "p1_right_hand"),
            ("09_cand_p2_left_hand", "p2:left_hand", "p2_left_hand"),
            ("10_cand_p2_right_hand", "p2:right_hand", "p2_right_hand"),
            ("11_cand_interaction", "p1_p2:interaction", "interaction"),
            ("12_cand_lower_body", "lower_body", "lower_body"),
        ]
        for slot_key, rid, box_key in cand_specs:
            xyxy = None
            cell = board_cells.get((cid, rid))
            if cell and cell.get("crop_xyxy"):
                xyxy = list(cell["crop_xyxy"])
            elif boxes_1000.get(box_key) is not None:
                xyxy = bbox1000_to_pixels(boxes_1000[box_key], full_im.width, full_im.height)
            elif box_key == "lower_body":
                xyxy = bbox1000_to_pixels([0, 520, 1000, 1000], full_im.width, full_im.height)

            if xyxy:
                crop = full_im.crop(xyxy)
                meta = save_png_lossless(crop, rois_dir / f"{slot_key}.png")
                meta.update(available=True, region_id=rid, crop_xyxy=xyxy, orig_wh=list(full_im.size))
                roi_meta_map[slot_key] = meta
                v3_input_files.append((slot_key, meta["path"]))
                if rid in stage2_crops:
                    stage2_crops[rid].append((cid, f"{cid} ({rid})", crop))
            else:
                reason = "not_detected_or_not_applicable_in_historical_rollout"
                roi_meta_map[slot_key] = {"available": False, "region_id": rid, "missing_reason": reason}
                missing_regions[slot_key] = reason
                if rid in stage2_crops:
                    stage2_crops[rid].append((cid, f"{cid} ({rid})", None))

        # Re-order input_files strictly by slot number 01..12
        v3_input_files.sort(key=lambda x: x[0])
        candidates_anon[cid] = {
            "candidate_id": cid,
            "full_path": str(full_out),
            "full_sha256": full_sha,
            "full_wh": list(full_im.size),
            "rois": roi_meta_map,
            "missing_regions": missing_regions,
            "input_files": v3_input_files,
        }

    s2_1x9_dir = tdir / "stage2_boards_1x9"
    s2_3x3_dir = tdir / "stage2_boards_3x3"
    s2_1x9_dir.mkdir()
    s2_3x3_dir.mkdir()
    stage2_boards_1x9, stage2_boards_3x3 = {}, {}
    for dim, cols in stage2_crops.items():
        base = dim.replace(":", "_")
        b1 = build_stage2_board_1x9(cols, s2_1x9_dir / f"{base}_1x9.png", f"V3 Stage 2 (1x9) | {anon_task_id} | {dim} | 1:1 native-pixel")
        b3 = build_stage2_board_3x3(cols, s2_3x3_dir / f"{base}_3x3.png", f"V3 Stage 2 (3x3) | {anon_task_id} | {dim} | 1:1 native-pixel")
        stage2_boards_1x9[dim] = {"dimension": dim, "board_path": b1["path"], "columns": [c[0] for c in cols], **b1}
        stage2_boards_3x3[dim] = {"dimension": dim, "board_path": b3["path"], "columns": [c[0] for c in cols], **b3}

    # Specialist signals if present in credit.json + candidate_mapping.json
    spec_out: dict[str, Any] = {"available": False, "by_cid": {}}
    mp_path = src_dir / "private/candidate_mapping.json"
    if credit_data and mp_path.exists():
        mp = json.loads(mp_path.read_text(encoding="utf-8")).get("mapping", {})
        by_idx = {int(r["candidate"]): r for r in credit_data.get("candidates", []) if "candidate" in r}
        by_cid = {}
        for cid, info in sorted(mp.items()):
            row = by_idx.get(int(info["true_index"]))
            if not row:
                continue
            fhs = row.get("face_hand_scores") or {}
            by_cid[cid] = {
                "true_index": int(info["true_index"]),
                "face_cosine_mapped_01": {
                    "p1:face": (fhs.get("p1:face") or {}).get("cosine"),
                    "p2:face": (fhs.get("p2:face") or {}).get("cosine"),
                },
                "hand_gesture_01": {
                    r: (fhs.get(r) or {}).get("gesture") for r in proto.HAND_REGIONS
                },
            }
        spec_out = {"available": bool(by_cid), "source": str(credit_path), "by_cid": by_cid}
    (tdir / "specialist_signals.json").write_text(json.dumps(spec_out, ensure_ascii=False, indent=2), encoding="utf-8")

    task_manifest_anon = {
        "schema": "dual_rl_reward_v3_task_anon_v1",
        "anon_task_id": anon_task_id,
        "source_split": "hard_sample_pool",
        "source_wh": list(src_im.size),
        "source_sha256": src_sha,
        "references": {"source_path": str(src_out), **src_face_paths},
        "read_order": read_order,
        "person_mapping": manifest.get("person_mapping", []),
        "candidates": candidates_anon,
        "stage2_boards_1x9": stage2_boards_1x9,
        "stage2_boards_3x3": stage2_boards_3x3,
        "specialist_available": bool(spec_out["available"]),
    }
    (tdir / "task_manifest_anon.json").write_text(
        json.dumps(task_manifest_anon, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    build_blind_audit_sheets_for_task(task_manifest_anon, out_root / "blind_audit_sheets" / anon_task_id)

    task_md = (ws / "task.md").read_text(encoding="utf-8", errors="replace") if (ws / "task.md").exists() else ""
    orig_prompt = task_md.split("## 原始编辑指令", 1)[1].split("## 适用评价区域", 1)[0].strip() if "## 原始编辑指令" in task_md else ""
    cond_dir = Path(group_spec["cond_dir"]) if group_spec.get("cond_dir") else None
    human_assets = _discover_human_review_assets(source_dir=src_dir, cond_dir=cond_dir, read_order=read_order)

    private_entry = {
        "anon_task_id": anon_task_id,
        "orig_task_id": group_spec.get("orig_task_id") or src_dir.name,
        "group_id": manifest.get("group_id", src_dir.name),
        "title_zh": group_spec.get("title_zh") or f"困难样本组({src_dir.name})",
        "target_categories": group_spec.get("target_categories", []),
        "gesture_tags": group_spec.get("gesture_tags", []),
        "original_prompt": orig_prompt,
        "source_dir": str(src_dir),
        "source_split": "hard_sample_pool",
        "human_review_assets": human_assets,
    }
    return task_manifest_anon, private_entry


def scan_historical_rollout_pool(pool_root: Path) -> dict[str, Any]:
    """Read-only inventory of historical Rollout groups to assist blind hard-sample selection."""
    idx_path = pool_root / "index.jsonl"
    if not idx_path.exists():
        return {"available": False, "reason": f"Missing {idx_path}", "groups": []}

    groups = []
    for line in idx_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        p = Path(row["path"])
        rel = str(p).split("Rollout数据池/")[-1]
        rr = p / "judge_results/response_raw.json"
        cp = p / "credit.json"
        error_counts: dict[str, int] = {}
        det_not_two: list[int] = []
        body_flags = 0

        if rr.exists():
            d = json.loads(rr.read_text(encoding="utf-8"))
            for c in d.get("candidates", []):
                bd = c.get("body_diagnosis") or {}
                if bd.get("person_count_correct") is False or bd.get("severe_anatomy_defect") is True:
                    body_flags += 1
                for reg in c.get("regions", []):
                    et = reg.get("error_type", "none")
                    if et != "none":
                        error_counts[et] = error_counts.get(et, 0) + 1
        if cp.exists():
            cd = json.loads(cp.read_text(encoding="utf-8"))
            for c in cd.get("candidates", []):
                n_det = len((c.get("pose_detections") or {}).get("people", []))
                if n_det != 2:
                    det_not_two.append(int(c["candidate"]))

        groups.append({
            "rel_path": rel,
            "abs_path": str(p),
            "condition_name": p.name,
            "status": row.get("status"),
            "hw": (row.get("binding") or {}).get("hw"),
            "body_diagnosis_flags": body_flags,
            "pose_det_not_two_candidates": det_not_two,
            "historical_error_counts": error_counts,
        })

    return {
        "available": True,
        "pool_root": str(pool_root),
        "total_groups": len(groups),
        "recommended_hard_categories": HARD_SAMPLE_CATEGORIES,
        "groups": groups,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare anonymized V3 visual quality & finger-separation dataset.")
    ap.add_argument("--v2-root", type=Path, default=DEFAULT_V2_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--rollout-pool", type=Path, default=DEFAULT_ROLLOUT_POOL)
    ap.add_argument("--hard-spec", type=Path, default=None, help="JSON spec of curated hard-sample rollout groups (Task_006+)")
    ap.add_argument("--scan-hard-pool", action="store_true")
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.scan_hard_pool:
        inv = scan_historical_rollout_pool(args.rollout_pool)
        out_p = args.out_root / "data/hard_pool_inventory.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Wrote hard-sample pool inventory ({inv.get('total_groups', 0)} groups): {out_p}", flush=True)
        return

    anon_index: dict[str, Any] = {
        "schema": "dual_rl_reward_v3_dataset_anon_index_v1",
        "out_root": str(args.out_root),
        "tasks": [],
    }
    private_map: dict[str, Any] = {
        "schema": "dual_rl_reward_v3_private_anonymization_map_v1",
        "warning": "PRIVATE METADATA ONLY — NEVER PASS TO ANY VISUAL SCORING MODEL.",
        "v2_root": str(args.v2_root),
        "by_anon_id": {},
        "by_orig_id": {},
    }

    # 1. Core 5 V2 tasks (Task_001 .. Task_005)
    for orig_tid, anon_tid in V2_TASK_ANON_MAP:
        tm_anon, priv = prepare_task_from_v2(
            v2_root=args.v2_root, out_root=args.out_root, orig_task_id=orig_tid, anon_task_id=anon_tid
        )
        anon_index["tasks"].append({
            "anon_task_id": anon_tid,
            "source_split": "v2_core_5tasks",
            "source_wh": tm_anon["source_wh"],
            "n_candidates": len(tm_anon["read_order"]),
            "input_image_counts": {cid: len(c["input_files"]) for cid, c in tm_anon["candidates"].items()},
            "specialist_available": tm_anon["specialist_available"],
            "manifest_path": str(args.out_root / "dataset" / anon_tid / "task_manifest_anon.json"),
        })
        private_map["by_anon_id"][anon_tid] = priv
        private_map["by_orig_id"][orig_tid] = priv
        print(f"[OK] {anon_tid} (V2 core {orig_tid}): imgs={set(len(c['input_files']) for c in tm_anon['candidates'].values())}", flush=True)

    # 2. Curated hard-sample rollout groups (Task_006+)
    if args.hard_spec and args.hard_spec.exists():
        hspec = json.loads(args.hard_spec.read_text(encoding="utf-8"))
        for idx_i, gspec in enumerate(hspec.get("groups", []), start=6):
            anon_tid = gspec.get("anon_task_id") or f"Task_{idx_i:03d}"
            tm_anon, priv = prepare_task_from_rollout_group(
                group_spec=gspec, out_root=args.out_root, anon_task_id=anon_tid
            )
            anon_index["tasks"].append({
                "anon_task_id": anon_tid,
                "source_split": "hard_sample_pool",
                "source_wh": tm_anon["source_wh"],
                "n_candidates": len(tm_anon["read_order"]),
                "input_image_counts": {cid: len(c["input_files"]) for cid, c in tm_anon["candidates"].items()},
                "specialist_available": tm_anon["specialist_available"],
                "manifest_path": str(args.out_root / "dataset" / anon_tid / "task_manifest_anon.json"),
            })
            private_map["by_anon_id"][anon_tid] = priv
            private_map["by_orig_id"][priv["orig_task_id"]] = priv
            print(f"[OK] {anon_tid} (hard_pool {priv['orig_task_id']}): imgs={set(len(c['input_files']) for c in tm_anon['candidates'].values())}", flush=True)

    (args.out_root / "dataset/index_anon.json").write_text(
        json.dumps(anon_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    priv_dir = args.out_root / "private"
    priv_dir.mkdir(parents=True, exist_ok=True)
    (priv_dir / "task_anonymization_map.json").write_text(
        json.dumps(private_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    data_dir = args.out_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    inv = scan_historical_rollout_pool(args.rollout_pool)
    (data_dir / "hard_pool_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"V3 dataset preparation complete ({len(anon_index['tasks'])} tasks): {args.out_root / 'dataset/index_anon.json'}", flush=True)


if __name__ == "__main__":
    main()
