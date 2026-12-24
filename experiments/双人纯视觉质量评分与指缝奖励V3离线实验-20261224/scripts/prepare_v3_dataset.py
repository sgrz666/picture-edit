#!/usr/bin/env python3
"""Prepare anonymized V3 offline visual quality & finger-separation benchmark dataset.

Key V3 invariants:
1. Reuses V2's 5 locked tasks (40 candidates) with byte-verified native-pixel crops.
2. Completely strips target skeleton B (`target_pose.png`), editing prompt, gesture tags,
   and action-bearing task names from all model-facing directories, filenames, board headers,
   and manifests (`T1_double_v_1345` -> `Task_001`, etc.).
3. Exact 12-image slot numbering (01_source .. 12_cand_lower_body). Never fabricates missing ROIs;
   records explicit `missing_reason`.
4. Builds BOTH 1x9 horizontal AND compact 3x3 native-pixel Stage 2 comparison boards (1:1 lossless,
   zero rescaling, byte-verified) with anonymized headers (`Task_001 | p1:face`).
5. Supports optional hard-sample group ingestion from historical Rollout pools (`--hard-spec`) and
   a read-only pool inventory scanner (`--scan-hard-pool`) plus blind-annotation template generation
   BEFORE any model scoring occurs.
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

# Deterministic mapping of the 5 V2 benchmark tasks to anonymized IDs
V2_TASK_ANON_MAP: list[tuple[str, str]] = [
    ("T1_double_v_1345", "Task_001"),
    ("T2_open_palm_bouquet_164", "Task_002"),
    ("T3_crossed_arms_occl_180", "Task_003"),
    ("T4_grip_shoulder_wrap_089", "Task_004"),
    ("T5_point_fist_palm_325", "Task_005"),
]

# Map V2 ROI slot keys -> V3 12-image slot keys (target_pose removed, shifted down by 1)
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
    """Build a compact 3x3 1:1 native-pixel comparison board (ZERO rescaling, byte-verified).

    Eliminates V2's ~9:1 ultra-wide aspect ratio distortion on faces/hands while preserving
    every single pixel identically.
    """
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
    """Build a Stage 2 board containing ONLY surviving (non-eliminated) candidates."""
    anon_tid = task_manifest_anon["anon_task_id"]
    is_face = dimension.endswith(":face")
    cols: list[tuple[str, str, Image.Image | None]] = []

    if is_face:
        pid = dimension.split(":")[0]
        src_key = "03_src_p1_face" if pid == "p1" else "05_src_p2_face"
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

    # Copy Source A ONLY — NEVER copy target_pose.png!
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
                # Byte-verify pixels match V2 lossless crop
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

        if len(v3_input_files) > 12:
            raise RuntimeError(f"Expected <= 12 V3 input images, got {len(v3_input_files)}")

        candidates_anon[cid] = {
            "candidate_id": cid,
            "full_path": str(full_out),
            "full_sha256": full_sha,
            "full_wh": v2_cm["full_wh"],
            "rois": roi_meta_map,
            "missing_regions": missing_regions,
            "input_files": v3_input_files,
        }

    # Build BOTH 1x9 and compact 3x3 anonymized Stage 2 boards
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

    # Copy frozen specialist signals (SDPose gesture + glintr100 cosine — kept separate from VLM input)
    (tdir / "specialist_signals.json").write_text(json.dumps(v2_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    # Anonymized model-facing manifest (ZERO action metadata, ZERO original prompt, ZERO target_pose!)
    task_manifest_anon = {
        "schema": "dual_rl_reward_v3_task_anon_v1",
        "anon_task_id": anon_task_id,
        "source_wh": v2_tm["source_wh"],
        "source_sha256": src_sha,
        "references": {
            "source_path": str(src_out),
            **src_face_paths,
        },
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

    # Private mapping record (NEVER exposed to models; used only for leakage audit, V2 baseline link & HTML)
    private_entry = {
        "anon_task_id": anon_task_id,
        "orig_task_id": orig_task_id,
        "group_id": v2_tm["group_id"],
        "title_zh": v2_tm["title_zh"],
        "gesture_tags": v2_tm.get("gesture_tags", []),
        "resolution_note": v2_tm.get("resolution_note", ""),
        "original_prompt": v2_tm.get("original_prompt", ""),
        "v2_source_dir": str(v2_tdir),
        "v2_target_pose_path": str(v2_tdir / "references/target_pose.png"),
        "v2_a1_results_dir": str(v2_root / "results/C1" / orig_task_id),
        "v2_a2_results_dir": str(v2_root / "results/C2" / orig_task_id),
        "v2_s2_gemini_dir": str(v2_root / "results/S2_gemini" / orig_task_id),
        "v2_s2_glimmer_dir": str(v2_root / "results/S2_glimmer" / orig_task_id),
        "source_split": "v2_core_5tasks",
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


def build_blind_annotation_template() -> dict[str, Any]:
    """Generate an empty blind-annotation schema to fill BEFORE any V3 model scoring runs."""
    return {
        "schema": "v3_blind_visual_reference_v1",
        "protocol_note": (
            "所有困难样本与指缝标注必须在查看任何 V3 模型评分结果之前独立完成；"
            "严禁根据模型输出事后修改真值。"
        ),
        "hard_sample_categories": HARD_SAMPLE_CATEGORIES,
        "finger_separation_labels": [
            "natural_separated",     # 4/3: 自然分离
            "normal_closed_fingers", # 正常并指（不应误判为粘连，误判率目标 <= 10%）
            "narrow_adhesion",       # 2: 指缝异常狭窄/明显粘连（召回率目标 >= 85%）
            "fused_fingers",         # 1/0: 确认手指融合/成块（局部严重错误，召回率目标 >= 85%）
            "unassessable_occluded", # null: 握拳/握持/遮挡/证据不足，不可评价
        ],
        "whole_body_labels": [
            "normal_body",           # 正常人体结构（不应淘汰）
            "local_only_defect",     # 仅局部脸/手错误（不应整张淘汰）
            "confirmed_whole_body_deformity",  # 多脸/多余肢体/残留肢体/异常身体融合（必须整张淘汰）
            "unassessable_body",     # 无法可靠判断
        ],
        "tasks": {},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare anonymized V3 visual quality & finger-separation dataset.")
    ap.add_argument("--v2-root", type=Path, default=DEFAULT_V2_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--rollout-pool", type=Path, default=DEFAULT_ROLLOUT_POOL)
    ap.add_argument("--scan-hard-pool", action="store_true", help="Only scan historical Rollout pool and emit inventory.")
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

    for orig_tid, anon_tid in V2_TASK_ANON_MAP:
        tm_anon, priv = prepare_task_from_v2(
            v2_root=args.v2_root,
            out_root=args.out_root,
            orig_task_id=orig_tid,
            anon_task_id=anon_tid,
        )
        anon_index["tasks"].append({
            "anon_task_id": anon_tid,
            "source_wh": tm_anon["source_wh"],
            "n_candidates": len(tm_anon["read_order"]),
            "input_image_counts": {cid: len(c["input_files"]) for cid, c in tm_anon["candidates"].items()},
            "specialist_available": tm_anon["specialist_available"],
            "manifest_path": str(args.out_root / "dataset" / anon_tid / "task_manifest_anon.json"),
        })
        private_map["by_anon_id"][anon_tid] = priv
        private_map["by_orig_id"][orig_tid] = priv
        aspect_1x9 = tm_anon["stage2_boards_1x9"]["p1:face"]["aspect_ratio"]
        aspect_3x3 = tm_anon["stage2_boards_3x3"]["p1:face"]["aspect_ratio"]
        print(
            f"[OK] {anon_tid} (from {orig_tid}): wh={tm_anon['source_wh']}, "
            f"imgs={set(len(c['input_files']) for c in tm_anon['candidates'].values())}, "
            f"face_board_aspect 1x9={aspect_1x9} vs 3x3={aspect_3x3}",
            flush=True,
        )

    (args.out_root / "dataset/index_anon.json").write_text(
        json.dumps(anon_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    priv_dir = args.out_root / "private"
    priv_dir.mkdir(parents=True, exist_ok=True)
    (priv_dir / "task_anonymization_map.json").write_text(
        json.dumps(private_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Also emit hard-pool inventory & blank blind-annotation template
    data_dir = args.out_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    inv = scan_historical_rollout_pool(args.rollout_pool)
    (data_dir / "hard_pool_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    tmpl_p = data_dir / "hard_samples_blind_annotation_template.json"
    if not tmpl_p.exists():
        tmpl_p.write_text(json.dumps(build_blind_annotation_template(), ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"V3 dataset preparation complete: {args.out_root / 'dataset/index_anon.json'}", flush=True)


if __name__ == "__main__":
    main()
