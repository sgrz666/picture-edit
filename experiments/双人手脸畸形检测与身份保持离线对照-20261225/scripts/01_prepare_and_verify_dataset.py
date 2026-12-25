#!/usr/bin/env python3
"""Verify V3 frozen dataset (80 full, 320 hands, 160 faces), build opaque anonymous manifests,
generate deterministic JPEG copies for HADM, and build blind contact sheets for face/hand audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import PIL
from PIL import Image, ImageDraw, ImageFont

EXPECTED_INDEX_SHA = "9ad5d93e0bc7829e6ac32ed0ec4fb2d4145dd132d8e592c934cc3b601ad2b852"
EXPECTED_BLIND_REF_SHA = "3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4"

PILOT_TASKS = {"Task_002", "Task_007"}
SMOKE_CANDIDATES = {
    ("Task_002", "C01"),
    ("Task_002", "C03"),
    ("Task_007", "C01"),
}

ROI_SLOTS = [
    ("04_cand_p1_face", "p1:face", "face"),
    ("06_cand_p2_face", "p2:face", "face"),
    ("07_cand_p1_left_hand", "p1:left_hand", "hand"),
    ("08_cand_p1_right_hand", "p1:right_hand", "hand"),
    ("09_cand_p2_left_hand", "p2:left_hand", "hand"),
    ("10_cand_p2_right_hand", "p2:right_hand", "hand"),
]

SRC_FACE_SLOTS = [
    ("03_src_p1_face", "p1:src_face"),
    ("05_src_p2_face", "p2:src_face"),
]

JPEG_PARAMS = {
    "format": "JPEG",
    "quality": 95,
    "subsampling": 0,
    "optimize": False,
    "progressive": False,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_rgb_pixels(img: Image.Image) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def box_iou(a: list[int | float], b: list[int | float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def ensure_jpg(src_png: Path, dst_jpg: Path) -> tuple[str, list[int]]:
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_png) as im:
        rgb = im.convert("RGB")
        wh = [rgb.width, rgb.height]
        if not dst_jpg.exists():
            tmp = dst_jpg.with_suffix(".jpg.tmp")
            rgb.save(tmp, **JPEG_PARAMS)
            os.replace(tmp, dst_jpg)
    return sha256_file(dst_jpg), wh


def load_historical_sdg_shas(sdg_manifest: Path) -> set[str]:
    if not sdg_manifest.is_file():
        return set()
    data = json.loads(sdg_manifest.read_text(encoding="utf-8"))
    shas: set[str] = set()
    for grp in data.get("groups", []):
        for cand in grp.get("candidates", []):
            if cand.get("sha256"):
                shas.add(cand["sha256"])
    return shas


def make_contact_sheets(
    items: list[dict[str, Any]],
    out_dir: Path,
    prefix: str,
    tile_size: int = 256,
    cols: int = 4,
    rows: int = 4,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    header_h = 28
    cell_w = tile_size
    cell_h = tile_size + header_h
    sheets_meta: list[dict[str, Any]] = []
    for s_idx in range(0, len(items), per_sheet):
        chunk = items[s_idx : s_idx + per_sheet]
        sheet_num = s_idx // per_sheet + 1
        canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        labels = []
        for idx, rec in enumerate(chunk):
            r, c = divmod(idx, cols)
            x0, y0 = c * cell_w, r * cell_h
            with Image.open(rec["png_path"]) as im:
                rgb = im.convert("RGB")
                orig_wh = (rgb.width, rgb.height)
                # Preserve aspect ratio with letterbox padding; upscale tiny crops softly only for sheet view
                scale = min(tile_size / max(1, rgb.width), tile_size / max(1, rgb.height))
                nw = max(1, int(round(rgb.width * scale)))
                nh = max(1, int(round(rgb.height * scale)))
                resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            px = x0 + (tile_size - nw) // 2
            py = y0 + header_h + (tile_size - nh) // 2
            canvas.paste(resized, (px, py))
            tag = f"{rec['sheet_label']} ({orig_wh[0]}x{orig_wh[1]})"
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_h - 1], fill=(40, 42, 50))
            draw.text((x0 + 6, y0 + 6), tag, fill=(240, 240, 245))
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(80, 84, 96))
            labels.append({"sheet_label": rec["sheet_label"], "anon_id": rec["anon_id"]})
        out_path = out_dir / f"{prefix}_sheet_{sheet_num:02d}.png"
        canvas.save(out_path, format="PNG")
        sheets_meta.append(
            {
                "sheet": out_path.name,
                "path": str(out_path),
                "sha256": sha256_file(out_path),
                "count": len(chunk),
                "items": labels,
            }
        )
    return sheets_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--v3-root",
        type=Path,
        default=Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224"),
    )
    parser.add_argument(
        "--exp-root",
        type=Path,
        default=Path("/data/shangguanrz/pic-edit-experiments/RL/双人手脸畸形检测与身份保持离线对照-20261225"),
    )
    parser.add_argument(
        "--hist-sdg-manifest",
        type=Path,
        default=Path(
            "/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl/sdg-vs-gemini-20261218T133535Z/full-4096-20261218T1631Z/manifest.json"
        ),
    )
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    v3 = args.v3_root.resolve()
    exp = args.exp_root.resolve()
    (exp / "data").mkdir(parents=True, exist_ok=True)
    (exp / "private").mkdir(parents=True, exist_ok=True)
    (exp / "cache_jpg").mkdir(parents=True, exist_ok=True)

    index_path = v3 / "dataset/index_anon.json"
    blind_ref_path = v3 / "data/v3_blind_visual_reference.json"
    index_sha = sha256_file(index_path)
    blind_ref_sha = sha256_file(blind_ref_path)
    assert index_sha == EXPECTED_INDEX_SHA, f"index_anon SHA mismatch: {index_sha}"
    assert blind_ref_sha == EXPECTED_BLIND_REF_SHA, f"blind_ref SHA mismatch: {blind_ref_sha}"

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    hist_sdg_shas = load_historical_sdg_shas(args.hist_sdg_manifest)

    raw_items: list[dict[str, Any]] = []
    full_shas: dict[str, str] = {}
    missing_src_faces: list[dict[str, Any]] = []
    avail_src_faces: list[dict[str, Any]] = []
    hist_overlaps: list[dict[str, Any]] = []
    roi_audit_flags: list[dict[str, Any]] = []

    task_summaries: list[dict[str, Any]] = []
    for t_entry in index_data["tasks"]:
        tid = t_entry["anon_task_id"]
        stage = "pilot16" if tid in PILOT_TASKS else "rest64"
        t_manifest_path = Path(t_entry["manifest_path"])
        t_manifest = json.loads(t_manifest_path.read_text(encoding="utf-8"))
        cands = t_manifest["candidates"]
        assert len(cands) == 8, f"{tid} expected 8 candidates, got {len(cands)}"
        t_overlap_cnt = 0
        t_missing_src = 0

        for cid in t_manifest["read_order"]:
            c = cands[cid]
            full_path = Path(c["full_path"])
            assert full_path.is_file(), f"Missing full image: {full_path}"
            actual_full_sha = sha256_file(full_path)
            assert actual_full_sha == c["full_sha256"], f"SHA mismatch on {tid} {cid} full"
            with Image.open(full_path) as im:
                fw, fh = im.size
            assert [fw, fh] == c["full_wh"], f"WH mismatch on {tid} {cid} full: {[fw, fh]} vs {c['full_wh']}"
            assert actual_full_sha not in full_shas, f"Duplicate full image SHA: {tid} {cid} vs {full_shas[actual_full_sha]}"
            full_shas[actual_full_sha] = f"{tid}:{cid}"

            in_hist = actual_full_sha in hist_sdg_shas
            if in_hist:
                t_overlap_cnt += 1
                hist_overlaps.append({"task_id": tid, "candidate_id": cid, "full_sha256": actual_full_sha})

            # Verify source face slots
            for src_key, src_region in SRC_FACE_SLOTS:
                sroi = c["rois"].get(src_key, {})
                if sroi.get("available"):
                    sp = Path(sroi["path"])
                    assert sp.is_file(), f"Missing available src face {sp}"
                    avail_src_faces.append({"task_id": tid, "candidate_id": cid, "region_id": src_region, "path": str(sp), "png_sha256": sha256_file(sp)})
                else:
                    t_missing_src += 1
                    missing_src_faces.append({"task_id": tid, "candidate_id": cid, "region_id": src_region})

            # Full image item
            raw_items.append(
                {
                    "task_id": tid,
                    "candidate_id": cid,
                    "stage": stage,
                    "is_smoke": (tid, cid) in SMOKE_CANDIDATES,
                    "input_kind": "full",
                    "region_id": "full",
                    "roi_key": "02_candidate_full",
                    "png_path": str(full_path),
                    "png_sha256": actual_full_sha,
                    "full_sha256": actual_full_sha,
                    "width": fw,
                    "height": fh,
                    "crop_xyxy": [0, 0, fw, fh],
                    "orig_wh": [fw, fh],
                    "in_hist_sdg_40": in_hist,
                }
            )

            # Verify 4 hands + 2 faces
            hand_boxes: dict[str, list[int]] = {}
            face_boxes: dict[str, list[int]] = {}
            for roi_key, region_id, kind in ROI_SLOTS:
                roi = c["rois"][roi_key]
                assert roi.get("available"), f"Candidate ROI unavailable: {tid} {cid} {roi_key}"
                assert roi["region_id"] == region_id
                rp = Path(roi["path"])
                assert rp.is_file(), f"Missing ROI file: {rp}"
                actual_png_sha = sha256_file(rp)
                assert actual_png_sha == roi["png_sha256"], f"ROI png_sha mismatch: {tid} {cid} {roi_key}"
                with Image.open(rp) as rim:
                    rw, rh = rim.size
                    actual_pix_sha = sha256_rgb_pixels(rim)
                assert rw == roi["width"] and rh == roi["height"], f"ROI size mismatch: {tid} {cid} {roi_key}"
                if roi.get("pixels_sha256"):
                    assert actual_pix_sha == roi["pixels_sha256"], f"ROI pixels_sha mismatch: {tid} {cid} {roi_key}"
                xyxy = roi["crop_xyxy"]
                assert len(xyxy) == 4 and 0 <= xyxy[0] < xyxy[2] <= fw and 0 <= xyxy[1] < xyxy[3] <= fh, (
                    f"ROI crop_xyxy out of bounds: {tid} {cid} {roi_key} {xyxy} in {[fw, fh]}"
                )
                assert xyxy[2] - xyxy[0] == rw and xyxy[3] - xyxy[1] == rh, (
                    f"ROI crop_xyxy span != image size: {tid} {cid} {roi_key}"
                )
                # Audit flags: edge touch, tiny crop, extreme aspect ratio
                flags = []
                if xyxy[0] <= 2 or xyxy[1] <= 2 or xyxy[2] >= fw - 2 or xyxy[3] >= fh - 2:
                    flags.append("touches_image_border")
                if min(rw, rh) < 48:
                    flags.append("small_crop_lt_48px")
                aspect = max(rw, rh) / max(1, min(rw, rh))
                if aspect >= 2.2:
                    flags.append(f"elongated_aspect_{aspect:.2f}")
                if flags:
                    roi_audit_flags.append(
                        {"task_id": tid, "candidate_id": cid, "region_id": region_id, "crop_xyxy": xyxy, "wh": [rw, rh], "flags": flags}
                    )
                if kind == "hand":
                    hand_boxes[region_id] = xyxy
                else:
                    face_boxes[region_id] = xyxy

                raw_items.append(
                    {
                        "task_id": tid,
                        "candidate_id": cid,
                        "stage": stage,
                        "is_smoke": (tid, cid) in SMOKE_CANDIDATES,
                        "input_kind": kind,
                        "region_id": region_id,
                        "roi_key": roi_key,
                        "png_path": str(rp),
                        "png_sha256": actual_png_sha,
                        "full_sha256": actual_full_sha,
                        "width": rw,
                        "height": rh,
                        "crop_xyxy": xyxy,
                        "orig_wh": [fw, fh],
                        "in_hist_sdg_40": in_hist,
                    }
                )

            # Check cross-slot overlaps (hands & faces)
            h_keys = list(hand_boxes.keys())
            for i in range(len(h_keys)):
                for j in range(i + 1, len(h_keys)):
                    ov = box_iou(hand_boxes[h_keys[i]], hand_boxes[h_keys[j]])
                    if ov >= 0.35:
                        roi_audit_flags.append(
                            {
                                "task_id": tid,
                                "candidate_id": cid,
                                "region_id": f"{h_keys[i]}__vs__{h_keys[j]}",
                                "overlap_iou": round(ov, 4),
                                "flags": ["high_hand_overlap_iou_ge_0.35"],
                            }
                        )
            f_iou = box_iou(face_boxes["p1:face"], face_boxes["p2:face"])
            if f_iou >= 0.25:
                roi_audit_flags.append(
                    {
                        "task_id": tid,
                        "candidate_id": cid,
                        "region_id": "p1:face__vs__p2:face",
                        "overlap_iou": round(f_iou, 4),
                        "flags": ["high_face_overlap_iou_ge_0.25"],
                    }
                )

        task_summaries.append(
            {
                "task_id": tid,
                "stage": stage,
                "source_split": t_entry["source_split"],
                "source_wh": t_entry["source_wh"],
                "n_candidates": 8,
                "hist_sdg_overlap_count": t_overlap_cnt,
                "missing_src_face_slots": t_missing_src,
            }
        )

    assert len(full_shas) == 80, f"Expected 80 unique full images, got {len(full_shas)}"
    n_full = sum(1 for x in raw_items if x["input_kind"] == "full")
    n_hand = sum(1 for x in raw_items if x["input_kind"] == "hand")
    n_face = sum(1 for x in raw_items if x["input_kind"] == "face")
    assert (n_full, n_hand, n_face) == (80, 320, 160), f"Unexpected counts: {(n_full, n_hand, n_face)}"
    assert len(missing_src_faces) == 32, f"Expected 32 missing src face slots, got {len(missing_src_faces)}"
    if hist_sdg_shas:
        assert len(hist_overlaps) == 8, f"Expected 8 historical SDG overlaps, got {len(hist_overlaps)}"

    # Assign deterministic shuffled opaque IDs so inference workers see NO task/candidate/region info
    rng = random.Random(args.seed)
    indices = list(range(len(raw_items)))
    rng.shuffle(indices)
    id_map = {orig_i: f"INP_{rank + 1:04d}" for rank, orig_i in enumerate(indices)}

    private_mapping: dict[str, Any] = {}
    anon_all: list[dict[str, Any]] = []
    anon_full: list[dict[str, Any]] = []
    anon_pilot_all: list[dict[str, Any]] = []
    anon_pilot_full: list[dict[str, Any]] = []
    anon_smoke_all: list[dict[str, Any]] = []
    anon_smoke_full: list[dict[str, Any]] = []

    jpg_dir = exp / "cache_jpg"
    for orig_i, rec in enumerate(raw_items):
        anon_id = id_map[orig_i]
        jpg_path = jpg_dir / f"{anon_id}.jpg"
        jpg_sha, jwh = ensure_jpg(Path(rec["png_path"]), jpg_path)
        assert jwh == [rec["width"], rec["height"]]

        # Also create opaque PNG symlink so even the filepath reveals NO task/candidate/part name
        png_link_dir = exp / "cache_png_anon"
        png_link_dir.mkdir(parents=True, exist_ok=True)
        png_link = png_link_dir / f"{anon_id}.png"
        if not png_link.exists():
            os.symlink(rec["png_path"], png_link)

        public_entry = {
            "anon_id": anon_id,
            "stage": rec["stage"],
            "png_path": str(png_link),
            "jpg_path": str(jpg_path),
            "png_sha256": rec["png_sha256"],
            "jpg_sha256": jpg_sha,
            "width": rec["width"],
            "height": rec["height"],
        }
        private_entry = {
            **rec,
            "anon_id": anon_id,
            "anon_png_link": str(png_link),
            "jpg_path": str(jpg_path),
            "jpg_sha256": jpg_sha,
        }
        private_mapping[anon_id] = private_entry
        anon_all.append(public_entry)
        if rec["input_kind"] == "full":
            anon_full.append(public_entry)
        if rec["stage"] == "pilot16":
            anon_pilot_all.append(public_entry)
            if rec["input_kind"] == "full":
                anon_pilot_full.append(public_entry)
        if rec["is_smoke"]:
            anon_smoke_all.append(public_entry)
            if rec["input_kind"] == "full":
                anon_smoke_full.append(public_entry)

    # Sort public manifests strictly by anon_id (opaque shuffled order)
    for lst in (anon_all, anon_full, anon_pilot_all, anon_pilot_full, anon_smoke_all, anon_smoke_full):
        lst.sort(key=lambda x: x["anon_id"])

    # Build blind contact sheets for faces (160) & hands (320) using opaque labels F001..F160 / H001..H320
    face_records = [private_mapping[e["anon_id"]] for e in anon_all if private_mapping[e["anon_id"]]["input_kind"] == "face"]
    for idx, r in enumerate(face_records, 1):
        r["sheet_label"] = f"F{idx:03d}"
    face_sheets = make_contact_sheets(face_records, exp / "data/blind_sheets/faces", "faces", tile_size=256, cols=4, rows=4)

    hand_records = [private_mapping[e["anon_id"]] for e in anon_all if private_mapping[e["anon_id"]]["input_kind"] == "hand"]
    for idx, r in enumerate(hand_records, 1):
        r["sheet_label"] = f"H{idx:03d}"
    hand_sheets = make_contact_sheets(hand_records, exp / "data/blind_sheets/hands", "hands", tile_size=224, cols=4, rows=4)

    # Write outputs
    def dump_json(path: Path, obj: Any) -> str:
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return sha256_file(path)

    manifest_meta = {
        "schema": "dual_v3_defect_bench_anon_manifest_v1",
        "source_index_sha256": index_sha,
        "source_blind_ref_sha256": blind_ref_sha,
        "pillow_version": PIL.__version__,
        "jpeg_params": JPEG_PARAMS,
        "shuffle_seed": args.seed,
    }
    dump_json(exp / "data/anon_inputs_all_80.json", {**manifest_meta, "scope": "all_80", "count": len(anon_all), "items": anon_all})
    dump_json(exp / "data/anon_inputs_full_80.json", {**manifest_meta, "scope": "full_80", "count": len(anon_full), "items": anon_full})
    dump_json(exp / "data/anon_inputs_pilot16_all.json", {**manifest_meta, "scope": "pilot16_all", "count": len(anon_pilot_all), "items": anon_pilot_all})
    dump_json(exp / "data/anon_inputs_pilot16_full.json", {**manifest_meta, "scope": "pilot16_full", "count": len(anon_pilot_full), "items": anon_pilot_full})
    dump_json(exp / "data/anon_inputs_smoke3_all.json", {**manifest_meta, "scope": "smoke3_all", "count": len(anon_smoke_all), "items": anon_smoke_all})
    dump_json(exp / "data/anon_inputs_smoke3_full.json", {**manifest_meta, "scope": "smoke3_full", "count": len(anon_smoke_full), "items": anon_smoke_full})

    dump_json(
        exp / "private/anon_mapping.json",
        {
            "schema": "dual_v3_defect_bench_private_mapping_v1",
            "warning": "DO NOT PASS TO INFERENCE WORKERS. Contains task/candidate/region/ground-truth links.",
            "by_anon_id": private_mapping,
            "face_sheet_label_to_anon_id": {r["sheet_label"]: r["anon_id"] for r in face_records},
            "hand_sheet_label_to_anon_id": {r["sheet_label"]: r["anon_id"] for r in hand_records},
        },
    )

    audit_report = {
        "schema": "dual_v3_dataset_verification_v1",
        "v3_root": str(v3),
        "index_anon_sha256": index_sha,
        "blind_ref_sha256": blind_ref_sha,
        "counts": {
            "tasks": len(task_summaries),
            "unique_full_images": len(full_shas),
            "hand_slots": n_hand,
            "generated_face_slots": n_face,
            "total_all_inputs": len(anon_all),
            "pilot16_all_inputs": len(anon_pilot_all),
            "pilot16_full_inputs": len(anon_pilot_full),
            "smoke3_all_inputs": len(anon_smoke_all),
            "smoke3_full_inputs": len(anon_smoke_full),
            "missing_src_face_slots": len(missing_src_faces),
            "available_src_face_slots": len(avail_src_faces),
            "hist_sdg_40_overlap_count": len(hist_overlaps),
            "roi_audit_flag_count": len(roi_audit_flags),
        },
        "pillow_version": PIL.__version__,
        "jpeg_params": JPEG_PARAMS,
        "task_summaries": task_summaries,
        "hist_sdg_overlaps": hist_overlaps,
        "missing_src_faces": missing_src_faces,
        "roi_audit_flags": roi_audit_flags,
        "blind_face_sheets": face_sheets,
        "blind_hand_sheets": hand_sheets,
    }
    dump_json(exp / "data/dataset_verification_report.json", audit_report)
    print(json.dumps(audit_report["counts"], indent=2, ensure_ascii=False))
    print(f"ROI audit flags: {len(roi_audit_flags)} | Face sheets: {len(face_sheets)} | Hand sheets: {len(hand_sheets)}")


if __name__ == "__main__":
    main()
