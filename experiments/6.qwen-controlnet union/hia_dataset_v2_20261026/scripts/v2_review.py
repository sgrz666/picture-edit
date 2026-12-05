"""V2 原生 ROI 盲审图册：页面无预测标签，预测信息仅保存在 index.json。

默认包括全部 main_pass，再从负样本多标签层轮转取样并均衡 clip。
输出目录必须全新；PNG 仅新增，不修改源图，不覆盖已有图册。
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re


DEFAULT_SEED = 20261026
NEGATIVE_TAGS = ("face_failed", "visible_blurry", "unknown", "out", "occluded", "other")


def negative_tags(row):
    quality = row.get("quality", {})
    tags = set()
    if quality.get("face", {}).get("usable") is not True:
        tags.add("face_failed")
    for part in ("hand_a", "hand_b"):
        status = quality.get("hands", {}).get(part, {}).get("status", row.get(part + "_status", "unknown"))
        if status == "visible_blurry":
            tags.add("visible_blurry")
        elif status == "unknown":
            tags.add("unknown")
        elif status in {"out", "out_of_frame"}:
            tags.add("out")
        elif status in {"occluded", "occluded_verified"}:
            tags.add("occluded")
    return sorted(tags or {"other"})


def _rank(seed, value):
    return hashlib.sha256(f"{seed}\0{value}".encode("utf-8")).hexdigest()


def _balanced_sample(rows, count, seed, stratified):
    by_tag = {tag: [] for tag in NEGATIVE_TAGS} if stratified else {"positive": list(rows)}
    if stratified:
        for row in rows:
            for tag in negative_tags(row):
                by_tag[tag].append(row)
    tags = sorted(by_tag, key=lambda tag: (len(by_tag[tag]), _rank(seed, tag)))
    chosen, seen, clip_counts, primary_tags = [], set(), Counter(), {}
    while len(chosen) < count:
        progress = False
        for tag in tags:
            available = [row for row in by_tag[tag] if row["frame_id"] not in seen]
            if not available:
                continue
            row = min(available, key=lambda item: (clip_counts[item["clip_id"]],
                                                  _rank(seed, item["frame_id"]), item["frame_id"]))
            chosen.append(row)
            seen.add(row["frame_id"])
            clip_counts[row["clip_id"]] += 1
            primary_tags[row["frame_id"]] = tag
            progress = True
            if len(chosen) >= count:
                break
        if not progress:
            break
    return chosen, primary_tags


def select_frames(frames, limit=120, positives_all=True, mode="all", seed=DEFAULT_SEED):
    """返回混排帧和精确覆盖统计；负样本 tags 可重叠，primary_stratum 不重叠。"""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    if mode not in {"all", "main", "rejected"}:
        raise ValueError("mode must be all/main/rejected")
    frames = sorted(frames, key=lambda row: row["frame_id"])
    if len({row["frame_id"] for row in frames}) != len(frames):
        raise ValueError("duplicate frame_id in source records")
    for row in frames:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["frame_id"]):
            raise ValueError(f"unsafe frame_id: {row['frame_id']!r}")
        if not isinstance(row.get("clip_id"), str) or not row["clip_id"]:
            raise ValueError("each frame requires clip_id")
    positives = [row for row in frames if row.get("quality", {}).get("main_pass") is True]
    negatives = [row for row in frames if row.get("quality", {}).get("main_pass") is not True]
    if mode != "rejected" and positives_all and len(positives) > limit:
        raise ValueError(f"all positives ({len(positives)}) exceed limit ({limit}); increase limit or use --no-positives-all")
    positive_count = 0 if mode == "rejected" else (
        min(len(positives), limit) if positives_all or mode == "main" else min(len(positives), limit // 2)
    )
    positive_rows, _ = _balanced_sample(positives, positive_count, seed, False)
    negative_count = 0 if mode == "main" else limit - len(positive_rows)
    negative_rows, primary_tags = _balanced_sample(negatives, negative_count, seed, True)
    chosen = []
    for row in [*positive_rows, *negative_rows]:
        copy = dict(row)
        positive = row.get("quality", {}).get("main_pass") is True
        copy["review_sampling"] = {"role": "positive" if positive else "negative",
                                   "tags": ["main"] if positive else negative_tags(row),
                                   "primary_stratum": "main" if positive else primary_tags[row["frame_id"]]}
        chosen.append(copy)
    # 打散正负类别和原始视频顺序，不能把全部预测正例排在图册开头。
    chosen.sort(key=lambda row: row["frame_id"])
    random.Random(seed).shuffle(chosen)
    available_tags = Counter(tag for row in negatives for tag in negative_tags(row))
    selected_tags = Counter(tag for row in negative_rows for tag in negative_tags(row))
    coverage = {
        "available_frames": len(frames), "available_positive": len(positives), "available_negative": len(negatives),
        "selected_frames": len(chosen), "selected_positive": len(positive_rows), "selected_negative": len(negative_rows),
        "selected_clips": len({row["clip_id"] for row in chosen}),
        "negative_selected_clips": len({row["clip_id"] for row in negative_rows}),
        "negative_available_tags": {tag: available_tags[tag] for tag in NEGATIVE_TAGS},
        "negative_selected_tags": {tag: selected_tags[tag] for tag in NEGATIVE_TAGS},
        "negative_primary_stratum_counts": dict(sorted(Counter(primary_tags.values()).items())),
        "negative_clip_counts": dict(sorted(Counter(row["clip_id"] for row in negative_rows).items())),
        "shortfall": max(0, limit - len(chosen)), "tags_semantics": "multilabel counts may overlap; primary_stratum is exclusive",
    }
    return chosen, coverage


def _valid_box(box):
    return isinstance(box, (list, tuple)) and len(box) == 4 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box
    ) and box[2] > box[0] and box[3] > box[1]


def region_box(row, part):
    """hand 缺检测框先用独立手模块的 expected_roi，避免把错误状态写到页面。"""
    quality = row.get("quality", {})
    if part == "face":
        candidates = [(quality.get("face", {}).get("bbox_xyxy"), "quality.face.bbox_xyxy"),
                      ((row.get("detection", {}).get("face") or {}).get("bbox_xyxy"), "detection.face.bbox_xyxy")]
    elif part in {"hand_a", "hand_b"}:
        hand = quality.get("hands", {}).get(part, {})
        independent = row.get("independent_hands", {}).get(part, {})
        candidates = [(hand.get("bbox_xyxy"), "quality.hands.bbox_xyxy"),
                      (independent.get("expected_roi"), "independent_hands.expected_roi"),
                      (hand.get("evidence", {}).get("expected_roi"), "quality.hands.evidence.expected_roi"),
                      (independent.get("bbox_xyxy"), "independent_hands.bbox_xyxy")]
    else:
        raise ValueError("part must be face/hand_a/hand_b")
    for box, origin in candidates:
        if _valid_box(box):
            return list(box), origin
    if part == "face":
        points, scores = row.get("candidate", []), row.get("confidence", [])
        trusted = [xy for xy, score in zip(points[24:92], scores[24:92])
                   if isinstance(xy, (list, tuple)) and len(xy) == 2
                   and all(isinstance(v, (int, float)) and math.isfinite(v) for v in xy)
                   and isinstance(score, (int, float)) and math.isfinite(score) and score >= .3]
        if len(trusted) >= 4:
            x0, y0 = min(xy[0] for xy in trusted), min(xy[1] for xy in trusted)
            x1, y1 = max(xy[0] for xy in trusted), max(xy[1] for xy in trusted)
            padx, pady = max(2, (x1 - x0) * .12), max(2, (y1 - y0) * .12)
            return [x0 - padx, y0 - pady, x1 + padx, y1 + pady], "raw_dwpose_face_for_review_only"
    return None, "missing"


def clip_box(box, width, height):
    if not _valid_box(box):
        return None
    x0, y0 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    x1, y1 = min(width, math.ceil(box[2])), min(height, math.ceil(box[3]))
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def _load_frames(pool):
    records_root = pool / "records" if (pool / "records").is_dir() else pool
    records = sorted(records_root.glob("*.json"))
    if not records:
        raise FileNotFoundError(f"no clip JSON records found in {records_root}")
    rows = []
    for path in records:
        data = json.loads(path.read_text(encoding="utf-8"))
        for frame in data.get("frames", []):
            row = dict(frame)
            row["source_record"] = str(path.resolve())
            image = Path(row["rgb_path"])
            row["rgb_path"] = str((image if image.is_absolute() else pool / image).resolve())
            rows.append(row)
    return rows


def generate_review(pool, out, limit=120, positives_all=True, mode="all", seed=DEFAULT_SEED):
    pool, out = Path(pool), Path(out)
    if out.exists():
        raise FileExistsError(f"blind review directory must be new: {out}")
    frames, coverage = select_frames(_load_frames(pool), limit, positives_all, mode, seed)
    for row in frames:
        if not Path(row["rgb_path"]).is_file():
            raise FileNotFoundError(row["rgb_path"])
    from PIL import Image, ImageDraw, ImageFont

    out.mkdir(parents=True, exist_ok=False)
    native_root, full_root = out / "native_crops", out / "full_960"
    native_root.mkdir()
    full_root.mkdir()
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 19) if font_path.is_file() else ImageFont.load_default()
    small_font = ImageFont.truetype(str(font_path), 16) if font_path.is_file() else ImageFont.load_default()
    index_records, pages = [], []
    for start in range(0, len(frames), 3):
        sheet = Image.new("RGB", (1440, 1350), "#eeeeee")
        draw = ImageDraw.Draw(sheet)
        for slot, row in enumerate(frames[start:start + 3]):
            top = slot * 450
            with Image.open(row["rgb_path"]) as handle:
                original = handle.copy()
            width, height = original.size
            draw.text((10, top + 8), row["frame_id"], font=font, fill="#151515")
            thumb = original.convert("RGB")
            thumb.thumbnail((220, 390), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (10, top + 34))
            draw.text((10, top + 428), f"original {width}x{height}", font=small_font, fill="#151515")
            full = original.copy()
            full.thumbnail((960, 960), Image.Resampling.LANCZOS)
            full_path = full_root / f"{row['frame_id']}.png"
            full.save(full_path)
            native = {}
            for part, x in zip(("face", "hand_a", "hand_b"), (260, 650, 1040)):
                box, origin = region_box(row, part)
                bounded = clip_box(box, width, height)
                draw.text((x, top + 8), part, font=font, fill="#151515")
                entry = {"bbox_requested": box, "bbox_xyxy": bounded, "roi_source": origin,
                         "native_wh": [0, 0], "path": None, "display_wh": [0, 0]}
                if bounded is not None:
                    crop = original.crop(tuple(bounded))
                    crop_path = native_root / f"{row['frame_id']}_{part}.png"
                    crop.save(crop_path)
                    display = crop.convert("RGB")
                    display.thumbnail((330, 360), Image.Resampling.LANCZOS)
                    sheet.paste(display, (x, top + 45))
                    entry.update(native_wh=list(crop.size), path=str(crop_path.resolve()), display_wh=list(display.size))
                draw.text((x, top + 415), f"native {entry['native_wh'][0]}x{entry['native_wh'][1]}", font=small_font, fill="#151515")
                native[part] = entry
            index_records.append({"page": len(pages) + 1, "slot": slot + 1, "frame_id": row["frame_id"],
                                  "clip_id": row["clip_id"], "rgb_path": row["rgb_path"],
                                  "original_hw": [height, width], "full_960_path": str(full_path.resolve()),
                                  "native_crops": native, "quality": row.get("quality", {}),
                                  "independent_hands": row.get("independent_hands", {}),
                                  "detection": row.get("detection", {}), "source_record": row["source_record"],
                                  "review_sampling": row["review_sampling"]})
        page = out / f"sheet_{len(pages) + 1:03d}.png"
        sheet.save(page)
        pages.append(str(page.resolve()))
    index = {"created_utc": datetime.now(timezone.utc).isoformat(), "blind": True, "human_confirmed": False,
             "pool": str(pool.resolve()), "mode": mode, "limit": limit, "positives_all": positives_all, "seed": seed,
             "page_wh": [1440, 1350], "rows_per_page": 3,
             "display_policy": "neutral labels only; no prediction/state/score; crops never upscaled; native PNG crops preserved",
             "coverage": coverage, "pages": pages, "records": index_records,
             "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (out / "index.json").open("x", encoding="utf-8") as handle:
        json.dump(index, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--positives-all", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mode", choices=("all", "main", "rejected"), default="all")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    result = generate_review(args.pool, args.out, args.limit, args.positives_all, args.mode, args.seed)
    print(json.dumps({"pages": len(result["pages"]), "coverage": result["coverage"],
                      "index": str(Path(args.out).resolve() / "index.json")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
