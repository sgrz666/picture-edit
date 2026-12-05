"""Native face/hand evidence sheets for accepted or rejected HIA candidates."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import cv2
from PIL import Image, ImageDraw, ImageFont
from hia_source import open_video, decode_indices


def preview(pool, out, mode, limit, seed=20261026, exclude_review=None, additional_pools=()):
    pool, out = Path(pool), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 17) if Path(font_path).exists() else ImageFont.load_default()
    candidates = []
    files = [file for source_pool in [pool, *map(Path, additional_pools)] for file in sorted((source_pool / "records").glob("*.json"))]
    for file in files:
        record = json.loads(file.read_text())
        if mode == "accepted":
            candidates.extend((record, frame) for frame in record["frames"])
        else:
            candidates.extend((record, frame) for frame in record["evaluations"] if not frame["quality"]["strict_pass"])
    excluded = {row["frame_id"] for row in json.loads(Path(exclude_review).read_text())["reviews"]} if exclude_review else set()
    by_id = {}
    for record, frame in candidates:
        frame_id = f"{record['clip_id']}_{frame['frame_idx']:06d}"
        if frame_id not in excluded:
            by_id[frame_id] = (record, frame)
    candidates = list(by_id.values())
    random.Random(seed).shuffle(candidates)
    # Round robin across clips so one video cannot dominate the inspection.
    candidates.sort(key=lambda item: item[0]["source"]["shard"])
    unique, remainder, seen = [], [], set()
    for item in candidates:
        clip = item[0]["clip_id"]
        (remainder if clip in seen else unique).append(item)
        seen.add(clip)
    chosen = (unique + remainder)[:limit]
    records, pages = [], []
    for page_start in range(0, len(chosen), 6):
        sheet = Image.new("RGB", (1420, 6 * 238), "#eeeeee")
        draw = ImageDraw.Draw(sheet)
        for slot, (record, frame) in enumerate(chosen[page_start:page_start + 6]):
            if frame.get("rgb_path"):
                bgr = cv2.imread(frame["rgb_path"])
            else:
                with open_video(record["source"]) as (cap, metadata):
                    _, _, bgr = next(decode_indices(cap, [frame["frame_idx"]]))
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            top = slot * 238
            thumb = image.copy()
            thumb.thumbnail((130, 215))
            sheet.paste(thumb, (5, top + 22))
            title = f"{record['clip_id']}_{frame['frame_idx']:06d}  strict={frame['quality']['strict_pass']}"
            draw.text((145, top + 2), title, font=font, fill="#111111")
            native = {}
            for j, name in enumerate(("face", "hand_a", "hand_b")):
                region = frame["quality"].get("regions", {}).get(name, {})
                box = region.get("bbox_xyxy")
                x = 145 + j * 260
                draw.text((x, top + 26), name + " " + str(region.get("passed", False)), font=font, fill="#111111")
                if box and len(box) == 4:
                    x0, y0, x1, y1 = [int(v) for v in box]
                    if x1 > x0 and y1 > y0:
                        crop = image.crop((max(x0, 0), max(y0, 0), min(x1, image.width), min(y1, image.height)))
                        path = out / "native_crops" / f"{record['clip_id']}_{frame['frame_idx']:06d}_{name}.png"
                        path.parent.mkdir(exist_ok=True)
                        if not path.exists():
                            crop.save(path)
                        native[name] = {"path": str(path), "native_wh": list(crop.size)}
                        display = crop.copy()
                        display.thumbnail((235, 155))
                        if max(display.size) < 155:
                            factor = min(235 / display.width, 155 / display.height)
                            display = display.resize((int(display.width * factor), int(display.height * factor)), Image.Resampling.NEAREST)
                        sheet.paste(display, (x, top + 51))
                        draw.text((x, top + 208), f"native {crop.width}x{crop.height}", font=font, fill="#111111")
            reasons = frame["quality"].get("reject_reasons", [])
            metric_text = json.dumps({k: v.get("metrics", {}) for k, v in frame["quality"].get("regions", {}).items()})
            for line_no, line in enumerate([str(reasons)[:45]] + [metric_text[k:k + 46] for k in range(0, min(len(metric_text), 370), 46)]):
                draw.text((930, top + 26 + line_no * 21), line, font=font, fill="#333333")
            records.append({"frame_id": f"{record['clip_id']}_{frame['frame_idx']:06d}", "clip_id": record["clip_id"], "frame_idx": frame["frame_idx"], "quality": frame["quality"],
                            "native_crops": native, "page": len(pages) + 1, "slot": slot + 1})
        path = out / f"sheet_{len(pages) + 1:03d}.png"
        sheet.save(path)
        pages.append(str(path))
    result = {"mode": mode, "available_candidates": len(candidates), "review_frames": len(records),
              "reviewer": "unreviewed evidence package", "human_confirmed": False, "pages": pages, "records": records}
    (out / "index.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return {k: result[k] for k in ("mode", "available_candidates", "review_frames", "pages")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", choices=["accepted", "rejected"], default="accepted")
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--exclude-review")
    parser.add_argument("--additional-pool", action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(preview(args.pool, args.out, args.mode, args.limit, exclude_review=args.exclude_review, additional_pools=args.additional_pool)))
