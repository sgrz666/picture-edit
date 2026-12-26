#!/usr/bin/env python3
"""Generate anonymized per-hand comparison sheets for blind visual review.

For every refined hand ROI across Beach (14 images, 5 arms: FoundHand B/C + HandRefiner 0.40/0.55/0.75)
and V3 (14 images, 16 defect hands, 3 arms: HandRefiner 0.40/0.55/0.75), renders:
  [ Orig (Qwen before) | Opt_1 | Opt_2 | ... ]
with deterministic per-hand shuffled option order and ZERO method/strength labels on the sheets.
Writes private unblinding key to blind_review/blind_key_private.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ARCHIVE = Path("/data/shangguanrz/pic-edit-experiments/two/workflow-v2/experiments/4.beach1123-foundhand-hand-refinement")
BEACH_SAMPLES = tuple(f"t{i:02d}" for i in range(1, 15))
ARM_NAME = "exp8_no_b_pose_depth"
FOUNDHAND_MAP = {
    "foundhand_B": "expB_gen_kpts",
    "foundhand_C": "expC_target_single",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def crop_box(img: Image.Image, box: list[int], out_size: int = 240) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = img.crop((x0, y0, x1, y1))
    return crop.resize((out_size, out_size), Image.Resampling.BICUBIC)


def render_sheets(items: list[dict[str, Any]], out_dir: Path, prefix: str, per_sheet: int = 6, tile: int = 240) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    font = load_font(18)
    font_sm = load_font(14)
    paths = []
    for s_idx in range(0, len(items), per_sheet):
        chunk = items[s_idx:s_idx + per_sheet]
        n_opts = len(chunk[0]["options"])
        cols = 1 + n_opts  # Orig + Opt_1..N
        pad = 10
        header_h = 30
        label_w = 96
        row_h = tile + header_h + pad
        canvas_w = label_w + cols * (tile + pad) + pad
        canvas_h = len(chunk) * row_h + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for r_idx, item in enumerate(chunk):
            y_top = pad + r_idx * row_h
            draw.text((10, y_top + header_h + 10), item["hand_uid"], fill=(255, 220, 120), font=font)
            if item.get("tags"):
                draw.text((10, y_top + header_h + 36), "\n".join(item["tags"]), fill=(170, 210, 255), font=font_sm)

            # Column 0: Orig
            x0 = label_w + pad
            draw.text((x0 + 4, y_top + 4), "ORIG (Ref)", fill=(235, 235, 235), font=font)
            orig_im = Image.open(item["orig_crop_path"]).convert("RGB").resize((tile, tile), Image.Resampling.BICUBIC)
            canvas.paste(orig_im, (x0, y_top + header_h))

            # Option columns
            for c_idx, opt in enumerate(item["options"]):
                cx = label_w + pad + (c_idx + 1) * (tile + pad)
                draw.text((cx + 4, y_top + 4), opt["alias"], fill=(160, 240, 190), font=font)
                opt_im = Image.open(opt["crop_path"]).convert("RGB").resize((tile, tile), Image.Resampling.BICUBIC)
                canvas.paste(opt_im, (cx, y_top + header_h))

        sp = out_dir / f"{prefix}_{s_idx // per_sheet + 1:02d}.png"
        canvas.save(sp, format="PNG")
        paths.append(str(sp))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()

    blind_dir = root / "blind_review"
    crops_dir = blind_dir / "crops"
    sheets_dir = blind_dir / "sheets"
    crops_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    v3_cache = read_json(root / "data/v3.json")
    v3_sids = list(v3_cache["records"].keys())

    beach_items: list[dict[str, Any]] = []
    v3_items: list[dict[str, Any]] = []
    uid_counter = 1

    # 1. Beach cohort (5 candidate arms per refined hand)
    for sid in BEACH_SAMPLES:
        res = read_json(root / "output" / sid / "result.json")
        arm_imgs = {
            "baseline": Image.open(res["baseline"]).convert("RGB"),
            "040": Image.open(res["outputs"]["040"]["path"]).convert("RGB"),
            "055": Image.open(res["outputs"]["055"]["path"]).convert("RGB"),
            "075": Image.open(res["outputs"]["075"]["path"]).convert("RGB"),
        }
        for fh_key, fh_dir in FOUNDHAND_MAP.items():
            p = ARCHIVE / "output_i2i_0k" / fh_dir / ARM_NAME / sid / "seed_42" / "refined_image.png"
            arm_imgs[fh_key] = Image.open(p).convert("RGB")

        for roi in res["rois"]:
            if roi["status"] != "ok":
                continue
            hand_uid = f"B{uid_counter:02d}"
            uid_counter += 1
            box = roi["box"]
            orig_cp = crops_dir / f"{hand_uid}_orig.png"
            crop_box(arm_imgs["baseline"], box, 256).save(orig_cp)

            arms = ["foundhand_B", "foundhand_C", "040", "055", "075"]
            rng = random.Random(int(hashlib.sha256(f"blind:{sid}:{roi['id']}".encode()).hexdigest()[:8], 16))
            rng.shuffle(arms)
            opts = []
            for idx, arm in enumerate(arms):
                alias = f"Opt_{idx + 1}"
                cp = crops_dir / f"{hand_uid}_{alias}.png"
                crop_box(arm_imgs[arm], box, 256).save(cp)
                opts.append({"alias": alias, "arm": arm, "crop_path": str(cp)})

            beach_items.append({
                "hand_uid": hand_uid,
                "cohort": "beach",
                "sample": sid,
                "roi_id": roi["id"],
                "target": roi.get("target"),
                "box": box,
                "tags": roi.get("tags", []),
                "orig_crop_path": str(orig_cp),
                "options": opts,
            })

    # 2. V3 cohort (3 candidate arms per refined hand)
    v3_counter = 1
    for sid in v3_sids:
        res = read_json(root / "output" / sid / "result.json")
        v3_rec = v3_cache["records"][sid]
        label_by_tid = {t["id"]: t["label"] for t in v3_rec["targets"]}
        arm_imgs = {
            "baseline": Image.open(res["baseline"]).convert("RGB"),
            "040": Image.open(res["outputs"]["040"]["path"]).convert("RGB"),
            "055": Image.open(res["outputs"]["055"]["path"]).convert("RGB"),
            "075": Image.open(res["outputs"]["075"]["path"]).convert("RGB"),
        }
        for roi in res["rois"]:
            if roi["status"] != "ok":
                continue
            hand_uid = f"V{v3_counter:02d}"
            v3_counter += 1
            box = roi["box"]
            orig_cp = crops_dir / f"{hand_uid}_orig.png"
            crop_box(arm_imgs["baseline"], box, 256).save(orig_cp)

            arms = ["040", "055", "075"]
            rng = random.Random(int(hashlib.sha256(f"blind:{sid}:{roi['id']}".encode()).hexdigest()[:8], 16))
            rng.shuffle(arms)
            opts = []
            for idx, arm in enumerate(arms):
                alias = f"Opt_{idx + 1}"
                cp = crops_dir / f"{hand_uid}_{alias}.png"
                crop_box(arm_imgs[arm], box, 256).save(cp)
                opts.append({"alias": alias, "arm": arm, "crop_path": str(cp)})

            v3_items.append({
                "hand_uid": hand_uid,
                "cohort": "v3",
                "sample": sid,
                "roi_id": roi["id"],
                "target": roi.get("target"),
                "v3_defect_label": label_by_tid.get(roi.get("target")),
                "box": box,
                "tags": roi.get("tags", []),
                "orig_crop_path": str(orig_cp),
                "options": opts,
            })

    beach_sheets = render_sheets(beach_items, sheets_dir, "beach_sheet", per_sheet=6, tile=224)
    v3_sheets = render_sheets(v3_items, sheets_dir, "v3_sheet", per_sheet=6, tile=240)

    key_data = {
        "n_beach_hands": len(beach_items),
        "n_v3_hands": len(v3_items),
        "beach_sheets": beach_sheets,
        "v3_sheets": v3_sheets,
        "items": beach_items + v3_items,
    }
    (blind_dir / "blind_key_private.json").write_text(
        json.dumps(key_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # Public prompt list (no arm names, no v3_defect_label)
    public_items = [
        {
            "hand_uid": it["hand_uid"],
            "n_options": len(it["options"]),
            "aliases": [o["alias"] for o in it["options"]],
        }
        for it in (beach_items + v3_items)
    ]
    (blind_dir / "blind_manifest_public.json").write_text(
        json.dumps({"beach_sheets": beach_sheets, "v3_sheets": v3_sheets, "items": public_items}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Blind review sheets ready: beach={len(beach_items)} hands ({len(beach_sheets)} sheets), "
          f"v3={len(v3_items)} hands ({len(v3_sheets)} sheets)", flush=True)


if __name__ == "__main__":
    main()
