"""Show two verified examples per split with native face/hand crops."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def build(root, out):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(out)
    examples = []
    for split in ("train", "val", "test"):
        rows = [json.loads(line) for line in (root / "manifests" / f"{split}.jsonl").read_text().splitlines() if line.strip()]
        selected, seen = [], set()
        for row in rows:
            if row["clip_id"] not in seen:
                selected.append(row)
                seen.add(row["clip_id"])
            if len(selected) == 2:
                break
        if len(selected) < 2:
            selected = rows[:2]
        examples.extend((split, row) for row in selected)
    canvas = Image.new("RGB", (1160, len(examples) * 250), "#f1f1ed")
    draw = ImageDraw.Draw(canvas)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 18) if Path(font_path).exists() else ImageFont.load_default()
    records = []
    for i, (split, row) in enumerate(examples):
        y = i * 250
        original = Image.open(row["rgb_path"]).convert("RGB")
        draw.text((145, y + 4), f"{split}  {row['frame_id']}  verified source pixels", font=font, fill="#111111")
        full = original.copy()
        full.thumbnail((130, 222))
        canvas.paste(full, (5, y + 25))
        dims = {}
        for j, name in enumerate(("face", "hand_a", "hand_b")):
            box = row["quality"]["regions"][name]["bbox_xyxy"]
            crop = original.crop(tuple(int(value) for value in box))
            dims[name] = list(crop.size)
            shown = crop.copy()
            ratio = min(230 / crop.width, 175 / crop.height)
            shown = shown.resize((max(1, round(crop.width * ratio)), max(1, round(crop.height * ratio))), Image.Resampling.NEAREST if ratio > 1 else Image.Resampling.LANCZOS)
            x = 145 + j * 255
            draw.text((x, y + 30), name, font=font, fill="#111111")
            canvas.paste(shown, (x, y + 55))
            draw.text((x, y + 230), f"native {crop.width} x {crop.height}", font=font, fill="#111111")
        valid = row.get("keypoint_valid_mask", [])
        draw.text((920, y + 75), "body/foot masked:", font=font, fill="#333333")
        masked = sum(not v for v in valid[:24]) if valid else 0
        draw.text((920, y + 101), str(masked), font=font, fill="#333333")
        records.append({"split": split, "frame_id": row["frame_id"], "rgb_path": row["rgb_path"], "native_roi_wh": dims})
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return {"path": str(out), "examples": records, "display_note": "ROI display scaling only; source PNGs unchanged"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.out)))
