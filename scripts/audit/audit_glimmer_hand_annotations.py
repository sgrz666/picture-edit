"""Count AbHuman and HAD hand boxes without decoding images or loading pickles.

Accept the original ZIPs or the label-only copies with archive_images.txt.
The optional CSV is for sampling and review. No new defect labels are inferred.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def image_index(z: ZipFile) -> set[str]:
    if "archive_images.txt" in z.namelist():
        return set(z.read("archive_images.txt").decode("utf-8").splitlines())
    return {s for s in z.namelist() if "/images/" in s and not s.endswith("/")}


def abhuman(z: ZipFile, split: str, writer) -> dict:
    images = image_index(z)
    counts = Counter()
    files = set()
    prefix = f"{split}/labels/"
    for item in z.infolist():
        if not item.filename.startswith(prefix) or not item.filename.endswith(".txt"):
            continue
        stem = PurePosixPath(item.filename).stem
        image = f"{split}/images/{stem}.jpg"
        if image not in images or image in files:
            raise ValueError(f"Missing image or repeated annotation: {item.filename}")
        files.add(image)
        labels = set()
        for number, line in enumerate(z.read(item).decode().splitlines(), 1):
            if not line.strip():
                continue
            code, *values = line.split()
            # Class 0 is image-level, never a normal hand. See the authors' example.jpg.
            if code not in ("5", "15"):
                continue
            key = "abnormal" if code == "5" else "normal"
            cx, cy, w, h = map(float, values)
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            counts[key] += 1
            counts[key + "_acrobatics"] += stem.startswith("acrobatics")
            labels.add(key)
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                counts[key + "_invalid"] += 1
                continue
            counts[key + "_wh_ge_10pct"] += min(w, h) >= 0.1
            if writer is not None:
                writer.writerow(["AbHuman", split, image, number, code, *box])
        for label in labels:
            counts[label + "_images"] += 1
        counts["both_labels"] += len(labels) == 2
    if not files or files != images:
        raise ValueError(f"Incomplete AbHuman split: {split}")
    return {"images": len(files), **counts}


def had(z: ZipFile, split: str, images: set[str], writer) -> tuple[dict, Counter]:
    # val_ALL contains the individual generator validation sets. Count it only once.
    root = "human_artifact_dataset"
    prefix = f"{root}/annotations/{split}/"
    expected = {s for s in images if s.startswith(f"{root}/images/{split}/")}
    files = set()
    counts = Counter()
    prompts = Counter()
    sizes = []
    for item in z.infolist():
        if not item.filename.startswith(prefix) or not item.filename.endswith(".json"):
            continue
        row = json.loads(z.read(item))
        meta = row["image"]
        if prompt := meta["prompt"].strip():
            prompts[prompt] += 1
        image = f"{root}/images/{split}/" + meta["file_name"]
        if image not in expected or image in files:
            raise ValueError(f"Missing image or repeated annotation: {item.filename}")
        files.add(image)
        w, h = meta["width"], meta["height"]
        has_hand = False
        # Whole-person tags such as 'human missing hand' have a person box.
        for ann in row["annotation"]:
            if ann["body_parts"] != "hand":
                continue
            has_hand = True
            level = ann["level"]
            counts["hands"] += 1
            counts[level] += 1
            x, y, x2, y2 = ann["bbox"]
            if not (0 <= x < x2 <= w and 0 <= y < y2 <= h):
                counts["invalid"] += 1
                continue
            short = min(x2 - x, y2 - y)
            sizes.append(short)
            counts[level + "_ge_80px"] += short >= 80
            if writer is not None:
                writer.writerow(
                    [
                        "HAD",
                        split,
                        image,
                        ann["instanceId"],
                        level,
                        x / w,
                        y / h,
                        x2 / w,
                        y2 / h,
                    ]
                )
        counts["hand_images"] += has_hand
    if not files or files != expected:
        raise ValueError(f"Incomplete HAD split: {split}")
    stats = {
        "images": len(files),
        "unique_prompts": len(prompts),
        "median_short_px": round(statistics.median(sizes), 2) if sizes else None,
        **counts,
    }
    return stats, prompts


def audit(root: Path, writer=None) -> dict:
    def archive(name, raw):
        compact = root / f"{name}-labels.zip"
        return ZipFile(compact if compact.is_file() else root / raw)

    summary = {}
    for split in ("train", "val"):
        with archive(split, f"{split}.zip") as z:
            summary[f"AbHuman/{split}"] = abhuman(z, split, writer)
    with archive("had", "human_artifact_dataset.zip") as z:
        images = image_index(z)
        prompts = {}
        for split in ("train_ALL", "val_ALL"):
            summary[f"HAD/{split}"], prompts[split] = had(z, split, images, writer)
        shared = prompts["train_ALL"].keys() & prompts["val_ALL"].keys()
        summary["HAD/overlap"] = {
            "unique_prompts": len(shared),
            "validation_images": sum(prompts["val_ALL"][s] for s in shared),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Directory containing the three ZIP files"
    )
    parser.add_argument(
        "--csv", type=Path, help="Create a new index of geometrically valid boxes"
    )
    args = parser.parse_args()
    # Publish the small CSV only after every split has passed the filename checks.
    if args.csv and args.csv.exists():
        parser.error(f"Output already exists: {args.csv}")
    buf = io.StringIO(newline="")
    out = csv.writer(buf) if args.csv else None
    if out is not None:
        out.writerow(
            "dataset split image line_or_instance_id source_label x1_norm y1_norm x2_norm y2_norm".split()
        )
    summary = audit(args.root, out)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
    print(json.dumps(summary, indent=2, sort_keys=True))
