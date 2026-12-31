"""Read-only inventory of the two canonical HAD splits for Stage 1."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import unicodedata

from PIL import Image


SEED = 20270101
ROOT = Path("/data/shangguanrz/datasets/缺陷检测/HAD/human_artifact_dataset")
DUPLICATE_PRIORITY = {"test": 0, "dev": 1, "train": 2, "exclude": 3}
ARCHIVE_SHA256 = "8a76df510d00cf245e9703575af0dc8db836ace1b4b4ae87556aae4815a3bb73"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prompt_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def prompt_group(key):
    return hashlib.sha256(("glimmer-had-v1|" + key).encode("utf-8")).hexdigest()


def split_train(key, test_keys):
    if not key or key in test_keys:
        return "exclude"
    return "dev" if int(prompt_group(key), 16) % 10 == 0 else "train"


def dhash(image):
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    number = 0
    for row in range(0, 72, 9):
        for column in range(row, row + 8):
            number = (number << 1) | (pixels[column] > pixels[column + 1])
    return f"{number:016x}"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def short_side(box):
    x1, y1, x2, y2 = box
    return min(x2 - x1, y2 - y1)


def size_bin(side):
    if side >= 80:
        return "ge80"
    if side >= 48:
        return "48_to_79"
    return "lt48"


def load_item(item):
    root, corpus, annotation = item
    raw = annotation.read_bytes()
    data = json.loads(raw)
    meta = data["image"]
    name = meta["file_name"]
    if Path(name).name != name or Path(name).stem != annotation.stem:
        raise ValueError(f"Annotation filename mismatch: {annotation}: {name}")
    path = root / "images" / corpus / name
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        if image.size != (meta["width"], meta["height"]):
            raise ValueError(f"Image size mismatch: {path}")
        phash = dhash(image)
    hands = []
    for instance in data["annotation"]:
        if instance["body_parts"] != "hand":
            continue
        box = list(map(float, instance["bbox"]))
        if not all(map(math.isfinite, box)) or short_side(box) <= 0:
            raise ValueError(f"Invalid local hand box: {annotation}: {box}")
        hands.append({"instance_id": instance["instanceId"], "level": instance["level"], "box": box})
    return {
        "corpus": corpus,
        "image": str(path.relative_to(root)),
        "annotation": str(annotation.relative_to(root)),
        "annotation_sha256": hashlib.sha256(raw).hexdigest(),
        "generator": name.split("_", 1)[0],
        "size": [meta["width"], meta["height"]],
        "source_sha256": sha256(path),
        "dhash64": phash,
        "prompt_key": prompt_key(meta["prompt"]),
        "local_hands": hands,
        "global_hand_issue": any("hand" in json.dumps(item, ensure_ascii=False).casefold()
                                 for item in data["human"]),
    }


def prepare_split(rows):
    test_keys = {row["prompt_key"] for row in rows if row["corpus"] == "val_ALL"}
    for row in rows:
        key = row["prompt_key"]
        row["split"] = "test" if row["corpus"] == "val_ALL" else split_train(key, test_keys)
        row["group"] = prompt_group(key)
        row["exclusions"] = []
        if row["split"] == "exclude":
            row["exclusions"].append("prompt_in_val_all" if key else "empty_prompt")
    by_sha = defaultdict(list)
    for row in rows:
        by_sha[row["source_sha256"]].append(row)

    duplicate_sets = []
    cross_split_groups = set()
    for matches in by_sha.values():
        if len(matches) < 2:
            continue
        retained, *other = sorted(matches, key=lambda row: (DUPLICATE_PRIORITY[row["split"]], row["image"]))
        duplicate_sets.append({
            "sha256": retained["source_sha256"],
            "retained": retained["image"],
            "duplicates": [row["image"] for row in other],
            "splits": sorted({row["split"] for row in matches}),
        })
        for row in other:
            if row["split"] in {"train", "dev"} and row["split"] != retained["split"]:
                cross_split_groups.add(row["group"])
            if row["split"] != "test":
                row["exclusions"].append("duplicate_source_sha256")
    for row in rows:
        row.pop("prompt_key")
        if row["split"] in {"train", "dev"} and row["group"] in cross_split_groups:
            row["exclusions"].append("cross_split_source_sha256_group")
    return duplicate_sets


def metrics(rows):
    hands = [short_side(hand["box"]) for row in rows for hand in row["local_hands"]]
    return {
        "images": len(rows),
        "groups": len({row["group"] for row in rows}),
        "hand_boxes": len(hands),
        "hand_box_short_side_median_px": statistics.median(hands) if hands else None,
        "hand_box_short_side_bin": Counter(size_bin(side) for side in hands),
        "images_with_ge80_hand_box": sum(any(short_side(hand["box"]) >= 80 for hand in row["local_hands"])
                                         for row in rows),
        "source_sha256_unique": len({row["source_sha256"] for row in rows}),
        "generators": Counter(row["generator"] for row in rows),
    }


def inventory(root, out, workers, verify_archive):
    corpora = ("train_ALL", "val_ALL")
    inputs = []
    for corpus in corpora:
        annotations = sorted((root / "annotations" / corpus).glob("*.json"))
        if not annotations:
            raise FileNotFoundError(f"No annotations for {corpus}")
        inputs.extend((root, corpus, path) for path in annotations)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(load_item, inputs, chunksize=32):
            rows.append(row)
            if len(rows) % 5000 == 0:
                print(f"Verified {len(rows)}/{len(inputs)} originals", flush=True)
    for corpus in corpora:
        files = {str(path.relative_to(root)) for path in (root / "images" / corpus).iterdir()
                 if path.is_file()}
        matched = {row["image"] for row in rows if row["corpus"] == corpus}
        if files != matched or sum(row["corpus"] == corpus for row in rows) != len(matched):
            raise ValueError(f"Image/annotation inventory mismatch: {corpus}: "
                             f"extra={sorted(files - matched)[:5]} missing={sorted(matched - files)[:5]}")

    duplicates = prepare_split(rows)
    split_groups = {
        split: {row["group"] for row in rows if row["split"] == split and not row["exclusions"]}
        for split in ("train", "dev", "test")
    }
    split_shas = {
        split: {row["source_sha256"] for row in rows if row["split"] == split and not row["exclusions"]}
        for split in split_groups
    }
    overlap_groups = {f"{a}_vs_{b}": len(split_groups[a] & split_groups[b])
                      for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    overlap_shas = {f"{a}_vs_{b}": len(split_shas[a] & split_shas[b])
                    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    if any(overlap_groups.values()) or any(overlap_shas.values()):
        raise ValueError("Prompt or source-image SHA leakage after exclusion")

    out.mkdir(exist_ok=False)
    write_rows(out / "population.jsonl", rows)
    write_rows(out / "split_exclusions.jsonl", [
        {"image": row["image"], "split": row["split"], "group": row["group"],
         "source_sha256": row["source_sha256"], "reasons": row["exclusions"]}
        for row in rows if row["exclusions"]
    ])
    archive = root.parent / "human_artifact_dataset.zip"
    actual_archive = sha256(archive) if verify_archive else None
    if actual_archive is not None and actual_archive != ARCHIVE_SHA256:
        raise ValueError(f"HAD archive SHA256 mismatch: {actual_archive}")
    readme = root.parent / "README.md"
    write_json(out / "source.json", {
        "dataset": "Human Artifact Dataset (HAD)",
        "root": str(root),
        "canonical_splits": list(corpora),
        "archive": str(archive),
        "archive_size_bytes": archive.stat().st_size,
        "archive_reference_sha256": ARCHIVE_SHA256,
        "archive_measured_sha256": actual_archive,
        "source_readme": str(readme),
        "source_readme_sha256": sha256(readme),
        "paper": "https://arxiv.org/html/2411.13842v2#S3.SS1",
        "author_release": "https://github.com/wangkaihong/HADM#dataset-human-artifact-dataset-had",
        "training_authorization": "unverified",
        "training_gate": "closed",
        "usage_for_this_stage": "sg 内筛选与离线核验",
        "authorization_evidence": [
            "数据目录 README 规定当前只作筛选与离线评测，训练前须核实授权。",
            "作者发布页确认官方 Dropbox 数据来源并提供作者训练配方，未找到适用于 HAD 图像和本轮 Glimmer SFT 的明确授权。",
            "论文描述数据来源和方法，论文许可不构成 HAD 图像授权。",
            "数据目录两层内未发现许可文件，项目 docs / experiments 记录未发现新的训练授权。",
        ],
        "read_only_inputs": True,
        "annotation_version": "HAD original archive sha256; per JSON sha256 in population.jsonl",
    })
    write_json(out / "population_stats.json", {
        "origins": {name: metrics([row for row in rows if row["corpus"] == name]) for name in corpora},
        "splits_before_content_deduplication": {
            split: metrics([row for row in rows if row["split"] == split])
            for split in DUPLICATE_PRIORITY
        },
        "splits_after_exclusion": {
            split: metrics([row for row in rows if row["split"] == split and not row["exclusions"]])
            for split in DUPLICATE_PRIORITY
        },
        "cross_split_prompt_group_counts": overlap_groups,
        "cross_split_source_sha256_counts": overlap_shas,
        "exact_duplicate_sets": duplicates,
        "unique_source_sha256": len({row["source_sha256"] for row in rows}),
        "exclusion_counts": Counter(reason for row in rows for reason in row["exclusions"]),
        "population_sha256": sha256(out / "population.jsonl"),
    })
    print(f"Wrote verified inventory of {len(rows)} images to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify-archive-sha", action="store_true")
    args = parser.parse_args()
    inventory(args.dataset, args.output, args.workers, args.verify_archive_sha)


if __name__ == "__main__":
    main()
