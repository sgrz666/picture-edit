#!/usr/bin/env python3
"""Export scored FoundHand frame pairs for the Qwen I2I L1 trainer."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
from itertools import zip_longest
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
from PIL import Image
import torch


REPO = Path(__file__).resolve().parents[3]
if (REPO / "src").is_dir():
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "experiments/qwen21-hand-prior-lora/scripts"))

from dataset_contract import file_sha256
from hand_pose import POSE_CAPTIONS, PRESERVE, UnrenderablePose, png_asset, render_pose
from src.data.canvas_contract import letterbox
from src.evaluation.sdpose import DEFAULT_SCORE_THRESHOLD
from src.pose_control.contact_hand_adapter.conditions import HandCondition


SIZE = 512
SPLITS = {"train": "train", "val": "validation", "test": "test"}
HAND_TYPES = {(True, False): "left", (False, True): "right", (True, True): "interacting"}


def hand_points(pose_path, mask_path):
    with np.load(pose_path, allow_pickle=False) as pose:
        points, scores = pose["kp134"], pose["score134"]
    if points.shape != (1, 134, 2) or scores.shape != (1, 134):
        raise UnrenderablePose("expected one SDPose instance")
    points = points[0, 92:].reshape(2, 21, 2)
    scores = scores[0, 92:].reshape(2, 21)
    visible = (np.isfinite(points).all(axis=-1) & np.isfinite(scores)
               & (scores >= DEFAULT_SCORE_THRESHOLD) & (points >= 0).all(axis=-1)
               & (points < SIZE).all(axis=-1))
    sides = tuple(bool(mask[0] and mask.sum() >= 8 and np.linalg.norm(np.ptp(hand[mask], axis=0)) >= 8)
                  for hand, mask in zip(points, visible))
    if not any(sides):
        raise UnrenderablePose("no hand with usable wrist and joints")
    with np.load(mask_path, allow_pickle=False) as labels:
        mask = np.asarray(labels["hand_mask"]).squeeze()
    if mask.shape != (SIZE, SIZE):
        raise ValueError(f"FoundHand mask differs from the 512x512 RGB canvas: {mask_path}")
    support = cv2.dilate((mask > 0).astype(np.uint8), np.ones((15, 15), dtype=np.uint8))
    for side, eligible in enumerate(sides):
        if not eligible:
            visible[side] = False
            continue
        coords = np.clip(np.rint(points[side, visible[side]]).astype(int), 0, SIZE - 1)
        if support[coords[:, 1], coords[:, 0]].mean() < .80:
            raise UnrenderablePose("SDPose joints disagree with the FoundHand hand mask")
    return points, scores, visible, sides


def rgb_asset(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB" or image.size != (SIZE, SIZE):
            raise ValueError(f"FoundHand RGB is not 512x512: {path}")
        image.load()
    return {"path": path.name, "bytes": data}, hashlib.sha256(data).hexdigest()


def prepare_pair(row):
    a, b = Path(row["a_jpg"]), Path(row["b_jpg"])
    _, a_dash, a_camera = a.stem.partition("-")
    _, b_dash, b_camera = b.stem.partition("-")
    if a.parent != b.parent or not (a_dash and b_dash and a_camera) or a_camera != b_camera:
        raise ValueError(f"FoundHand pair crosses sequence or camera: {row['pair_id']}")
    if a == b:
        raise ValueError(f"FoundHand pair repeats the same frame: {row['pair_id']}")
    if row["a_sdpose_people"] != 1 or row["b_sdpose_people"] != 1:
        raise UnrenderablePose("non-unique SDPose instance")

    _, _, _, a_sides = hand_points(row["a_sdpose_npz"], row["a_npz"])
    points, scores, visible, b_sides = hand_points(row["b_sdpose_npz"], row["b_npz"])
    if a_sides != b_sides:
        raise UnrenderablePose("source and target usable hand sides differ")
    hand_type = HAND_TYPES[b_sides]
    canvas = letterbox((SIZE, SIZE), SIZE)
    group = f"{row['dataset']}:{row['seq_id']}"
    coords = torch.zeros((4, 21, 3))
    coords[:2, :, :2] = torch.from_numpy(np.where(visible[..., None], points, 0))
    coords[:2, :, 2] = torch.from_numpy(np.where(visible, np.minimum(scores, 1), 0))
    trusted = torch.zeros((4, 21), dtype=torch.bool)
    trusted[:2] = torch.from_numpy(visible)
    condition = HandCondition(canvas, (group, None), coords, trusted).validate()
    pose, joints = render_pose(condition, trusted[:2], canvas, hand_type)
    source, source_sha = rgb_asset(a)
    target, target_sha = rgb_asset(b)
    if source_sha == target_sha:
        raise UnrenderablePose("identical RGB frames")
    pose_image = png_asset(pose, "pose")
    return {
        "id": row["pair_id"], "group": group, "hand_type": hand_type,
        "source": source, "pose": pose_image, "target": target,
        "caption": POSE_CAPTIONS[hand_type] + PRESERVE,
        "source_sha256": source_sha, "target_sha256": target_sha,
        "pose_sha256": hashlib.sha256(pose_image["bytes"]).hexdigest(),
        "pose_joints": json.dumps(joints, separators=(",", ":")),
    }


def verify_disjoint(splits):
    sequence_owner, rgb_owner = {}, {}
    for split, rows in splits.items():
        for row in rows:
            group = row["group"]
            if sequence_owner.setdefault(group, split) != split:
                raise ValueError(f"FoundHand sequence spans splits: {group}")
            for digest in (row["source_sha256"], row["target_sha256"]):
                if rgb_owner.setdefault(digest, split) != split:
                    raise ValueError(f"FoundHand RGB spans splits: {digest}")


def train_order(rows, seed):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["dataset"]][row["seq_id"]].append(row)
    rng = random.Random(seed)
    buckets = []
    for dataset in sorted(groups):
        sequences = [sorted(items, key=lambda row: row["pair_id"])
                     for _, items in sorted(groups[dataset].items())]
        for sequence in sequences:
            rng.shuffle(sequence)
        rng.shuffle(sequences)
        buckets.append(row for batch in zip_longest(*sequences) for row in batch if row is not None)
    return (row for batch in zip_longest(*buckets) for row in batch if row is not None)


def write_export(directory, split, rows, source_info):
    from datasets import Features, Image as DatasetImage, Value
    import pyarrow as pa
    import pyarrow.parquet as pq

    features = Features({
        "id": Value("string"), "group": Value("string"), "hand_type": Value("string"),
        "source": DatasetImage(), "target": DatasetImage(), "caption": Value("string"),
        "source_sha256": Value("string"), "target_sha256": Value("string"),
        "pose": DatasetImage(), "pose_sha256": Value("string"), "pose_joints": Value("string"),
    })
    root = directory / split
    root.mkdir()
    shards = []
    for index in range(0, len(rows), 128):
        batch = rows[index:index + 128]
        path = root / f"{split}-{len(shards):05d}.parquet"
        with path.open("xb") as handle:
            pq.write_table(pa.Table.from_pylist(batch, schema=features.arrow_schema), handle)
        shards.append({"file": path.name, "sha256": file_sha256(path), "rows": len(batch)})
    with root.with_suffix(".json").open("x", encoding="utf-8") as handle:
        json.dump({**source_info, "split": split, "pairs": len(rows), "shards": shards,
                   "condition_columns": ["source", "pose"], "pose_mode": "visible"}, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path, help="New directory for the split exports")
    parser.add_argument("--train-limit", type=int, default=1000, help="0 exports all qualifying train pairs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train_limit < 0 or args.out.exists():
        parser.error("Expected a nonnegative train limit and a new output directory")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)

    payload = args.manifest.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != args.manifest_sha256:
        raise ValueError("FoundHand pair manifest SHA256 differs from the selected snapshot")
    manifest = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if len({row["pair_id"] for row in manifest}) != len(manifest):
        raise ValueError("Duplicate FoundHand pair IDs")
    grouped = defaultdict(list)
    for row in manifest:
        grouped[SPLITS[row["split"]]].append(row)
    rows_by_split, selected = {}, []
    excluded = Counter()
    for split, entries in grouped.items():
        rows = []
        candidates = train_order(entries, args.seed) if split == "train" else iter(entries)
        for row in candidates:
            try:
                packet = prepare_pair(row)
            except UnrenderablePose as error:
                excluded[f"{split}: {error}"] += 1
                continue
            selected.append({**row, "export_split": split, "hand_type": packet["hand_type"],
                             "a_rgb_sha256": packet["source_sha256"], "b_rgb_sha256": packet["target_sha256"],
                             "b_pose_png_sha256": packet["pose_sha256"],
                             "b_sdpose_npz_sha256": file_sha256(row["b_sdpose_npz"])})
            rows.append(packet)
            if split == "train" and len(rows) == args.train_limit:
                break
        rows_by_split[split] = rows
        print(f"{split}: {len(rows)} qualified pairs", flush=True)
    if not rows_by_split.get("train"):
        raise ValueError("No FoundHand training pairs passed the pose and RGB checks")
    verify_disjoint(rows_by_split)
    args.out.mkdir()
    selection = args.out / "selected-pairs.jsonl"
    with selection.open("x", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    source = {"manifest": str(args.manifest.resolve()), "manifest_sha256": digest,
              "selection_sha256": file_sha256(selection), "pose_backend": "sdpose",
              "slot_order": "geometry", "score_threshold": DEFAULT_SCORE_THRESHOLD, "selection_seed": args.seed}
    for split, rows in rows_by_split.items():
        if rows:
            write_export(args.out, split, rows, source)
    counts = Counter(f"{r['export_split']}/{r['dataset']}/{r['hand_type']}" for r in selected)
    summary = {**source, "input_pairs": len(manifest), "train_limit": args.train_limit,
               "counts_by_split_dataset_hand": dict(sorted(counts.items())),
               "excluded": dict(sorted(excluded.items()))}
    with (args.out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
