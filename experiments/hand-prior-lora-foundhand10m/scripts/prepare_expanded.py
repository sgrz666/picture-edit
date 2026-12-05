#!/usr/bin/env python3
"""Prepare all usable FoundHand pairs and preserve independent official splits."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_foundhand import HAND_TYPES, SIZE, verify_disjoint, write_export

from dataset_contract import file_sha256
from hand_pose import JOINT_PARENTS, POSE_CAPTIONS, PRESERVE, UnrenderablePose, png_asset, render_pose
from src.data.canvas_contract import letterbox
from src.evaluation.sdpose import DEFAULT_SCORE_THRESHOLD
from src.pose_control.contact_hand_adapter.conditions import HandCondition


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def sequence_group(row):
    return f"{row['dataset']}:{Path(row['a_jpg']).parent.name}"


def split_for(row):
    if row["dataset"] == "DexYCB" and row["split"] == "all":
        return "train"
    return {"train": "train", "val": "validation", "test": "test"}[row["split"]]


def hand_mask(path, canvas):
    with np.load(path, allow_pickle=False) as labels:
        mask = np.asarray(labels["hand_mask"]).squeeze()
    if mask.shape != canvas.original_hw:
        raise ValueError(f"FoundHand hand mask and target RGB sizes differ: {path}")
    mask = Image.fromarray((mask > 0).astype(np.uint8))
    return np.asarray(canvas.image(mask, nearest=True))


def aligned_rgb(path):
    raw = path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as image:
        canvas = letterbox((image.height, image.width), SIZE)
        if image.mode == "RGB" and image.size == (SIZE, SIZE):
            image.load()
            return {"bytes": raw, "path": path.name}, raw_sha, canvas.original_hw
        normalized = png_asset(canvas.image(image.convert("RGB")), path.stem)
    return normalized, raw_sha, canvas.original_hw


def linked_hand_pose(points, scores, support=None):
    if points.ndim != 3 or points.shape[1:] != (134, 2) or scores.shape != points.shape[:2]:
        raise ValueError("Expected matched geometry-order SDPose points and confidence")
    hands = points[:, 92:].reshape(-1, 2, 21, 2)
    confidence = scores[:, 92:].reshape(-1, 2, 21)
    valid = (np.isfinite(hands).all(-1) & np.isfinite(confidence)
             & (confidence >= DEFAULT_SCORE_THRESHOLD) & (hands >= 0).all(-1) & (hands < SIZE).all(-1))
    candidates = []
    for person, (xy, score, keep) in enumerate(zip(hands, confidence, valid)):
        linked = np.zeros_like(keep)
        for child, parent in enumerate(JOINT_PARENTS[1:], 1):
            edge = keep[:, parent] & keep[:, child] & (np.linalg.norm(xy[:, parent] - xy[:, child], axis=-1) >= 1)
            linked[:, parent] |= edge
            linked[:, child] |= edge
        count = int(linked.sum())
        if not count:
            continue
        in_mask = 0
        if support is not None:
            coords = np.clip(np.rint(xy[linked]).astype(int), 0, SIZE - 1)
            in_mask = int(support[coords[:, 1], coords[:, 0]].sum())
        quality = in_mask, count, float(score[linked].mean())
        candidates.append((quality, person, xy, score, linked))
    if not candidates:
        raise UnrenderablePose("no connected B hand bones above the SDPose threshold")
    quality, person, xy, score, linked = max(candidates, key=lambda candidate: candidate[0])
    if support is not None and support.any() and quality[0] == 0:
        raise UnrenderablePose("no detected B hand instance overlaps its hand mask")
    joints = np.concatenate((xy, np.minimum(score, 1)[..., None]), axis=-1)
    return {"joints": np.where(linked[..., None], joints, 0).tolist(), "person": person}


def cached_pose(row):
    path = Path(row["b_sdpose_npz"])
    blob = path.read_bytes()
    with np.load(io.BytesIO(blob), allow_pickle=False) as pose:
        points, scores = pose["kp134"], pose["score134"]
    with Image.open(row["b_jpg"]) as target:
        canvas = letterbox((target.height, target.width), SIZE)
    points = canvas.pixel_points(points)
    support = None
    if len(points) > 1:
        support = cv2.dilate(hand_mask(row["b_npz"], canvas), np.ones((15, 15), dtype=np.uint8))
    return {**linked_hand_pose(points, scores, support), "source": str(path),
            "source_sha256": hashlib.sha256(blob).hexdigest(), "estimation": "cached_sdpose"}


def stage_recovery(row, input_dir, name):
    with Image.open(row["b_jpg"]) as target:
        canvas = letterbox((target.height, target.width), SIZE)
        rgb = canvas.image(target.convert("RGB"))
    ys, xs = np.nonzero(hand_mask(row["b_npz"], canvas))
    x0, y0, side = 0, 0, SIZE
    if len(xs):
        span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        side = min(SIZE, max(128, int(np.ceil(span * 1.7))))
        x0 = min(max((int(xs.min()) + int(xs.max()) - side) // 2, 0), SIZE - side)
        y0 = min(max((int(ys.min()) + int(ys.max()) - side) // 2, 0), SIZE - side)
    input_dir.mkdir(parents=True, exist_ok=True)
    file = input_dir / f"{name}.png"
    with file.open("xb") as handle:
        crop = rgb.convert("RGB").crop((x0, y0, x0 + side, y0 + side))
        crop.resize((SIZE, SIZE), Image.Resampling.BILINEAR).save(handle, format="PNG")
    return {"name": name, "x0": x0, "y0": y0, "size": side, "input_sha256": file_sha256(file)}


def recovered_pose(record, run):
    crop = record["repair"]
    path = run / "recovered-pose/sdpose_2d_kp/b" / f"{crop['name']}_keypoints.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    if (info["pose_backend"], info["slot_order"], info["score_threshold"], info["width"], info["height"]) != (
            "sdpose", "geometry", DEFAULT_SCORE_THRESHOLD, SIZE, SIZE):
        raise ValueError(f"Unexpected SDPose crop output: {path}")
    crop_input = run / "recovery-inputs/b" / f"{crop['name']}.png"
    if file_sha256(crop_input) != crop["input_sha256"]:
        raise ValueError(f"Target crop changed: {crop_input}")
    points = np.asarray(info["points134"], dtype=np.float32) * (crop["size"] / SIZE)
    points += np.array([crop["x0"], crop["y0"]], dtype=np.float32)
    scores = np.asarray(info["scores134"], dtype=np.float32)
    return {**linked_hand_pose(points[None], scores[None]), "source": str(path),
            "source_sha256": file_sha256(path), "estimation": "sdpose_target_crop", "crop": crop}


def prepare_packet(row, pose):
    a, b = Path(row["a_jpg"]), Path(row["b_jpg"])
    a_camera, b_camera = a.stem.partition("-")[2], b.stem.partition("-")[2]
    if a.parent != b.parent or not a_camera or a_camera != b_camera or a == b:
        raise ValueError(f"FoundHand A and B must come from separate frames of one camera: {row['pair_id']}")
    source, a_raw_sha, a_hw = aligned_rgb(a)
    target, b_raw_sha, b_hw = aligned_rgb(b)
    if a_hw != b_hw:
        raise ValueError(f"FoundHand frame dimensions differ for {row['pair_id']}")
    if a_raw_sha == b_raw_sha:
        raise UnrenderablePose("identical RGB frames")

    joint_data = torch.zeros((4, 21, 3))
    joint_data[:2] = torch.as_tensor(pose["joints"], dtype=torch.float32)
    visible = joint_data[..., 2] > 0
    hand_type = HAND_TYPES[tuple(visible[:2].any(1).tolist())]
    group = sequence_group(row)
    canvas = letterbox((SIZE, SIZE), SIZE)
    condition = HandCondition(canvas, (group, None), joint_data, visible).validate()
    image, joints = render_pose(condition, visible[:2], canvas, hand_type, require_wrist=False)
    encoded_pose = png_asset(image, "pose")
    return {
        "id": row["pair_id"], "group": group, "hand_type": hand_type,
        "source": source, "target": target, "pose": encoded_pose, "caption": POSE_CAPTIONS[hand_type] + PRESERVE,
        "source_sha256": hashlib.sha256(source["bytes"]).hexdigest(),
        "target_sha256": hashlib.sha256(target["bytes"]).hexdigest(),
        "source_raw_sha256": a_raw_sha, "target_raw_sha256": b_raw_sha,
        "pose_sha256": hashlib.sha256(encoded_pose["bytes"]).hexdigest(),
        "pose_joints": json.dumps(joints, separators=(",", ":")),
    }


def plan(run, manifest_sha):
    manifest_path = run / "source/pairs_sdpose.jsonl"
    if file_sha256(manifest_path) != manifest_sha:
        raise ValueError("FoundHand pair manifest has a different SHA256")
    rows = read_jsonl(manifest_path)
    if len({row["pair_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate FoundHand pair IDs")
    prepared, counts = [], Counter()
    for index, row in enumerate(rows, 1):
        split = split_for(row)
        counts[f"candidates/{split}/{row['dataset']}"] += 1
        record = {"row": row, "split": split}
        try:
            record["pose"] = cached_pose(row)
            counts["cached"] += 1
        except UnrenderablePose:
            record["repair"] = stage_recovery(row, run / "recovery-inputs/b", f"target-{index:05}")
            counts["repair"] += 1
        prepared.append(record)
        if index % 500 == 0 or index == len(rows):
            print(f"Checked {index}/{len(rows)} B poses, {counts['repair']} queued for recovery", flush=True)
    write_jsonl(run / "pose-plan.jsonl", prepared)
    write_json(run / "pose-plan-summary.json", dict(counts))


def export(run, manifest_sha):
    plan_path = run / "pose-plan.jsonl"
    prepared = read_jsonl(plan_path)
    parent = read_jsonl(run / "source/parent-selected-pairs.jsonl")
    training_groups = {sequence_group(row) for row in parent if row["export_split"] == "train"}
    training_rgb = {row[key] for row in parent if row["export_split"] == "train"
                    for key in ("a_rgb_sha256", "b_rgb_sha256")}
    rows, selected = defaultdict(list), []
    excluded, provenance = Counter(), Counter()
    for split in ("train", "validation", "test"):
        for record in prepared:
            if record["split"] != split:
                continue
            row = record["row"]
            try:
                pose = record.get("pose") or recovered_pose(record, run)
                packet = prepare_packet(row, pose)
            except (UnrenderablePose, FileNotFoundError, UnidentifiedImageError) as exc:
                reason = str(exc) if isinstance(exc, UnrenderablePose) else type(exc).__name__
                excluded[f"{split}/{row['dataset']}/{reason}"] += 1
                continue
            rgb = {packet[f"{role}{suffix}_sha256"] for role in ("source", "target") for suffix in ("", "_raw")}
            group = packet["group"]
            if split == "train":
                training_groups.add(group)
                training_rgb.update(rgb)
            elif group in training_groups or rgb & training_rgb:
                excluded[f"{split}/{row['dataset']}/overlap with current or parent training"] += 1
                continue
            rows[split].append(packet)
            selected.append({**row, "export_split": split, "canonical_group": group,
                             "hand_type": packet["hand_type"], "a_rgb_sha256": packet["source_raw_sha256"],
                             "b_rgb_sha256": packet["target_raw_sha256"], "b_pose_png_sha256": packet["pose_sha256"],
                             "pose_source": pose["source"], "pose_source_sha256": pose["source_sha256"],
                             "pose_estimation": pose["estimation"]})
            provenance[pose["estimation"]] += 1
            if len(rows[split]) % 500 == 0:
                print(f"Prepared {len(rows[split])} {split} RGB/pose triplets", flush=True)
    verify_disjoint(rows)
    if not rows.get("train") or not (rows.get("test") or rows.get("validation")):
        raise ValueError("Expected train data and at least one independent holdout split")
    data = run / "data"
    data.mkdir()
    selection = data / "selected-pairs.jsonl"
    write_jsonl(selection, selected)
    source = {"manifest": str(run / "source/pairs_sdpose.jsonl"), "manifest_sha256": manifest_sha,
              "selection_sha256": file_sha256(selection), "pose_plan_sha256": file_sha256(plan_path),
              "pose_backend": "sdpose", "slot_order": "geometry", "score_threshold": DEFAULT_SCORE_THRESHOLD}
    for split, items in rows.items():
        if items:
            write_export(data, split, items, source)
    counts = Counter(f"{r['export_split']}/{r['dataset']}/{r['hand_type']}" for r in selected)
    summary = {**source, "input_pairs": len(prepared),
               "pairs_by_split": {split: len(items) for split, items in rows.items()},
               "counts_by_split_dataset_hand": dict(sorted(counts.items())),
               "pose_sources": dict(provenance), "excluded": dict(sorted(excluded.items()))}
    write_json(data / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "export"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    {"plan": plan, "export": export}[args.phase](args.run, args.manifest_sha256)
