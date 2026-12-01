#!/usr/bin/env python3
"""Prepare the official TikTok group split of SMPL-X body rotations for EXP-06."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation
import torch


SPLITS = ("train", "val", "test")
SPLIT_MANIFEST = Path("TikTok_v3/manifests/usable_frame_pool_split.jsonl")
NATIVE_ASSETS = Path("TikTok_3d_assets_native")
JOINT_COUNT = 21
POSE_DIMENSION = JOINT_COUNT * 3


@dataclass(frozen=True)
class Frame:
    sequence: str
    stem: str
    index: int
    group: str
    split: str


def read_split(raw_manifest):
    frames = []
    frame_ids = set()
    sequence_splits = {}
    sequence_groups = {}
    group_splits = {}
    for line_number, line in enumerate(raw_manifest.splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        frame = Frame(record["sequence_id"], record["stem"], record["smplestx_index"],
                      record["source_video_group"], record["split"])
        if (not isinstance(frame.sequence, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", frame.sequence)
                or not isinstance(frame.stem, str) or not frame.stem
                or type(frame.index) is not int or frame.index < 0
                or not isinstance(frame.group, str) or not frame.group
                or frame.split not in SPLITS):
            raise ValueError(f"Invalid frame metadata at manifest line {line_number}")

        frame_id = (frame.sequence, frame.stem)
        if frame_id in frame_ids:
            raise ValueError(f"Duplicate manifest frame {frame.sequence}/{frame.stem}")
        frame_ids.add(frame_id)
        if sequence_splits.setdefault(frame.sequence, frame.split) != frame.split:
            raise ValueError(f"Sequence {frame.sequence} spans splits")
        if sequence_groups.setdefault(frame.sequence, frame.group) != frame.group:
            raise ValueError(f"Sequence {frame.sequence} has several source video groups")
        if group_splits.setdefault(frame.group, frame.split) != frame.split:
            raise ValueError(f"Source video group {frame.group} spans splits")
        frames.append(frame)
    return frames


def read_pose_rows(dataset_root, frames):
    by_sequence = defaultdict(list)
    for position, frame in enumerate(frames):
        by_sequence[frame.sequence].append((position, frame))

    poses = np.empty((len(frames), POSE_DIMENSION), dtype=np.float64)
    sources = {}
    for sequence, selected in sorted(by_sequence.items()):
        source = NATIVE_ASSETS / sequence / "smplestx"
        params_path = source / "params.pt"
        frame_map_path = source / "frame_map.json"
        frame_map = (dataset_root / frame_map_path).read_bytes()
        tensor = torch.load(dataset_root / params_path, weights_only=True, mmap=True, map_location="cpu")["body_pose"]
        if tensor.ndim != 2 or tensor.shape[1] != POSE_DIMENSION or not tensor.is_floating_point():
            raise ValueError(f"Expected a floating body_pose tensor with shape [frames,{POSE_DIMENSION}] in {params_path}")

        mapping = {}
        used_indices = set()
        for record in json.loads(frame_map)["frames"]:
            stem, index = record["stem"], record["index"]
            if (not isinstance(stem, str) or not stem or type(index) is not int
                    or not 0 <= index < len(tensor) or stem in mapping or index in used_indices):
                raise ValueError(f"Invalid or duplicate frame-map entry in {frame_map_path}")
            mapping[stem] = index
            used_indices.add(index)
        if len(mapping) != len(tensor):
            raise ValueError(f"Frame-map count differs from body_pose rows in {source}")

        positions, indices = [], []
        for position, frame in selected:
            if mapping.get(frame.stem) != frame.index:
                raise ValueError(f"Frame index mismatch for {sequence}/{frame.stem}: "
                                 f"split index {frame.index}, frame-map index {mapping.get(frame.stem)}")
            positions.append(position)
            indices.append(frame.index)
        rows = tensor[indices].to(dtype=torch.float64).numpy()
        poses[positions] = rows
        sources[sequence] = {
            "frame_map": frame_map_path.as_posix(),
            "frame_map_sha256": hashlib.sha256(frame_map).hexdigest(),
            "params": params_path.as_posix(),
            "body_pose_source_dtype": str(tensor.dtype),
            "body_pose_tensor_shape": list(tensor.shape),
            "selected_rows": len(indices),
            "selected_rows_sha256": hashlib.sha256(rows.astype("<f8", copy=False).tobytes()).hexdigest(),
        }
    return poses, sources


def pose_keys(poses):
    # IEEE negative zero compares equal to positive zero.
    normalized = np.where(poses == 0, 0.0, poses).astype("<f8", copy=False)
    return [row.tobytes() for row in normalized]


def cross_split_keys(keys, split_labels):
    key_splits = defaultdict(set)
    for key, split in zip(keys, split_labels):
        key_splits[key].add(split)
    return {key for key, splits in key_splits.items() if len(splits) > 1}


def prepare_dataset(dataset_root, output):
    dataset_root = Path(dataset_root).resolve()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    raw_manifest = (dataset_root / SPLIT_MANIFEST).read_bytes()
    frames = read_split(raw_manifest)
    raw_poses, sources = read_pose_rows(dataset_root, frames)

    groups = np.array([frame.group for frame in frames], dtype=str)
    sequences = np.array([frame.sequence for frame in frames], dtype=str)
    splits = np.array([frame.split for frame in frames], dtype=str)
    finite = np.isfinite(raw_poses).all(axis=1)
    raw_finite = raw_poses[finite]
    if not len(raw_finite):
        raise ValueError(f"No finite pose rows in {len(frames)} manifest frames")
    raw_rotations = raw_finite.reshape(-1, 3)
    principal = Rotation.from_rotvec(raw_rotations).as_rotvec().reshape(-1, POSE_DIMENSION)
    if not np.isfinite(principal).all():
        raise ValueError("Principal rotation conversion produced nonfinite values")
    if np.any(np.linalg.norm(principal.reshape(-1, 3), axis=1) > np.pi + 1e-12):
        raise ValueError("Principal rotation conversion produced angles greater than pi")
    changed_joints = np.any(np.abs(principal - raw_finite).reshape(-1, JOINT_COUNT, 3) > 1e-12, axis=2)

    raw_keys = pose_keys(raw_finite)
    principal_keys = pose_keys(principal)
    raw_overlaps = cross_split_keys(raw_keys, splits[finite])
    principal_overlaps = cross_split_keys(principal_keys, splits[finite])
    rejected = np.array([raw in raw_overlaps or canonical in principal_overlaps
                         for raw, canonical in zip(raw_keys, principal_keys)], dtype=bool)

    archive = {}
    split_report = {}
    for split in SPLITS:
        source_selected = splits == split
        finite_selected = splits[finite] == split
        selected = finite_selected & ~rejected
        if not selected.any():
            raise ValueError(f"{split} has no eligible pose rows "
                             f"({source_selected.sum()} listed, {finite_selected.sum()} finite)")
        archive[split] = principal[selected]
        archive[f"{split}_groups"] = groups[finite][selected]
        surviving = {key for key, keep in zip(principal_keys, selected) if keep}
        group_counts = Counter(archive[f"{split}_groups"].tolist())
        split_report[split] = {
            "manifest_frames": int(source_selected.sum()),
            "manifest_sequences": len(set(sequences[source_selected])),
            "manifest_groups": len(set(groups[source_selected])),
            "nonfinite_rows_rejected": int((source_selected & ~finite).sum()),
            "reparameterized_rows": int(changed_joints[finite_selected].any(axis=1).sum()),
            "reparameterized_joints": int(changed_joints[finite_selected].sum()),
            "cross_split_exact_rows_rejected": int((finite_selected & rejected).sum()),
            "within_split_exact_duplicate_rows": int(selected.sum()) - len(surviving),
            "frames": int(selected.sum()),
            "sequences": len(set(sequences[finite][selected])),
            "groups": len(group_counts),
            "frames_per_group": dict(sorted(group_counts.items())),
            "shape": list(archive[split].shape),
        }

    output.mkdir(parents=True)
    archive_path = output / "poses.npz"
    np.savez_compressed(archive_path, **archive)
    manifest = {
        "dataset_root": str(dataset_root),
        "split_manifest": {"path": SPLIT_MANIFEST.as_posix(), "frames": len(frames),
                           "sha256": hashlib.sha256(raw_manifest).hexdigest()},
        "frame_order": "Original split-manifest order within each split",
        "fingerprint_scope": "Per-sequence selected raw body_pose rows before exclusions, in split-manifest order as little-endian float64 C-order bytes",
        "representation": {"tensor": "body_pose", "source": "SMPLest-X fits of SMPL-X",
                           "joints": JOINT_COUNT, "dimension": POSE_DIMENSION,
                           "rotation": "Principal axis-angle rotation vectors in radians",
                           "reparameterization_coordinate_tolerance": 1e-12},
        "validation": {"unique_sequence_stem_pairs": True, "disjoint_sequences": True,
                       "disjoint_source_video_groups": True},
        "exact_pose_duplicates": {
            "rule": "Exclude every copy of a pose key seen in several splits, before or after principal conversion. Compare float64 rows exactly with signed zero normalized. Retain within-split repeats.",
            "raw_cross_split_keys": len(raw_overlaps),
            "principal_cross_split_keys": len(principal_overlaps),
            "total_cross_split_rows_rejected": int(rejected.sum()),
        },
        "splits": split_report,
        "sources": sources,
        "archive": {"path": archive_path.name, "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()},
    }
    (output / "data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="TikTokDataset root")
    parser.add_argument("--output", type=Path, required=True, help="New directory for poses.npz and data_manifest.json")
    args = parser.parse_args()
    manifest = prepare_dataset(args.dataset_root, args.output)
    print(json.dumps({"archive": manifest["archive"], "splits": manifest["splits"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
