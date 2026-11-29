#!/usr/bin/env python3
"""Enrich an existing InterHand pair index with full Source/Target MANO and appearance."""

import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def adapter_view_to_official(view):
    import numpy as np

    from src.pose_control.contact_hand_adapter.interhand import JOINT_ORDER

    view = np.asarray(view, dtype=bool)
    if view.shape != (2, 21):
        raise ValueError("Expected an adapter-order [2,21] view mask")
    official = np.zeros(42, dtype=bool)
    official[JOINT_ORDER[0]] = view[0]
    official[JOINT_ORDER[1]] = view[1]
    return official


def _asset(path, out):
    from src.pose_edit.common import sha256_file

    return {"path": Path(os.path.relpath(path, out)).as_posix(), "sha256": sha256_file(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--mano-model-dir", required=True, type=Path)
    parser.add_argument("--mano-joint-regressor", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")

    import numpy as np
    from PIL import Image
    import torch

    from src.pose_control.contact_hand_adapter.interhand import (
        Camera, Frame, frame_condition, source_appearance,
    )
    from src.pose_control.contact_hand_adapter.interhand_geometry import ManoGeometry
    from src.pose_control.contact_hand_adapter.runtime import condition_record
    from src.pose_control.contact_hand_adapter.training import load_manifest
    from src.pose_edit.common import sha256_file

    torch.set_num_threads(args.cpu_threads)
    manifest = args.manifest.resolve(strict=True)
    dataset = args.dataset_root.resolve(strict=True)
    annotations = args.annotations or dataset / "annotations" / "annotations"
    annotations = annotations.resolve(strict=True)
    split = "train"
    annotation_root = annotations / split
    cameras = json.loads((annotation_root / f"InterHand2.6M_{split}_camera.json").read_text())
    joints = json.loads((annotation_root / f"InterHand2.6M_{split}_joint_3d.json").read_text())
    mano_annotations = json.loads((annotation_root / f"InterHand2.6M_{split}_MANO_NeuralAnnot.json").read_text())
    mano = ManoGeometry(args.mano_model_dir.resolve(strict=True),
                       joint_regressor=args.mano_joint_regressor.resolve(strict=True), max_fit_mm=15.)
    records = load_manifest(manifest)
    raw_rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        records, raw_rows = records[:args.limit], raw_rows[:args.limit]
    out = args.out.resolve()
    out.mkdir()
    (out / "conditions").mkdir()
    counters = Counter()
    categories = Counter()
    rows = []

    @lru_cache(maxsize=None)
    def calibration(capture, camera):
        return Camera.from_annotation(cameras[capture], camera)

    @lru_cache(maxsize=None)
    def base_condition(capture, camera, index, hw, hand_type, subject):
        record = joints[capture][str(index)]
        frame = Frame(split, capture, subject, "", camera, index, "", hw, hand_type, np.zeros(42, dtype=bool))
        return frame_condition(frame, calibration(capture, camera), record["world_coord"], record["joint_valid"],
                               __import__("src.data.canvas_contract", fromlist=["native_pad"]).native_pad(hw))

    for raw, record in zip(raw_rows, records):
        meta = raw["interhand"]
        capture, camera = meta["capture"], meta["camera"]
        source_path, target_path = record["source_refs"][0], record["target"]
        with Image.open(source_path) as image:
            source_hw = (image.height, image.width)
        with Image.open(target_path) as image:
            target_hw = (image.height, image.width)
        if source_hw != target_hw:
            raise ValueError(f"Source/target dimensions differ for {raw['id']}")
        subject = raw["group"].split(":")[-1]
        source_base = base_condition(capture, camera, meta["source_frame"], source_hw, meta["hand_type"], subject)
        target_base = base_condition(capture, camera, meta["target_frame"], target_hw, meta["hand_type"], subject)
        source_view = adapter_view_to_official(source_base.joint_2d_valid[:2].numpy())
        target_view = adapter_view_to_official(meta["target_view_joint_valid"])
        source_frame = Frame(split, capture, subject, meta["sequence"], camera, meta["source_frame"], "",
                             source_hw, meta["hand_type"], source_view)
        target_frame = Frame(split, capture, subject, meta["sequence"], camera, meta["target_frame"], "",
                             target_hw, meta["hand_type"], target_view)
        source_geometry, source_fit = mano.enrich(
            source_base, source_frame, calibration(capture, camera),
            mano_annotations.get(capture, {}).get(str(meta["source_frame"]), {}))
        target_geometry, target_fit = mano.enrich(
            target_base, target_frame, calibration(capture, camera),
            mano_annotations.get(capture, {}).get(str(meta["target_frame"]), {}))
        appearance = source_appearance(source_geometry, source_frame, source_path.read_bytes(),
                                       record["source_hashes"][0], exclude_ambiguous=True, geometry=source_geometry)
        condition = replace(target_geometry, **appearance).validate()
        if condition.canvas.fingerprint() != source_geometry.canvas.fingerprint():
            raise ValueError("Enriched Source and Target CanvasSpec fingerprints differ")
        pack = out / "conditions" / f"{raw['id']}.pt"
        source_pack = out / "conditions" / f"{raw['id']}-source.pt"
        torch.save(condition_record(condition), pack)
        torch.save(condition_record(source_geometry), source_pack)
        enriched = dict(raw)
        enriched["source_refs"] = [_asset(source_path, out)]
        enriched["target"] = _asset(target_path, out)
        enriched["condition"] = _asset(pack, out)
        enriched["source_condition"] = _asset(source_pack, out)
        enriched["interhand"] = {**meta, "source_mano_fit": source_fit,
                                 "source_visibility": "calibrated_projection"}
        rows.append(enriched)
        counters["pairs"] += 1
        counters["source_mano_hands"] += int(source_geometry.mano_valid.sum())
        counters["target_mano_hands"] += int(condition.mano_valid.sum())
        counters["source_appearance_hands"] += int(condition.appearance_valid.sum())
        counters["mesh_occluded_joints"] += int(condition.joint_occluded.sum())
        categories[meta.get("quality", {}).get("category", meta["hand_type"])] += 1
    with (out / "manifest.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit = {"source_manifest": str(manifest), "source_manifest_sha256": sha256_file(manifest),
             "annotations": str(annotations), "mano": mano.provenance, "counters": dict(counters),
             "categories": dict(categories), "appearance_ownership_mask": True}
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
