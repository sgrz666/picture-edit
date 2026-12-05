#!/usr/bin/env python3
"""Score generated hands with frozen WiLoR wrist-relative 3D MPJPE."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(rows):
    detected = [row for row in rows if row["detected"]]
    visible_joints = sum(int(row.get("visible_joints", 0)) for row in rows)
    all_3d_joints = sum(int(row.get("all_3d_valid_joints", 0)) for row in rows)
    mpjpe_joints = sum(int(row.get("mpjpe_joints", 0)) for row in rows)
    all_3d_mpjpe_joints = sum(int(row.get("all_3d_mpjpe_joints", 0)) for row in rows)
    return {
        "eligible_hands": len(rows), "detected_hands": len(detected),
        "hand_detection_rate": len(detected) / len(rows) if rows else None,
        "mpjpe_mm_detected": _mean(row["mpjpe_mm"] for row in detected),
        "nmpjpe_detected": _mean(row["nmpjpe"] for row in detected),
        "nmpjpe_miss_inclusive": _mean(row["nmpjpe"] if row["detected"] else 1. for row in rows),
        "all_3d_valid_mpjpe_mm_detected": _mean(row.get("all_3d_mpjpe_mm") for row in detected),
        "visible_joints": visible_joints, "all_3d_valid_joints": all_3d_joints,
        "mpjpe_joints": mpjpe_joints, "all_3d_mpjpe_joints": all_3d_mpjpe_joints,
        "mpjpe_joint_coverage": mpjpe_joints / visible_joints if visible_joints else None,
        "all_3d_mpjpe_joint_coverage": all_3d_mpjpe_joints / all_3d_joints if all_3d_joints else None,
    }


def _common_detected(results, arm):
    baseline = {(row["case"], row["seed"], row["side"]): row for row in results
                if row["arm"] == "baseline" and row["detected"]}
    adapted = {(row["case"], row["seed"], row["side"]): row for row in results
               if row["arm"] == arm and row["detected"]}
    keys = sorted(baseline.keys() & adapted.keys())
    baseline_mean = _mean(baseline[key]["mpjpe_mm"] for key in keys)
    adapted_mean = _mean(adapted[key]["mpjpe_mm"] for key in keys)
    delta = None if baseline_mean is None or adapted_mean is None else adapted_mean - baseline_mean
    return {"hands": len(keys), "baseline_mpjpe_mm": baseline_mean, "adapter_mpjpe_mm": adapted_mean,
            "delta_mm": delta, "relative_delta": None if delta is None or not baseline_mean else delta / baseline_mean}


def summarize_wilor_results(results):
    summary = {}
    for arm in sorted({row["arm"] for row in results}):
        rows = [row for row in results if row["arm"] == arm]
        groups = {}
        for category in sorted({str(row.get("category")) for row in rows}):
            groups[category] = _summary([row for row in rows if str(row.get("category")) == category])
        summary[arm] = {**_summary(rows), "common_detected": _common_detected(results, arm), "groups": groups,
                        "subjects": len({row.get("subject") for row in rows}),
                        "sequences": len({row.get("sequence") for row in rows})}
    return summary


def _target_hands(condition, target_hands):
    import numpy as np

    gt = condition.joints_3d.detach().cpu().numpy()
    valid_3d = condition.joint_3d_valid.detach().cpu().numpy()
    if len(target_hands) != 2 or any(len(points) != 21 for points in target_hands):
        raise ValueError("Expected target hands as two 21-point lists")
    output = []
    for slot, points in enumerate(target_hands):
        present = np.array([xy is not None and np.isfinite(xy).all() for xy in points], dtype=bool)
        wrist_ok = bool(present[0] and valid_3d[slot, 0] and np.isfinite(gt[slot, 0]).all())
        selected = valid_3d[slot] & present & np.isfinite(gt[slot]).all(1)
        scale = float(np.linalg.norm(np.ptp(gt[slot, selected], axis=0)) * 1000.) if selected.sum() >= 8 else None
        output.append({"wrist_2d": None if not wrist_ok else np.asarray(points[0], dtype=float),
                       "gt": gt[slot], "valid": selected, "all_3d_valid": valid_3d[slot] & np.isfinite(gt[slot]).all(1),
                       "eligible": wrist_ok and scale is not None and scale >= 8., "scale_mm": scale})
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--eval", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--code-root", type=Path, default=Path("/data/shangguanrz/models/single/wilor/code"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-target", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")

    import cv2
    import numpy as np
    import torch

    from src.evaluation.wilor import load_runtime, match_hand_detections, wrist_relative_mpjpe
    from src.pose_control.contact_hand_adapter.runtime import load_condition
    from src.pose_control.contact_hand_adapter.training import load_manifest

    records = {row["id"]: row for row in load_manifest(args.manifest)}
    runtime = load_runtime(args.code_root, device=args.device)
    results = []
    receipts = sorted(args.eval.glob("*/verification.json"))
    if args.limit is not None:
        receipts = receipts[:args.limit]
    if not receipts:
        raise ValueError("No evaluation receipts found")
    for index, path in enumerate(receipts, start=1):
        receipt = json.loads(path.read_text())
        record = records[receipt["id"]]
        condition = load_condition(record["condition"])
        hands = _target_hands(condition, receipt["target_joints"]["target"])
        quality = (receipt.get("interhand", {}).get("quality") or {})
        for arm in (("baseline", "lora", "target") if args.include_target else ("baseline", "lora")):
            image_path = path.parent / f"{arm}.png"
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Cannot read {image_path}")
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(args.device)
            started = time.perf_counter()
            detections = runtime.estimate(image)
            elapsed = time.perf_counter() - started
            matched = match_hand_detections(detections, [hand["wrist_2d"] for hand in hands])
            for slot, (hand, detection) in enumerate(zip(hands, matched)):
                if not hand["eligible"]:
                    continue
                mpjpe = wrist_relative_mpjpe(hand["gt"], detection["joints_3d"], hand["valid"]) if detection else None
                all_3d = (wrist_relative_mpjpe(hand["gt"], detection["joints_3d"], hand["all_3d_valid"])
                          if detection else None)
                finite_pred = np.isfinite(detection["joints_3d"]).all(1) if detection else np.zeros(21, dtype=bool)
                compared = hand["valid"] & finite_pred
                compared_all = hand["all_3d_valid"] & finite_pred
                results.append({
                    "case": receipt["id"], "seed": receipt["seed"], "arm": arm,
                    "side": "left" if slot == 0 else "right", "subject": receipt["group"],
                    "sequence": receipt.get("interhand", {}).get("sequence"),
                    "category": quality.get("category"), "motion_bin": quality.get("motion_bin"),
                    "detected": detection is not None, "detector_score": None if detection is None else detection["score"],
                    "detector_count": len(detections), "mpjpe_mm": mpjpe,
                    "nmpjpe": None if mpjpe is None else mpjpe / hand["scale_mm"],
                    "all_3d_mpjpe_mm": all_3d, "scale_mm": hand["scale_mm"],
                    "visible_joints": int(hand["valid"].sum()),
                    "all_3d_valid_joints": int(hand["all_3d_valid"].sum()),
                    "mpjpe_joints": int(compared.sum()), "all_3d_mpjpe_joints": int(compared_all.sum()),
                    "elapsed_seconds": elapsed, "image": str(image_path), "image_sha256": _sha(image_path),
                })
        if index % 5 == 0:
            print(f"scored {index}/{len(receipts)}", flush=True)
    output = {"evaluator": runtime.provenance, "manifest_sha256": _sha(args.manifest),
              "metric_definitions": {
                  "mpjpe_mm_detected": "wrist-relative 21-joint Euclidean error, millimetres, detected hands only",
                  "nmpjpe_detected": "MPJPE divided by target visible-hand diagonal, detected hands only",
                  "nmpjpe_miss_inclusive": "same normalized error with every eligible missing hand assigned 1.0",
                  "all_3d_valid_mpjpe_mm_detected": "includes reliable occluded 3D joints; joint coverage is reported separately",
                  "joint_coverage": "compared finite joints divided by eligible visible or all-3D-valid joints; missing hands contribute zero compared joints",
                  "common_detected": "paired MPJPE only on case/seed/side hands detected by both native and Adapter",
              }, "variants": summarize_wilor_results(results), "results": results}
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["variants"], indent=2))


if __name__ == "__main__":
    main()
