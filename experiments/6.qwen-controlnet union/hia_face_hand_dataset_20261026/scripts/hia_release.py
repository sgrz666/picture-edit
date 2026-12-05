"""Seal an HIA release only after fresh structure and successful source verification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import uuid

from hia_finalize import verify_dataset


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_similarity(left, right):
    import cv2
    import numpy as np
    a = cv2.resize(left, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(right, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    mae = float(np.mean(np.abs(a - b)))
    ac, bc = a - a.mean(), b - b.mean()
    denominator = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    ncc = float(np.sum(ac * bc) / denominator) if denominator > 1.e-6 else (1.0 if mae == 0 else 0.0)
    return {"mae_128_rgb": mae, "ncc_128_rgb": ncc, "confirmed": bool(mae <= 5 and ncc >= .995)}


def duplicate_verification(root):
    import cv2
    from hia_identity import near_duplicate_links
    rows = [json.loads(line) for split in ("train", "val", "test")
            for line in (root / "manifests" / f"{split}.jsonl").read_text().splitlines() if line.strip()]
    by_id = {row["frame_id"]: row for row in rows}
    audit = near_duplicate_links(rows, max_per_clip=max(1, len(rows)), full_export_audit=True)
    evidence, errors = [], list(audit["errors"])
    for neighbor in audit["neighbors"]:
        left, right = by_id[neighbor["frame_a"]], by_id[neighbor["frame_b"]]
        a, b = cv2.imread(left["rgb_path"]), cv2.imread(right["rgb_path"])
        if a is None or b is None:
            errors.append({"reason": "cannot decode duplicate candidate", "frame_a": left["frame_id"], "frame_b": right["frame_id"]})
            continue
        item = {**neighbor, **pixel_similarity(a, b), "split_a": left["split"], "split_b": right["split"]}
        evidence.append(item)
    cross = [item for item in evidence if item["confirmed"] and item["split_a"] != item["split_b"]]
    return {"passed": not errors and not cross, "frames_checked": len(rows), "scope": "all_exported_frames",
            "candidate_count": len(evidence), "confirmed_cross_split_count": len(cross), "errors": errors,
            "method": "pHash64 Hamming<=4/RGBmean<=15 candidates; 128x128 RGB MAE<=5 and NCC>=0.995 confirmation",
            "neighbors": evidence, "cross_split_duplicates": cross}


def publish_json(path, result):
    staging = path.parent / ".metadata_staging"
    staging.mkdir(exist_ok=True)
    staged = staging / (uuid.uuid4().hex + "_" + path.name)
    with staged.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(staged, path)


def seal(root):
    root = Path(root)
    report = verify_dataset(root, check_hashes=True)
    if not report["passed"]:
        raise RuntimeError("structure verification failed: " + str(report["errors"]))
    summary = json.loads((root / "summary.json").read_text())
    source = json.loads((root / "source_verification.json").read_text())
    count = sum(value["frames"] for value in summary["splits"].values())
    if source.get("passed") is not True or source.get("verified_frames") != count:
        raise RuntimeError("source roundtrip verification missing, failed, or count mismatch")
    if any(value["frames"] < 1 or value["pairs"] < 1 for value in summary["splits"].values()):
        raise RuntimeError("every split must contain verified frames and usable motion pairs")
    duplicates = duplicate_verification(root)
    if not duplicates["passed"]:
        raise RuntimeError("duplicate verification failed: " + json.dumps(duplicates))
    publish_json(root / "near_duplicate_verification.json", duplicates)
    evidence = ["summary.json", "verification.json", "source_verification.json", "quality_review.json", "identity_audit.json", "split_registry.json", "selection_audit.json", "near_duplicate_verification.json"]
    result = {"schema": "hia_release_ready_v1", "passed": True, "frames": count, "splits": summary["splits"],
              "evidence_sha256": {name: file_hash(root / name) for name in evidence},
              "visual_review_type": "model_visual_review_not_human_annotation", "source_roundtrip_verified": True}
    target = root / "READY.json"
    if target.exists():
        raise FileExistsError(target)
    publish_json(target, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    print(json.dumps(seal(args.root), ensure_ascii=False))
