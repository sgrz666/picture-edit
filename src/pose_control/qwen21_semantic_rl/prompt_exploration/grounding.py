"""Validate supplied facts against SDPose and hash-bound offline inference evidence."""

import json
from pathlib import Path
import numpy as np
from ..config import sha256_bytes, RegionConfigSpec
from ..study_pose import _target_poses, _HANDS

KEYS = ("person", "part", "relation", "other", "other_part")
JOINT = {
    "head": 0,
    "right_shoulder": 2,
    "right_elbow": 3,
    "right_wrist": 4,
    "left_shoulder": 5,
    "left_elbow": 6,
    "left_wrist": 7,
    "right_foot": 10,
    "left_foot": 13,
}


def _verified(root, asset, forbidden):
    if set(asset) != {"path", "sha256"} or asset["sha256"] in forbidden:
        raise ValueError("Invalid or forbidden evidence parent")
    path = (root / asset["path"]).resolve()
    if Path(asset["path"]).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Evidence outside catalog or unavailable")
    data = path.read_bytes()
    if sha256_bytes(data) != asset["sha256"]:
        raise ValueError("Changed evidence file")
    return data


def verify_sources(group, root):
    """A receipt binds producer, task, raw inputs and exact statements."""
    receipts = {}
    for fact in group.get("action_evidence", []):
        if root is None:
            raise ValueError("Evidence requires a catalog directory")
        digest = fact["source_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid receipt digest")
        if digest not in receipts:
            folder = Path(root).resolve()
            forbidden = {(group.get("target") or {}).get("sha256")}
            receipt = json.loads(_verified(folder, dict(path=f"evidence/{digest}.json", sha256=digest), forbidden))
            if (
                set(receipt) != {"schema", "source_sha256", "pose_sha256", "producer", "inputs", "facts"}
                or receipt["schema"] != "action-evidence-v1"
                or receipt["source_sha256"] != group["source"]["sha256"]
                or receipt["pose_sha256"] != group["pose"]["sha256"]
                or not isinstance(receipt["inputs"], list)
                or not receipt["inputs"]
                or not isinstance(receipt["facts"], list)
            ):
                raise ValueError("Unbound evidence chain")
            _verified(folder, receipt["producer"], forbidden)
            for asset in receipt["inputs"]:
                _verified(folder, asset, forbidden)
            receipts[digest] = receipt
        if {k: v for k, v in fact.items() if k != "source_sha256"} not in receipts[digest]["facts"]:
            raise ValueError("Evidence receipt does not support claimed relation")


def _points(pose, part):
    valid, xy = pose.wholebody_valid, pose.wholebody
    if part in JOINT:
        i = JOINT[part]
        return xy[[i]] if valid[i] else None
    if part.endswith(("_hand", "_palm", "_fingers")):
        slots, _ = _HANDS[part.split("_")[0] + "_hand"]
        pts = xy[slots][valid[slots]]
        return pts if len(pts) >= RegionConfigSpec.min_hand_joints else None
    slots = {
        "body": [2, 5, 8, 11],
        "torso": [2, 5, 8, 11],
        "left_arm": [5, 6, 7],
        "right_arm": [2, 3, 4],
        "left_leg": [11, 12, 13],
        "right_leg": [8, 9, 10],
    }.get(part, [])
    return xy[slots] if slots and valid[slots].all() else None


def grounded(description, req):
    """Original rows remain in the audit record. Only supported rows reach the compiler."""
    poses = _target_poses(req["target_people"], tuple(req["hw"]))
    diagonal = float(np.hypot(*req["hw"]))
    verified, rejected = {}, []
    for field, rows in description.items():
        verified[field] = []
        for index, row in enumerate(rows):
            r = row["relation"]
            if r not in ("near", "above", "below", "connects_to", "touches", "holds"):
                verified[field].append(row)
                continue
            left, right = (
                _points(poses[int(p[1]) - 1], part)
                for p, part in [(row["person"], row["part"]), (row["other"], row["other_part"])]
            )
            ok = left is not None and right is not None
            if ok:
                distance = float(np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2).min()) / diagonal
                if r in ("above", "below"):
                    dy = float(left[:, 1].mean() - right[:, 1].mean())
                    ok = dy < 0 if r == "above" else dy > 0
                else:
                    ok = distance <= RegionConfigSpec.interaction_proximity_ratio
                if r in ("touches", "holds"):
                    evidence = {
                        fact["kind"]
                        for fact in req["action_evidence"]
                        if fact["confidence"] >= 0.8 and all(row[k] == fact[k] for k in KEYS)
                    }
                    ok = ok and "visual_contact" in evidence and (r != "holds" or "grasp_pose" in evidence)
            if ok:
                verified[field].append(row)
            else:
                rejected.append(dict(field=field, index=index, relation=r))
    return verified, rejected
