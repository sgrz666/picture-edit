"""按 V3 独立盲标冻结疑似粘连手框，SDPose 只读取待修复的生成整图。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

V3 = Path("/data/shangguanrz/pic-edit-experiments/RL/双人纯视觉质量评分与指缝奖励V3离线实验-20261224")
BLIND_SHA = "3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4"
REPO = Path("/home/shangguanrz/project/pic-edit")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path, expected=None):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return digest


def display_refs(tm, private):
    review = private["human_review_assets"]
    paths = {"source": tm["references"]["source_path"],
             "gt": review["target_gt_path"], "pose": review["target_pose_path"]}
    hashes = {}
    reasons = []
    cond = Path(paths["gt"]).parent / "manifest.json" if paths["gt"] else None
    if not cond or not cond.is_file():
        raise FileNotFoundError(f"Missing pairing manifest: {cond}")
    meta = read(cond)
    group, = [g for g in meta["groups"] if g["group_id"] == private["group_id"]]
    if meta["pose_backend"] != "sdpose":
        raise ValueError(f"Unexpected skeleton backend: {cond}")
    for key, role in (("source", "source"), ("gt", "target"), ("pose", "pose")):
        snapshot = cond.parent / group[role]["path"]
        hashes[key] = sha(snapshot, group[role]["sha256"])
        if not paths[key] or not Path(paths[key]).is_file():
            paths[key] = str(snapshot)
            reasons.append(f"{key} 采用配对清单中已校验的文件")
        elif sha(paths[key]) != hashes[key]:
            with Image.open(paths[key]) as a, Image.open(snapshot) as b:
                if a.size != b.size or a.convert("RGB").tobytes() != b.convert("RGB").tobytes():
                    raise ValueError(f"Reference pixels mismatch: {paths[key]} vs {snapshot}")
            paths[key] = str(snapshot)
    sha(tm["references"]["source_path"], tm["source_sha256"])
    valid_rect = meta["canvas"]["target"]["valid_rect"]
    return dict(refs=paths, refs_sha256=hashes, valid_rect=valid_rect,
                condition_manifest=str(cond), condition_sha256=sha(cond),
                note="；".join(["配对清单中的源图、GT 和 SDPose 骨架仅供报告展示，未送入修复或姿态检测"] + reasons))


def select(root):
    blind = root / "data/v3_blind_visual_reference.json"
    sha(blind, BLIND_SHA)
    private = read(root / "private/task_anonymization_map.json")["by_anon_id"]
    records = {}
    for task, ref in read(blind)["tasks"].items():
        by_candidate = {}
        for key, label in ref["finger_separation"].items():
            cid, hand = key.split("_", 1)
            if (label in {"narrow_adhesion", "fused_fingers"} and
                    ref["whole_body"][cid] in {"local_only_defect", "normal_body"}):
                by_candidate.setdefault(cid, []).append((hand, label))
        if not by_candidate:
            continue
        manifest = root / "dataset" / task / "task_manifest_anon.json"
        tm = read(manifest)
        if tm["anon_task_id"] != task:
            raise ValueError(f"Invalid task: {manifest}")
        refs = display_refs(tm, private[task])
        for cid, targets in by_candidate.items():
            candidate = tm["candidates"][cid]
            path = candidate["full_path"]
            digest = sha(path, candidate["full_sha256"])
            image = Image.open(path).convert("RGB")
            if candidate["candidate_id"] != cid or list(image.size) != candidate["full_wh"]:
                raise ValueError(f"Candidate mismatch: {path}")
            rois = []
            for hand, label in targets:
                roi, = [r for r in candidate["rois"].values() if r["region_id"] == hand]
                sha(roi["path"], roi["png_sha256"])
                box = roi["crop_xyxy"]
                pixels = image.crop(box).tobytes()
                if (hashlib.sha256(pixels).hexdigest() != roi["pixels_sha256"] or
                        Image.open(roi["path"]).convert("RGB").tobytes() != pixels):
                    raise ValueError(f"ROI mismatch: {task}/{cid}/{hand}")
                rois.append(dict(id=hand, box=box, label=label, pixels_sha256=roi["pixels_sha256"]))
            name = f"{task}_{cid}"
            records[name] = dict(sample=name, image_path=path, image_sha256=digest,
                                 image_wh=list(image.size), targets=rois,
                                 manifest_sha256=sha(manifest), **refs)
    if len({r["image_sha256"] for r in records.values()}) != 14 or sum(
            len(r["targets"]) for r in records.values()) != 16:
        raise ValueError("Unexpected selection")
    return records


def person_record(person, rect):
    points = np.asarray(person["points"], dtype=float)
    scores = np.asarray(person["scores"], dtype=float)
    if points.shape != (134, 2) or scores.shape != (134,):
        raise ValueError("Expected geometry134")
    x0, y0, x1, y1 = rect
    valid = (np.isfinite(points).all(axis=1) & np.isfinite(scores) & (scores >= 0.30)
             & (points >= [x0, y0]).all(axis=1) & (points < [x1, y1]).all(axis=1))
    return dict(points=np.where(valid[:, None], points, -1).tolist(),
                scores=np.where(valid, scores, 0).tolist(), box=person["box_xyxy"],
                box_score=float(person["box_score"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-root", type=Path, default=V3)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    records = select(args.v3_root)
    for name, rec in records.items():
        print(name, rec["image_wh"], rec["valid_rect"], [t["box"] for t in rec["targets"]], flush=True)
    if args.audit_only:
        return
    out = args.root / "data/v3.json"
    if out.exists():
        raise FileExistsError(out)
    os.environ.setdefault("CUDA_HOME", "/home/shangguanrz/nihaochen/envs/qwen21")
    sys.path.insert(0, str(REPO))
    from src.evaluation import sdpose

    identity = sdpose.scoring_identity()
    if (identity["backend"], identity["order"], identity["score_threshold"]) != ("sdpose", "geometry", 0.30):
        raise ValueError("SDPose configuration changed")
    print("SDPose identity", json.dumps(identity, ensure_ascii=False), flush=True)
    runtime = sdpose.load_scoring_runtime(device="cuda")
    for name, rec in records.items():
        raw = Path(rec["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != rec["image_sha256"]:
            raise ValueError(f"Image changed: {name}")
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        people, raw_count = sdpose.score_people(
            bgr, runtime, sort_by="x_center", min_area=5000.0, return_stats=True)
        rec.update(raw_persons_detected=int(raw_count), fg_persons_detected=len(people),
                   people=[person_record(p, rec["valid_rect"]) for p in people])
        print(name, raw_count, len(people), flush=True)
    obj = dict(pose_backend="sdpose", scoring_identity=identity, records=records,
               sdpose_sha256=sha(sdpose.__file__), blind_sha256=BLIND_SHA, min_area=5000.0,
               script_sha256=sha(__file__))
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(out, sha(out), flush=True)


if __name__ == "__main__":
    main()
