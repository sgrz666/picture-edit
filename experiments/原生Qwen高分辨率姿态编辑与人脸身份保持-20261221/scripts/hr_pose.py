"""Resolution-normalized SDPose-Wholebody + YOLO11x evaluation (strictly per docs/SDPOSE_POSE_EVAL_SPEC.md).

Must be run with the repository SDPose interpreter:
  CUDA_HOME=/home/shangguanrz/nihaochen/envs/qwen21 \
  /data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python hr_pose.py <exp_root> ...
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

import cv2
import numpy as np

sys.path.insert(0, "/home/shangguanrz/project/pic-edit")
from src.evaluation import sdpose  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def overlap(a, b):
    def area(r):
        return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])

    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return common / max(1e-9, area(a) + area(b) - common)


def extract_person_norm(person, h: int, w: int):
    """Extract geometry134 points normalized to [0, 1] x [0, 1] of the image canvas (unpadded)."""
    xy = np.asarray(person["points"], dtype=np.float64)
    conf = np.asarray(person["scores"], dtype=np.float64)
    assert xy.shape == (134, 2) and conf.shape == (134,), "geometry134 required"
    ok = sdpose.valid_joints(xy, conf, w, h)
    xy_norm = np.where(ok[:, None], xy / np.array([float(w), float(h)]), 0.0)
    box = np.asarray(person["box_xyxy"], dtype=np.float64)
    box_norm = (box / np.array([float(w), float(h), float(w), float(h)])).tolist()
    return dict(box_norm=box_norm, xy_norm=xy_norm.tolist(), ok=ok.tolist())


def prepare_targets(runtime, exp_root: Path):
    samples = json.loads((exp_root / "data/samples.json").read_text(encoding="utf8"))
    all_specs = samples["val_16"] + samples["special_test6"]
    targets = {}
    for sp in all_specs:
        pid = sp["pair_id"]
        gt_p = Path(sp["target_rgb"]["path"])
        im = cv2.imread(str(gt_p))
        h, w = im.shape[:2]
        people = sdpose.score_people(im, runtime)
        # Pick largest foreground person if multiple
        det = max(people, key=lambda p: (p["box_xyxy"][2] - p["box_xyxy"][0]) * (p["box_xyxy"][3] - p["box_xyxy"][1]), default=None)
        targets[pid] = {
            "gt_hw": [h, w],
            "gt_sha256": sp["target_rgb"]["sha256"],
            "raw_people": len(people),
            "target": extract_person_norm(det, h, w) if det is not None else None,
        }
    lock = sdpose.scoring_identity()
    lock.update(pose_backend="sdpose", slots="geometry134", pck_diagonal=0.02, code=sha256_file(Path(sdpose.__file__)))
    out_p = exp_root / "output/metrics/sdpose_gt_targets.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"lock": lock, "targets": targets}, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Prepared SDPose GT targets for {len(targets)} pairs -> {out_p}", flush=True)


def score_arm(runtime, exp_root: Path, arm_dir: Path):
    gt_doc = json.loads((exp_root / "output/metrics/sdpose_gt_targets.json").read_text(encoding="utf8"))
    lock = sdpose.scoring_identity()
    lock.update(pose_backend="sdpose", slots="geometry134", pck_diagonal=0.02, code=sha256_file(Path(sdpose.__file__)))
    assert gt_doc["lock"] == lock, "SDPose scoring lock changed"

    results = {}
    for rec_p in sorted(arm_dir.glob("*.json")):
        if rec_p.name in ("pose.json", "metrics.json"):
            continue
        rec = json.loads(rec_p.read_text(encoding="utf8"))
        pid = rec["pair_id"]
        if rec.get("oom") or not rec.get("final_image_path"):
            continue
        img_p = Path(rec["final_image_path"])
        im = cv2.imread(str(img_p))
        h, w = im.shape[:2]
        people = sdpose.score_people(im, runtime)
        gt_entry = gt_doc["targets"][pid]
        tgt = gt_entry["target"]
        gt_h, gt_w = gt_entry["gt_hw"]
        if tgt is None:
            results[pid] = dict(body17=None, hands42=None, head5=None, people=len(people), matched=None, status="target_missing")
            continue

        # Match detected person to GT target in normalized coordinates
        best_p, best_ov = None, -1.0
        for p in people:
            bn = [p["box_xyxy"][0] / w, p["box_xyxy"][1] / h, p["box_xyxy"][2] / w, p["box_xyxy"][3] / h]
            ov = overlap(bn, tgt["box_norm"])
            if ov > best_ov:
                best_ov, best_p = ov, p
        pred = extract_person_norm(best_p, h, w) if (best_p is not None and best_ov >= 0.10) else None
        eligible = np.asarray(tgt["ok"], dtype=bool)
        good = np.zeros(134, dtype=bool)
        if pred is not None:
            # Map both normalized coordinates into canonical GT pixel frame so PCK@0.02*diag is 100% scale-invariant
            scale_xy = np.array([float(gt_w), float(gt_h)], dtype=np.float64)
            p_px = np.asarray(pred["xy_norm"], dtype=np.float64) * scale_xy
            t_px = np.asarray(tgt["xy_norm"], dtype=np.float64) * scale_xy
            dist = np.linalg.norm(p_px - t_px, axis=1)
            good = np.asarray(pred["ok"], dtype=bool) & (dist < 0.02 * math.hypot(gt_h, gt_w))

        def pck(slots):
            ids = np.array(list(slots))
            return float(good[ids][eligible[ids]].mean()) if eligible[ids].any() else None

        results[pid] = dict(
            body17=pck(sdpose.COCO17_FROM_GEOMETRY134),
            hands42=pck(range(92, 134)),
            head5=pck(sdpose.COCO17_FROM_GEOMETRY134[:5]),
            people=len(people),
            exact_one_person=(len(people) == 1),
            matched=(pred is not None),
            match_iou=round(float(best_ov), 4) if best_ov >= 0 else 0.0,
        )

    summary = {}
    for k in ("body17", "hands42", "head5", "matched", "exact_one_person"):
        vals = [r[k] for r in results.values() if r.get(k) is not None]
        summary[k] = dict(n=len(vals), mean=float(mean(vals)) if vals else None)
    out_p = arm_dir / "pose.json"
    out_p.write_text(json.dumps({"lock": lock, "summary": summary, "rows": results}, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"SDPose scored {arm_dir.name} ({len(results)} pairs): body17={summary['body17']['mean']} hands42={summary['hands42']['mean']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_root", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--arm-dir", type=Path, default=None)
    args = parser.parse_args()
    runtime = sdpose.load_scoring_runtime(device="cuda")
    if args.prepare:
        prepare_targets(runtime, args.exp_root)
    if args.arm_dir is not None:
        score_arm(runtime, args.exp_root, args.arm_dir)


if __name__ == "__main__":
    main()
