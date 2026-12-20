"""Run only with the repository SDPose interpreter. Fix target eligibility before rollout."""

import sys
from pathlib import Path
import math
from statistics import mean

import cv2
import numpy as np

from assets import digest, read, require, write, verify
from src.evaluation import sdpose


def overlap(a, b):
    def area(r):
        return max(0, r[2] - r[0]) * max(0, r[3] - r[1])

    common = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return common / max(1.0, area(a) + area(b) - common)


def person_result(person, rect):
    xy, conf = np.asarray(person["points"]), np.asarray(person["scores"])
    require(xy.shape == (134, 2) and conf.shape == (134,), "geometry134")
    x, y, right, bottom = rect
    ok = sdpose.valid_joints(xy, conf, right, bottom) & (xy[:, 0] >= x) & (xy[:, 1] >= y)
    return dict(box=person["box_xyxy"], xy=np.where(ok[:, None], xy, 0.0).tolist(), ok=ok.tolist())


def fixed(runtime, folder, refs):
    data = {}
    for pid, r in refs.items():
        gt = folder / (pid + "-target.png")
        require(digest(gt) == r["target_sha"], pid)
        im = cv2.imread(str(gt))
        people = sdpose.score_people(im, runtime)
        rect = r["valid_rect"]
        target = person_result(people[0], rect) if people else None
        src = cv2.imread(str(verify(r["source"])))
        x, y, right, bottom = rect
        boxes = []
        if target and abs(src.shape[1] / src.shape[0] - (right - x) / (bottom - y)) < 0.01:
            aligned = np.zeros_like(im)
            aligned[y:bottom, x:right] = cv2.resize(src, (right - x, bottom - y))
            source = sdpose.score_people(aligned, runtime)
            if source:
                boxes = [p["box_xyxy"] for p in source + people]
                require(cv2.imwrite(str(folder / (pid + "-aligned.png")), aligned), pid)
        data[pid] = dict(target=target, rect=rect, exclude=boxes)
    return data


def score(runtime, dest, pid, r):
    path = dest / (pid + ".png")
    require(digest(path) == read(dest / (pid + ".json"))["sha256"], pid)
    im = cv2.imread(str(path))
    people = sdpose.score_people(im, runtime)
    tgt = r["target"]
    if tgt is None:
        return dict(
            body17=None,
            hands42=None,
            head5=None,
            bg_box_l1=None,
            people=len(people),
            matched=None,
            status="target_missing",
        )
    det = max(people, key=lambda p: overlap(p["box_xyxy"], tgt["box"]), default=None)
    pred = None
    if det and overlap(det["box_xyxy"], tgt["box"]) >= 0.1:
        pred = person_result(det, r["rect"])
    eligible = np.asarray(tgt["ok"])
    good = np.zeros(134, bool)
    if pred:
        dist = np.linalg.norm(np.asarray(pred["xy"]) - np.asarray(tgt["xy"]), axis=1)
        good = np.asarray(pred["ok"]) & (dist < 0.02 * math.hypot(*im.shape[:2]))

    def pck(slots):
        ids = np.array(list(slots))
        return float(good[ids][eligible[ids]].mean()) if eligible[ids].any() else None

    x, y, right, bottom = r["rect"]
    bg = None
    if r["exclude"]:
        mask = np.zeros(im.shape[:2], bool)
        mask[y:bottom, x:right] = True
        for a, b, c, d in r["exclude"]:
            mask[max(0, int(b) - 12) : int(d) + 13, max(0, int(a) - 12) : int(c) + 13] = False
        if mask.sum() >= 0.03 * mask.size:
            src = cv2.imread(str(dest.parent / (pid + "-aligned.png")))
            bg = float(cv2.absdiff(im, src)[mask].mean() / 255.0)
    return dict(
        body17=pck(sdpose.COCO17_FROM_GEOMETRY134),
        hands42=pck(range(92, 134)),
        head5=pck(sdpose.COCO17_FROM_GEOMETRY134[:5]),
        bg_box_l1=bg,
        people=len(people),
        matched=pred is not None,
    )


def main(dest, prepare):
    lock = sdpose.scoring_identity()
    lock.update(pose_backend="sdpose", slots="geometry134", pck_diagonal=0.02, code=digest(sdpose.__file__))
    runtime = sdpose.load_scoring_runtime(device="cuda")
    if prepare:
        data = fixed(runtime, dest, read(dest / "fixed.json"))
        write(dest / "pose_targets.json", dict(lock=lock, data=data))
        return
    source = read(dest.parent / "pose_targets.json")
    require(source["lock"] == lock, "pose backend changed")
    results = {k: score(runtime, dest, k, r) for k, r in source["data"].items()}
    summary = {}
    for key in ("body17", "hands42", "head5", "bg_box_l1", "matched"):
        values = [r[key] for r in results.values() if r[key] is not None]
        summary[key] = dict(n=len(values), mean=mean(values) if values else None)
    write(dest / "pose.json", dict(lock=lock, summary=summary, rows=results))


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--prepare" in sys.argv)
