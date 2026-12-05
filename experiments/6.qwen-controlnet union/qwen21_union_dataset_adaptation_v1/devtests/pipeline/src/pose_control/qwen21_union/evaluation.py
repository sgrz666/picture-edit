"""方案 B 的姿态对应、严格计分与按组汇总；检测器只在评估时加载。"""
from __future__ import annotations
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import numpy as np


def _inside(points, size=(512, 512)):
    xy = np.asarray(points, dtype=float)
    return np.isfinite(xy).all(axis=-1) & (xy[:, 0] >= 0) & (xy[:, 0] < size[0]) & (xy[:, 1] >= 0) & (xy[:, 1] < size[1])


def torso_length(points):
    xy = np.asarray(points, dtype=float)
    if len(xy) > 11 and np.isfinite(xy[[1, 8, 11]]).all():
        distance = float(np.linalg.norm(xy[1] - (xy[8] + xy[11]) / 2))
        if distance > 1:
            return distance
    valid = xy[np.isfinite(xy).all(axis=-1)]
    return max(1.0, float(np.ptp(valid[:, 1])) * .3) if len(valid) else 1.0


def strict_pose_metrics(requested, scores, generated=None, generated_scores=None, *, torso=None, size=(512, 512)):
    requested = np.asarray(requested, dtype=float)
    valid_requested = (np.asarray(scores) >= .25) & np.isfinite(requested).all(axis=-1)
    n = int(valid_requested.sum())
    in_frame = _inside(requested, size)
    if generated is None:
        generated = np.full_like(requested, np.nan)
        generated_scores = np.zeros(len(requested))
    generated = np.asarray(generated, dtype=float)
    if generated.shape != requested.shape:
        raise ValueError("requested and generated landmark shapes differ")
    valid_generated = _inside(generated, size) & (np.asarray(generated_scores) >= .25)
    shared = valid_requested & in_frame & valid_generated
    denominator = torso_length(requested) if torso is None else max(float(torso), 1.0)
    errors = np.linalg.norm(requested - generated, axis=-1) / denominator
    result = dict(requested=n, requested_outside=int((valid_requested & ~in_frame).sum()), detected=int(shared.sum()),
                  detector_coverage=float(shared.sum() / n) if n else None,
                  mpjpe_norm=float(errors[shared].mean()) if shared.any() else None)
    for key, threshold in (("01", .1), ("02", .2), ("05", .5)):
        hits = int((shared & (errors <= threshold)).sum())
        result[f"pck_{key}_strict"] = hits / n if n else None
        result[f"pck_{key}_in_frame"] = hits / int((valid_requested & in_frame).sum()) if (valid_requested & in_frame).any() else None
    return result


def _centre(points, scores):
    points, scores = np.asarray(points), np.asarray(scores)
    if len(points) > 11 and (scores[[8, 11]] >= .25).all() and np.isfinite(points[[8, 11]]).all():
        return points[[8, 11]].mean(axis=0)
    valid = np.isfinite(points[:24]).all(axis=-1) & (scores[:24] >= .25)
    return np.median(points[:24][valid], axis=0) if valid.any() else np.array([np.nan, np.nan])


def assign_people(requested, detected):
    """几何匹配；不以外观选择检测人物，不重复使用同一检测。"""
    if not requested:
        return dict(mapping=[], ambiguous=False, cost_margin=None)
    source_centres = [_centre(*one) for one in requested]
    centres = [_centre(one["points"], one["scores"]) for one in detected]
    candidates = list(range(len(centres)))
    candidates += [None] * max(0, len(requested) - len(centres))
    costs = []
    for mapping in set(permutations(candidates, len(requested))):
        cost = 0.0
        for centre, index in zip(source_centres, mapping):
            cost += float(np.linalg.norm(centre - centres[index])) if index is not None and np.isfinite(centre).all() and np.isfinite(centres[index]).all() else 1e6
        costs.append((cost, mapping))
    costs.sort(key=lambda one: (one[0], tuple(-1 if x is None else x for x in one[1])))
    margin = costs[1][0] - costs[0][0] if len(costs) > 1 else None
    return dict(mapping=list(costs[0][1]), ambiguous=margin is not None and margin < 5,
                cost=float(costs[0][0]), cost_margin=float(margin) if margin is not None else None)


def aggregate_metrics(rows):
    """先平均 seed，再平均样本，再按独立 group 做宏平均。"""
    samples = defaultdict(list)
    for row in rows:
        samples[(row["dataset"], row["arm"], row["group_id"], row["sample_id"])].append(row)
    groups = defaultdict(list)
    metrics = ("pck_01_strict", "pck_02_strict", "mpjpe_norm", "detector_coverage", "appearance_mean", "seconds")
    for (dataset, arm, group, sample), values in samples.items():
        record = {}
        for key in metrics:
            numbers = [float(v[key]) for v in values if v.get(key) is not None and np.isfinite(v[key])]
            record[key] = float(np.mean(numbers)) if numbers else None
        groups[(dataset, arm, group)].append(record)
    datasets = defaultdict(list)
    for (dataset, arm, group), values in groups.items():
        record = dict(group_id=group, samples=len(values))
        for key in metrics:
            numbers = [v[key] for v in values if v[key] is not None]
            record[key] = float(np.mean(numbers)) if numbers else None
        datasets[(dataset, arm)].append(record)
    result = []
    for (dataset, arm), values in sorted(datasets.items()):
        record = dict(dataset=dataset, arm=arm, groups=len(values), samples=sum(v["samples"] for v in values), per_group=values)
        for key in metrics:
            numbers = [v[key] for v in values if v[key] is not None]
            output_key = "pck_02_group_macro" if key == "pck_02_strict" else key + "_group_macro"
            record[output_key] = float(np.mean(numbers)) if numbers else None
        result.append(record)
    return result


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
