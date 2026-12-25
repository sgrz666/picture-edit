"""保留至少一端属于 V12 补采的配对，旧对只用于评估姿态门变化。"""
import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
from features import read_feature, POSE_SHA
from inventory import BASE, REVIEWS, V12, PICS, signature, check, load, save, sha

SHARED = dict(pfrac_min=.06, pfrac_max=.68, ar_ratio_max=1.18, pfrac_ratio_max=1.8,
              pose_mean_min=.16, pose_max_min=.22, pose_mean_max=1.6, mask_pose_min=.16)
SFT = dict(face_min=.50, face_mean_min=.55, bg_min=.83, l1_max=26, person_col_min=.52, min_lap=100)
RL = dict(face_min=.38, face_mean_min=.42, bg_min=.55, l1_max=45, person_col_min=.50, min_lap=80)
HIST = dict(RL, bg_min=.50, l1_max=55)
TIERS = {"sft": SFT, "rl": RL, "v12_rl_thresholds": HIST}


def read_all(run, plan):
    done = load(run / "done-0.json")
    tag = done["model"]
    index = {}
    for rank in range(done["world"]):
        meta = load(run / f"models-{rank}.json")
        d = load(run / f"done-{rank}.json")
        if (signature(meta) != tag or signature(meta["pose"]) != POSE_SHA or d["model"] != tag
                or d["world"] != done["world"] or d["plan"] != signature(plan)):
            raise ValueError("shard signature mismatch")
        rows = (run / f"features-{rank}.jsonl").read_text().splitlines()
        if len(rows) != d["count"]:
            raise ValueError("partial shard")
        for line in rows:
            item = json.loads(line)
            if item["key"] in index:
                raise ValueError("duplicate shard key")
            index[item["key"]] = item["sha"]
    if index.keys() != {r["sha"] for r in plan["images"]}:
        raise ValueError("input coverage mismatch")
    records = []
    for r in plan["images"]:
        key = r["sha"]
        f = BASE / "data/cache" / tag / (key + ".npz")
        if sha(f) != index[key]:
            raise ValueError("cache content changed")
        records.append(dict(**r, **read_feature(f, key, tag)))
    return records, tag


def dedup(records):
    # 按原批次的 16×16 RGB 平均绝对差 < 3 去重。旧图和新图一起排序。
    kept = []
    pixels = np.empty((len(records), 768), dtype=np.int16)
    for x in sorted(records, key=lambda r: (-r["width"]*r["height"], r["rel"])):
        if x["status"] == "small_or_ui":
            continue
        arr = x["small"].reshape(-1).astype(np.int16)
        matches = np.flatnonzero(np.abs(pixels[:len(kept)] - arr).sum(axis=1) < 3 * 768)
        if len(matches):
            x.update(status="duplicate", duplicate_of=kept[matches[0]]["rel"])
        else:
            pixels[len(kept)] = arr
            kept.append(x)
    return [r for r in kept if r["status"] == "ok"]


def old_pairs(records):
    names = {Path(r["rel"]).name: r for r in records}
    if len(names) != len(records):
        raise ValueError("ambiguous filenames")
    out = set()
    for line in REVIEWS.read_text().splitlines():
        r = json.loads(line)
        if r["batch"] == 12:
            a, b = names[r["a"][2:]], names[r["b"][2:]]
            if a["new"] or b["new"]:
                raise ValueError("new candidate already in old review")
            out.add(tuple(sorted((a["sha"], b["sha"]))))
    return out


def geometry(a, b, m):
    fmin, mean, perm = m.match_two_faces(a["embs"], b["embs"])
    if fmin < HIST["face_min"] or mean < HIST["face_mean_min"]:
        return None
    ds = [m.PM.pose_diff(a["kps"][i], b["kps"][perm[i]]) for i in range(2)]
    if None in ds:
        return None
    return dict(face_min=fmin, face_mean=mean, perm=perm, pose_diffs=ds, pose_mean=sum(ds)/2)


def pose_ok(g):
    return (SHARED["pose_mean_min"] <= g["pose_mean"] <= SHARED["pose_mean_max"]
            and max(g["pose_diffs"]) >= SHARED["pose_max_min"])


def calibrate(records, m):
    old = load(V12 / "pairs/sft/pairs_manifest.json")["pairs"]
    names = {Path(x["rel"]).name: x for x in records if x["status"] == "ok"}
    diffs = []
    passed = 0
    for r in old:
        a, b = names.get(r["src_a"]), names.get(r["src_b"])
        if a and b and (g := geometry(a, b, m)):
            diffs.append(g["pose_mean"] - r["pose_mean"])
            passed += int(pose_ok(g))
    if not diffs:
        raise ValueError("no comparable historical SFT pairs")
    return dict(reference=len(old), comparable=len(diffs), pass_pose=passed,
                median_shift=float(np.median(diffs)), median_abs_shift=float(np.median(np.abs(diffs))))


def passes(s, tier):
    return (s["face_min"] >= tier["face_min"] and s["face_mean"] >= tier["face_mean_min"]
            and s["bg_sim"] >= tier["bg_min"] and s["l1_bg"] <= tier["l1_max"]
            and s["person_col_sim"] >= tier["person_col_min"] and min(s["sharpness_lap"]) >= tier["min_lap"])


def select(rows, m, previous):
    pairs, stats = [], Counter()
    eligible = [x for x in rows if x["lap"] >= HIST["min_lap"]
                and SHARED["pfrac_min"] <= x["person_frac"] <= SHARED["pfrac_max"]]
    for a, b in itertools.combinations(eligible, 2):
        if not (a["new"] or b["new"]):
            continue
        stats["combinations"] += 1
        ratios = (a["width"]/a["height"], b["width"]/b["height"])
        frac = (a["person_frac"], b["person_frac"])
        if (max(ratios)/min(ratios) > SHARED["ar_ratio_max"]
                or max(frac)/min(frac) > SHARED["pfrac_ratio_max"]):
            continue
        stats["shape"] += 1
        g = geometry(a, b, m)
        if not g or not pose_ok(g):
            continue
        stats["identity_pose"] += 1
        s = dict(**g, bg_sim=float(a["bg"] @ b["bg"]), l1_bg=float(np.abs(a["lab32"]-b["lab32"]).mean()),
                 person_col_sim=m.B.hist_similarity(a["person_hist"], b["person_hist"]),
                 sharpness_lap=[a["lap"], b["lap"]], person_frac=frac,
                 mask_pose=1. - m.B.mask_iou(a["mask"], b["mask"]))
        if s["mask_pose"] < SHARED["mask_pose_min"]:
            continue
        tiers = [k for k, tier in TIERS.items() if passes(s, tier)]
        if not tiers:
            continue
        key = tuple(sorted((a["sha"], b["sha"])))
        if key in previous:
            stats["old_pair"] += 1
            continue
        previous.add(key)
        pa, pb = Path(a["rel"]), Path(b["rel"])
        pairs.append(dict(**s, tiers=tiers, pair_id="v12r2_"+signature(key)[:20],
                          dir_a=pa.parent.name, dir_b=pb.parent.name, src_a=pa.name, src_b=pb.name,
                          sha_a=a["sha"], sha_b=b["sha"], cross_round=a["new"] != b["new"],
                          src_path_a=str(PICS/pa), src_path_b=str(PICS/pb)))
    return sorted(pairs, key=lambda r: (r["dir_a"], r["dir_b"], r["pair_id"])), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(BASE / "source"))
    import two_man_pair_mine as m
    run = args.run.resolve(strict=True)
    if run.parent != BASE / "output":
        raise ValueError("expected output/<run>")
    plan = load(BASE / "data/v12.json")
    check(plan)
    records, tag = read_all(run, plan)
    previous = old_pairs(records)
    valid = dedup(records)
    calibration = calibrate(records, m)
    pairs, stats = select(valid, m, previous)
    summary = dict(input_sha=plan["input_sha"], pose_backend="sdpose", model_sha=tag,
                   old_review_sha=sha(REVIEWS), script_sha=sha(Path(__file__)), calibration=calibration,
                   all=Counter(x["status"] for x in records), new=Counter(x["status"] for x in records if x["new"]),
                   new_notes=len({Path(x["rel"]).parent for x in records if x["new"]}), gates=stats)
    dest = run / "pairs"
    dest.mkdir()
    for name, cfg in TIERS.items():
        chosen = [r for r in pairs if name in r["tiers"]]
        (dest / name).mkdir()
        save(dest / name / "pairs_manifest.json", dict(pairs=chosen, total_pairs=len(chosen),
             criteria=SHARED | cfg, pose_backend="sdpose", model_sha=tag, input_sha=plan["input_sha"]))
        summary[name] = dict(pairs=len(chosen), cross_round=sum(x["cross_round"] for x in chosen),
                             new_images=len({x["sha"] for x in records if x["new"]} &
                                            {p[k] for p in chosen for k in ("sha_a", "sha_b")}))
    count = Counter(v for r in pairs for v in (r["sha_a"], r["sha_b"]))
    coverage = [{k: v for k, v in row.items() if not isinstance(v, np.ndarray)}
                | {"candidate_count_including_historical_thresholds": count[row["sha"]]} for row in records]
    save(dest / "coverage.json", coverage)
    save(dest / "review_queue.json", pairs)
    save(dest / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    main()
