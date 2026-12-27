"""Read-only analysis of frozen V3 scores. No model calls or image access."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parents[1] / "output"
POS = {"narrow_adhesion", "fused_fingers"}
NEG = {"natural_separated", "normal_closed_fingers"}


def read(name):
    lock = json.loads((OUT / "release_sha256.json").read_bytes())
    raw = (OUT.parent / name).read_bytes()
    if sha256(raw).hexdigest() != lock[name]:
        raise ValueError(name)
    return raw.decode("utf-8-sig")


def score(row, key):
    if key == "texture_risk":
        return -float(row["quality"])
    if key == "old_c1_fusion":
        return {"True": 1, "False": 0, "": None}[row[key]]
    if key.startswith(("vb", "rgb")):
        return float(row[key + "_anomaly"])
    return float(row[key + "_conf"]) if row[key + "_cls"] == "1" else 0.0


def group(row):
    return row["task_candidate"].split("/")[0], row["slot"]


def pairwise(rows, key, matched):
    pairs = Counter()
    groups = set()
    ids = set()
    per_task = Counter()
    for a in rows:
        if a["label"] not in POS:
            continue
        for b in rows:
            if b["label"] not in NEG or (matched and group(a) != group(b)):
                continue
            x, y = score(a, key), score(b, key)
            groups.add(group(a))
            ids.add((a["task_candidate"], a["slot"]))
            outcome = (
                "missing"
                if x is None or y is None
                else "win"
                if x > y
                else "tie"
                if x == y
                else "loss"
            )
            pairs[outcome] += 1
            if matched:
                per_task[group(a)[0], outcome] += 1
    denom = sum(pairs.values()) - pairs["missing"]
    return dict(
        pairs=pairs,
        distinct_positive_slots=len(ids),
        task_slots=len(groups),
        concordance=(pairs["win"] + pairs["tie"] / 2) / denom if denom else None,
        by_task={
            task: {k: n for (t, k), n in per_task.items() if t == task}
            for task in sorted(set(t for t, k in per_task))
        },
    )


def main():
    rows = list(csv.DictReader(StringIO(read("output/hand_scores.csv"))))
    summary = json.loads(read("output/evaluation_summary.json"))
    assert len({(r["task_candidate"], r["slot"]) for r in rows}) == len(rows) == 320
    cases = [r for r in rows if r["label"] in POS]
    controls = [r for r in rows if r["label"] in NEG]
    assert (len(cases), len(controls)) == (22, 172)
    result = {}
    for key in [
        "spaceA",
        "spaceB",
        "spaceC",
        "bgrA",
        "bgrB",
        "bgrC",
        "vbB",
        "vbC",
        "rgbB",
        "rgbC",
        "texture_risk",
    ]:
        auc = pairwise(rows, key, False)["concordance"]
        if key != "texture_risk":
            assert abs(auc - summary["split"]["all"][key]["rank"]["roc_auc"]) < 1e-9
        d = {
            "auc": auc,
            "matched": pairwise(rows, key, True),
            "medians": {
                label: median(score(r, key) for r in rows if r["label"] == label)
                for label in sorted(POS | NEG)
            },
        }
        if key.startswith(("space", "bgr")):
            d["positive_results"] = Counter(r[key + "_default"] for r in cases)
            d["positive_class_above_floor"] = Counter(
                r[key + "_cls"] or "missing" for r in cases
            )
        result[key] = d
    old = [r for r in rows if r["task_candidate"] < "Task_006"]
    assert len(old) == 160
    result["historical_pairs"] = {
        k: pairwise(old, k, True)
        for k in ["old_c1_fusion", "spaceA", "vbB", "texture_risk"]
    }
    result["fusions"] = [
        (r["task_candidate"], r["slot"], score(r, "vbB"), r["spaceC_default"])
        for r in cases
        if r["label"] == "fused_fingers"
    ]
    review = json.loads(read("data/review.json"))
    details = {(k, h["slot"]): h for k, f in review.items() for h in f["hands"]}
    dimensions = []
    for row in rows:
        hand = details[row["task_candidate"], row["slot"]]
        assert hand["label"] == row["label"]
        x, y, xx, yy = hand["box"]
        dimensions.append((row, xx - x, yy - y))
    result["crop_diagnostics"] = {}
    for label in sorted(POS | NEG):
        group_rows = [(r, w, h) for r, w, h in dimensions if r["label"] == label]
        result["crop_diagnostics"][label] = dict(
            n=len(group_rows),
            square=sum(w == h for _, w, h in group_rows),
            vb_hits_square=sum(
                w == h and r["vbB_default"] == "alarm" for r, w, h in group_rows
            ),
            median_short_side=median(min(w, h) for _, w, h in group_rows),
            passed_count_gate=sum(float(r["ready"]) >= 0.5 for r, _, _ in group_rows),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
