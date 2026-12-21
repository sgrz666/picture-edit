"""Recompute the report from local artifacts without loading any model."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from urllib.parse import unquote
import argparse
import json
import math
import random
import re


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def check(valid, msg):
    if not valid:
        raise ValueError(str(msg))


def avg(xs):
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None


def load(split, arm, lock):
    folder = split / arm
    result = read(folder / "metrics.json")
    pose = read(folder / "pose.json")
    check(
        pose["lock"] == lock
        and lock["pose_backend"] == "sdpose"
        and lock["slots"] == "geometry134"
        and lock["score_threshold"] == 0.30,
        arm,
    )
    data = {}
    notes = defaultdict(list)
    for row in result["rows"]:
        key = row["pair"]
        png = folder / (key + ".png")
        check(key not in data and row == read(png.with_suffix(".json")), key)
        check(sha256(png.read_bytes()).hexdigest() == row["sha256"], png)
        check(row["assigned"] == (row["w600k"] is not None), key)
        notes[row["note"]].append((1 + row["w600k"]) / 2 if row["assigned"] else 0.0)
        data[key] = row
    check(set(data) == set(pose["rows"]), arm)
    check(sum(not v["assigned"] for v in data.values()) == result["misses"], arm)
    for name, k in [("w600k", "raw_w600k"), ("glint", "glint"), ("nme", "nme")]:
        check(abs(avg(r[name] for r in data.values()) - result[k]) < 1.0e-9, arm)
    by_note = {k: mean(v) for k, v in notes.items()}
    check(abs(mean(by_note.values()) - result["score"]) < 1.0e-9, arm)
    for k, rec in pose["summary"].items():
        vals = [r[k] for r in pose["rows"].values() if r[k] is not None]
        check(len(vals) == rec["n"] and avg(vals) == rec["mean"], k)
    return {k: v for k, v in result.items() if k != "rows"}, data, by_note


def paired(ref, cand):
    _, a, notes_a = ref
    _, b, notes_b = cand
    check(a.keys() == b.keys() and notes_a.keys() == notes_b.keys(), "pairing")
    delta = [notes_b[k] - notes_a[k] for k in sorted(notes_a)]
    rng = random.Random(42)
    boot = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    result = dict(
        notes=len(delta),
        note_wins=sum(d > 0 for d in delta),
        score_delta=mean(delta),
        note_bootstrap_95=[boot[249], boot[9749]],
        same_png=0,
        joint_wins=0,
        joint_n=0,
    )
    for k, r in a.items():
        s = b[k]
        check(s["note"] == r["note"], k)
        result["same_png"] += int(r["sha256"] == s["sha256"])
        if None not in (r["w600k"], s["w600k"], r["nme"], s["nme"]):
            result["joint_n"] += 1
            result["joint_wins"] += int(s["w600k"] > r["w600k"] and s["nme"] <= r["nme"])
    for name in ["w600k", "glint", "nme"]:
        values = [b[k][name] - v[name] for k, v in a.items() if None not in (v[name], b[k][name])]
        result[name] = dict(
            n=len(values),
            delta=mean(values),
            median=median(values),
            increases=sum(x > 0 for x in values),
            decreases=sum(x < 0 for x in values),
        )
    return result


def summary(root):
    log = [json.loads(x) for x in (root / "training.jsonl").read_text().splitlines()]
    check([r["update"] for r in log] == list(range(1, 4001)), "steps")
    check(all(len(r["micro"]) == 4 and 0 < r["grad_norm"] < math.inf for r in log), "gradients")
    check(
        all(
            [i for i, m in enumerate(r["micro"]) if "id" in m] == ([0] if r["update"] > 500 else [])
            for r in log
        ),
        "wrong ID schedule",
    )
    micros = [m for r in log for m in r["micro"]]
    check(all(0 < m["id_norm"] < math.inf for m in micros if "id_norm" in m), "identity gradient")
    signature = read(root / "run.json")["signature"]
    info = dict(
        steps=len(log),
        draws=len(micros),
        distinct_pairs=len({m["pair"] for m in micros}),
        id_steps=sum("id" in m for m in micros),
        id_gradient_checks=sum("id_norm" in m for m in micros),
        peak_gib=max(r["peak_gib"] for r in log),
        signature=signature,
    )
    selected = read(root / "selected.json")
    best = selected["checkpoint"]
    complete = read(root / "complete.json")
    check(
        complete["selected"] == best and complete["last"] == read(root / "update_04000.commit.json"),
        "selection",
    )
    info["best"] = {k: best[k] for k in ("step", "path", "sha256")}
    for name, count, arms in [
        ("验证集", 40, ["原生Qwen"] + [f"静态身份第{i}步" for i in signature["steps"]]),
        ("测试集", 64, ["原生Qwen", "原生Qwen复跑", "验证集最高身份分"]),
    ]:
        folder = root / name
        lock = read(folder / "pose_targets.json")["lock"]
        html = (folder / "index.html").read_text(encoding="utf8")
        paths = re.findall(r'(?:src|href)="([^"]+)"', html)
        check(paths and all((folder / unquote(p)).is_file() for p in paths), "invalid board links")
        info[name] = {}
        baseline = load(folder, arms[0], lock)
        check(len(baseline[1]) == count, name)
        info[name][arms[0]] = baseline[0]
        entries = []
        for arm in arms[1:]:
            cand = load(folder, arm, lock)
            diff = paired(baseline, cand)
            info[name][arm] = dict(cand[0], paired=diff)
            if name == "验证集":
                step = int(re.search("[0-9]+", arm)[0])
                entry = read(root / f"validation_{step}.json")
                check(
                    entry["checkpoint"]["signature"] == signature and entry["checkpoint"]["step"] == step,
                    step,
                )
                check(entry["score"] == cand[0]["score"], arm)
                entries.append(entry)
            else:
                key = "baseline_drift" if arm == "原生Qwen复跑" else "test"
                check(abs(diff["score_delta"] - complete[key]["score_delta"]) < 1.0e-9, key)
        if entries:
            check(max(entries, key=lambda e: e["score"]) == selected, "wrong champion")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = summary(args.root)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    print("Verified", data["steps"], "updates and 392 renders. Selected", data["best"]["step"])
