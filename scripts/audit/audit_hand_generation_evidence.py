"""Recompute the 2026-12-26 hand study from archived scores. No model or image I/O."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean


EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments"
REPAIR = "双人海边图HandRefiner与FoundHand手部修复对比-20261226"
LABELS = "双人纯视觉质量评分与指缝奖励V3离线实验-20261224"
SERVER = "/data/shangguanrz/pic-edit-experiments"
U125 = "推理消融/adapter推理消融/正式第一阶段/report/第一阶段/逐样本.csv"
FOUND = "two/qwen21_hi4d_dual/native-v8-contact-hand-foundhand-4ep-20261206/evaluation"
BAD = {"narrow_adhesion", "fused_fingers"}
GOOD = {"natural_separated", "normal_closed_fingers"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def remote(path, digest=None):
    # Only fixed, internal paths. No user input is interpolated into the SSH command.
    data = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "sg", f"cat {SERVER}/{path}"], timeout=90
    )
    if digest:
        require(hashlib.sha256(data).hexdigest() == digest, f"Archive changed: {path}")
    return data.decode("utf-8-sig")


def read(path):
    return json.loads((EXPERIMENTS / path).read_text(encoding="utf-8-sig"))


def finger_labels(tasks):
    counts = Counter()
    slots = defaultdict(set)
    affected = set()
    for task, group in tasks.items():
        for key, label in group["finger_separation"].items():
            candidate, slot = key.split("_", 1)
            counts[label] += 1
            slots[task, slot].add(label)
            if label in BAD:
                affected.add((task, candidate))
    require(len(tasks) == 10 and sum(counts.values()) == 320, "Unexpected V3 cohort")
    affected_slots = [s for s in slots.values() if s & BAD]
    return dict(labels=counts, affected_images=len(affected),
                affected_tasks=len({t for t, _ in affected}), affected_slots=len(affected_slots),
                slots_also_labeled_normal=sum(bool(s & GOOD) for s in affected_slots))


def repair(tasks, use_sg):
    samples = read(f"{REPAIR}/output/evaluation_v3.json")["samples"]
    reviews = read(f"{REPAIR}/output/blind_verdicts.json")["hands"]
    stats = read(f"{REPAIR}/report/summary_report.json")["blind_review_stats"]
    targets = {(s, k): h for s, sample in samples.items()
               for k, h in sample["baseline"]["hands"].items() if h["is_v3_defect_target"]}
    require(len(targets) == 16 and len(reviews) == 66, "Unexpected repair cohort")
    result = dict(targets=len(targets), perfect_pck=sum(h["pck_002"] == 1 for h in targets.values()),
                  pooled_075_reported=stats["all:075"])
    filename = "report/HandRefiner双人手部修复对照工作台.html"
    local = EXPERIMENTS / REPAIR / filename
    if use_sg:
        html = remote(f"two/workflow-v2/experiments/{REPAIR}/runs/formal_20261226/{filename}")
    elif local.is_file():
        html = local.read_text(encoding="utf-8")
    else:
        return dict(result, join="skipped: local workbench missing, use --sg")
    # Read the archived hand-to-slot mapping, never infer it from JSON row order.
    data, _ = json.JSONDecoder().raw_decode(html.split("const DATA", 1)[1].lstrip(" =\r\n"))
    seen, used = set(), set()
    malformed = []
    pooled = Counter()
    comparisons = Counter()
    for case in data["cases"]:
        sid = case["id"]
        for hand in case["hands"]:
            ref = hand["blind"]
            uid = ref["hand_uid"]
            review = reviews[uid]
            require(uid not in used and review["orig_state"] == ref["orig_state"], uid)
            used.add(uid)
            choice = review["options"][ref["arms"]["075"]["alias"]]
            verdict = choice["verdict"]
            require(verdict == ref["arms"]["075"]["verdict"], uid)
            pooled[verdict] += 1
            state = review["orig_state"]
            pooled[f"{state}_total"] += 1
            pooled["normal_degraded"] += int(state == "normal" and verdict == "恶化")
            pooled["malformed_improved"] += int(state == "malformed" and verdict == "改善")
            pooled["malformed_fixed_yes"] += int(state == "malformed" and choice["defect_fixed"] == "yes")
        if sid not in samples:
            continue
        task, candidate = sid.rsplit("_", 1)
        for hand in case["hands"]:
            key = hand["eval_hid"]
            if (sid, key) not in targets:
                continue
            uid = hand["blind"]["hand_uid"]
            label = tasks[task]["finger_separation"][f"{candidate}_{key}"]
            require(label == hand["target_label"] and label in BAD, f"Label mismatch: {sid}/{key}")
            require(uid.startswith("V") and (sid, key) not in seen, uid)
            seen.add((sid, key))
            review = reviews[uid]
            base = targets[sid, key]
            if review["orig_state"] == "malformed":
                malformed.append(base["pck_002"])
            for arm in ("040", "055", "075"):
                option = hand["blind"]["arms"][arm]
                verdict = review["options"][option["alias"]]["verdict"]
                require(verdict == option["verdict"], uid)
                score = samples[sid][arm]["hands"][key]["hands42"]
                direction = "up" if score > base["hands42"] else "down" if score < base["hands42"] else "tie"
                comparisons[f"{verdict}/{direction}"] += 1
    require(seen == targets.keys() and used == reviews.keys(), "Incomplete slot mapping")
    require(all(n == stats["all:075"][k] for k, n in pooled.items()), "0.75 summary mismatch")
    return dict(result, pooled_075_recount=pooled, reclassified_malformed=len(malformed),
                malformed_perfect_pck=malformed.count(1),
                visual_vs_hands42=comparisons)


def branch_ablation():
    raw = remote(U125, "dd6f56e85a41149d29a2d59a3f27f3e8f1cc50053296e9d51a27275da8dea391")
    pairs = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(raw)):
        arm = row["arm"].split("-", 1)[0]  # e-1 (native Qwen) maps to e
        cells = pairs[row["pair"]]
        require(row["status"] == "ok" and arm not in cells, row["pair"])
        cells[arm] = row
    require(len(pairs) == 20, "Expected 20 matched pairs")
    for cells in pairs.values():
        require(set(cells) == {"e"} | {f"e{i}" for i in range(8)}, "Missing arm")
        require(cells["e"]["image_sha256"] == cells["e0"]["image_sha256"], "Bypass mismatch")
        require(len({r["eligible_gestures"] for r in cells.values()}) == 1, "Denominator changed")
    result = {}
    for a, b in (("e3", "e0"), ("e5", "e4"), ("e6", "e2"), ("e1", "e7"), ("e5", "e1")):
        delta = [float(c[a]["hand_gesture"]) - float(c[b]["hand_gesture"]) for c in pairs.values()]
        summary = dict(mean=mean(delta), positive=sum(x > 0 for x in delta),
                       hands=mean(float(c[a]["hands"]) - float(c[b]["hands"]) for c in pairs.values()))
        if (a, b) == ("e1", "e7"):
            rng = Random(42)
            draws = sorted(sum(rng.choices(delta, k=20)) / 20 for _ in range(20000))
            summary["pair_bootstrap_95"] = [draws[500], draws[19499]]
        result[f"{a}-{b}"] = summary
    return result


def foundhand():
    raw = remote(f"{FOUND}/summary/summary_final57.json",
                 "d79d2e8c4c9a1211ca11b5cc95bc45e26e2cda8c747def446dd97a84f045fc89")
    cases = json.loads(raw)["cases"]
    require(len({c["id"] for c in cases}) == len(cases) == 57, "Holdout mismatch")
    runs = {}
    decoder = json.JSONDecoder()
    for directory, expected_sha in (
        ("previous", "09412998c70ba2673d6ab7985271ce6ca9d871f5b89818b54e42170530e955cb"),
        ("trained", "eefcf5347f6018d71211bde876a75a4f18e693587cd91456c93bcb5bb43c6ae7"),
    ):
        text = remote(f"{FOUND}/{directory}/*/verification.json")
        rows = {}
        offset = 0
        while offset < len(text):
            if text[offset].isspace():
                offset += 1
                continue
            receipt, offset = decoder.raw_decode(text, offset)
            require(receipt["comparison_adapter_sha256"] == expected_sha, "Unexpected hand checkpoint")
            require((receipt["steps"], receipt["seed"], receipt["mode"], receipt["adapter_strength"],
                     receipt["hand_prior"]) == (16, 42, "global", 0.25, None), "Inference settings changed")
            require(receipt["id"] not in rows, "Duplicate receipt")
            rows[receipt["id"]] = receipt
        require(rows.keys() == {c["id"] for c in cases}, "Receipt cohort mismatch")
        runs[directory] = rows
    for c in cases:
        before, after = (runs[key][c["id"]] for key in ("previous", "trained"))
        for field in ("base_sha256", "base_manifest_sha256", "split", "group"):
            require(before[field] == after[field], f"Different {field}")
        for role in ("source", "target", "background", "baseline"):
            require(before["png_sha256"][role] == after["png_sha256"][role], f"Different {role} image")
        for prefix, mode, run in (("base", "baseline", after), ("prev", "lora", before),
                                  ("v8_4ep", "lora", after)):
            metrics = run["metrics"][mode]
            for region, name in (("target", "target"), ("bg", "background")):
                value = metrics[f"{name}_mae_0_255"]
                key = f"{prefix}_{region}_mae"
                if key == "prev_bg_mae":
                    c[key] = value  # Only the per-run receipt has this field.
                require(abs(c[key] - value) < 1e-6, f"MAE differs from receipt: {key}")
    results = dict(groups=len({r["group"] for r in runs["trained"].values()}),
                   splits=Counter(r["split"] for r in runs["trained"].values()))
    for subset in ("all", "HOI4D", "WLASL", "interhand"):
        rows = [c for c in cases if subset == "all" or c["dataset"] == subset]
        better = [r for r in rows if r["v8_4ep_target_mae"] < r["base_target_mae"]]
        worse = [r for r in rows if r["v8_4ep_bg_mae"] > r["base_bg_mae"]]
        results[subset] = dict(n=len(rows), target_improved=len(better), background_worse=len(worse),
                               both=sum(r in worse for r in better),
                               **{k: mean(r[k] for r in rows) for k in
                                  ("base_target_mae", "prev_target_mae", "v8_4ep_target_mae",
                                   "base_bg_mae", "prev_bg_mae", "v8_4ep_bg_mae")})
    return results


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sg", action="store_true", help="Read workbench, U125 CSV and FoundHand receipts via ssh sg")
    args = parser.parse_args()
    tasks = read(f"{LABELS}/data/v3_blind_visual_reference.json")["tasks"]
    report = dict(v3=finger_labels(tasks), repair=repair(tasks, args.sg))
    if args.sg:
        report.update(u125=branch_ablation(), foundhand=foundhand())
    print(json.dumps(report, ensure_ascii=False, indent=2))
