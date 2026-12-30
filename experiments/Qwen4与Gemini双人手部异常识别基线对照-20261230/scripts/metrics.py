"""Recompute counts directly from the exported CSV. No inference, filtering or threshold tuning."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from freeze import CIDS, LABELS, OLD, REVIEW_SHA, SLOTS, checked, require, save


def positive(label):
    require(label in LABELS, label)
    if label == "unassessable_occluded":
        return None
    return label in ("narrow_adhesion", "fused_fingers")


def intersect(box, boxes):
    a, b, c, d = box
    return any(max(x, a) < min(u, c) and max(y, b) < min(v, d) for x, y, u, v in boxes)


def rows_from(run, ref):
    for key, item in sorted(ref.items()):
        tid, cid = key.split("/")
        n = int(tid[-3:])
        for idx, h in enumerate(item["hands"]):
            slot = h["slot"]
            require(slot == SLOTS[idx], key)
            label = h["label"]
            d = dict(
                id=key,
                slot=slot,
                label=label,
                whole_body=item["body"] == "confirmed_whole_body_deformity",
                gap=positive(label),
                severe=h.get("v2", {}).get("is_severe_deformity"),
                defect=h.get("v2", {}).get("defect_type"),
                count=h.get("v2", {}).get("extended_finger_count"),
                overlap=intersect(
                    h["box"], [a["box"] for a in item["hands"] if a is not h]
                ),
                png=h["png"],
                full=item["sha"],
            )
            for model, code in [("gemini", "g"), ("qwen", "q")]:
                for mode, letter in [("group", "g"), ("single", "s")]:
                    t = f"group_{n}" if mode == "group" else f"single_{n}_{cid}"
                    job = run[model].get(t, {})
                    pred = (
                        job.get("groups", {}).get(cid, {})
                        if mode == "group"
                        else job.get("single", {})
                    )
                    r = pred.get(slot, {})
                    pre = code + letter
                    d[pre + "_valid"] = job.get("valid")
                    flags = job.get("other", {})
                    if mode == "group":
                        flags = flags.get(cid, {})
                    d[pre + "_body"] = flags.get("body")
                    for field in (
                        "error",
                        "visibility",
                        "count",
                        "score",
                        "severe",
                        "fusion",
                    ):
                        d[pre + "_" + field] = r.get(field)
            roi = run["qwen"][f"roi_{n:03}_{cid}_{idx}"]
            d["roi_label"] = roi["other"].get("label") if roi["valid"] else None
            d["roi_fusion"] = positive(d["roi_label"]) if d["roi_label"] else None
            yield d


def ratio(a, b):
    return round(a / b, 4) if b else None


def measure(rows, truth, pred):
    pairs = [(r[truth], pred(r)) for r in rows]
    cnt = Counter(pairs)
    p = sum(y is True for y, z in pairs)
    n = sum(y is False for y, z in pairs)
    tp, fp = cnt[True, True], cnt[False, True]
    unknown = len(rows) - p - n
    return dict(
        tp=tp,
        p=p,
        fp=fp,
        n=n,
        missed=p - tp,
        abstain_p=cnt[True, None],
        abstain_n=cnt[False, None],
        unknown=unknown,
        unknown_alarms=cnt[None, True],
        total_alarms=tp + fp + cnt[None, True],
        recall=ratio(tp, p),
        normal_alarm_rate=ratio(fp, n),
        precision=ratio(tp, tp + fp),
        f1=ratio(2 * tp, p + tp + fp),
    )


def combinations(rows, truth, base, aux):
    def union(r):
        a, b = r[base], r[aux]
        return True if True in (a, b) else (None if None in (a, b) else False)

    def both(r):
        a, b = r[base], r[aux]
        return False if False in (a, b) else (None if None in (a, b) else True)

    extra = [r for r in rows if r[base] is not True and r[aux] is True]
    return dict(
        either=measure(rows, truth, union),
        both=measure(rows, truth, both),
        added_hits=[[r["id"], r["slot"]] for r in extra if r[truth] is True],
        added_normal=sum(r[truth] is False for r in extra),
        added_unknown=sum(r[truth] is None for r in extra),
        new_images=sorted(
            {r["id"] for r in extra} - {r["id"] for r in rows if r[base] is True}
        ),
    )


def count_fingers(rows, method):
    ref = [r for r in rows if r["count"] is not None]
    exact = [r for r in ref if r[method] == r["count"]]
    return dict(
        exact=len(exact),
        answered=sum(r[method] is not None for r in ref),
        reference=len(ref),
    )


def candidate_flags(rows):
    """Any alert prompts a review. Absence with a missing hand is an abstention."""

    def any_known(flags):
        if True in flags:
            return True
        return None if None in flags else False

    out = []
    for key in sorted({r["id"] for r in rows}):
        hands = [r for r in rows if r["id"] == key]
        require({r["slot"] for r in hands} == set(SLOTS), key)
        item = {"id": key, "slot": "image", "whole_body": hands[0]["whole_body"]}
        for code in ("gg", "qg", "gs", "qs"):
            item[code + "_body"] = hands[0][code + "_body"]
        for field in ["gap", "severe", "roi_fusion"] + [
            k + "_" + f for k in ("gg", "qg", "gs", "qs") for f in ("severe", "fusion")
        ]:
            item[field] = any_known([r[field] for r in hands])
        out.append(item)
    return out


def summarize(rows):
    require(len(rows) == len({(r["id"], r["slot"]) for r in rows}) == 320, "row count")
    paired = [r for r in rows if r["severe"] is not None]
    require(len(paired) == 160 and sum(r["severe"] for r in paired) == 7, "V2 binding")
    require(
        sum(r["gap"] is True for r in paired) == 10
        and sum(r["gap"] is True for r in rows) == 22,
        "V3 binding",
    )
    results = {}
    images = candidate_flags(paired)
    results["body"] = {
        k: measure(images, "whole_body", lambda r: r[k])
        for k in ("gg_body", "qg_body", "gs_body", "qs_body")
    }
    for truth, field in [("gap", "fusion"), ("severe", "severe")]:
        methods = [k + "_" + field for k in ("gg", "qg", "gs", "qs")]
        if truth == "gap":
            methods.append("roi_fusion")

        def table(data, methods=methods, truth=truth):
            return {k: measure(data, truth, lambda r: r[k]) for k in methods}

        valid = [r for r in paired if r["gs_valid"] and r["qs_valid"]]
        results[truth] = dict(
            paired=table(paired),
            by_image=table(images),
            no_overlap=table([r for r in paired if not r["overlap"]]),
            both_singles_valid=table(valid),
            both_groups_valid=table(
                [r for r in paired if r["gg_valid"] and r["qg_valid"]]
            ),
            by_task={
                str(n): table(
                    [r for r in paired if r["id"].startswith(f"Task_{n:03}/")]
                )
                for n in range(1, 6)
            },
            by_class={
                label: table([r for r in paired if r[key] == label])
                for key in ["label" if truth == "gap" else "defect"]
                for label in sorted({r[key] for r in paired})
            },
            combine={
                m + "+" + z: combinations(paired, truth, m, z)
                for m in methods
                if m.startswith("g")
                for z in methods
                if not z.startswith("g")
            },
            combine_by_image={
                m + "+" + z: combinations(images, truth, m, z)
                for m in methods
                if m.startswith("g")
                for z in methods
                if not z.startswith("g")
            },
        )
    results["roi"] = {
        group: measure(data, "gap", lambda r: r["roi_fusion"])
        for group, data in [
            ("all", rows),
            ("extra_40", [r for r in rows if r["severe"] is None]),
            ("no_overlap", [r for r in rows if not r["overlap"]]),
            *((label, [r for r in rows if r["label"] == label]) for label in LABELS),
        ]
    }
    results["finger_count"] = {
        m: count_fingers(paired, m) for m in ("gs_count", "qs_count")
    }
    results["anomaly_locations"] = {
        kind: dict(Counter(r["id"].split("/")[0] for r in paired if r[kind]))
        for kind in ("gap", "severe")
    }
    return results


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("True", "False", ""):
                r[k] = {"True": True, "False": False, "": None}[v]
            elif k == "count" or k.endswith("_count"):
                r[k] = int(v)
    return rows


def protocol_stats(run):
    groups = {}
    for model, jobs in run.items():
        for prefix in ("group", "single", "roi"):
            batch = {k: r for k, r in jobs.items() if k.startswith(prefix + "_")}
            if not batch:
                continue
            groups[model + "_" + prefix] = dict(
                n=len(batch),
                valid=sum(r["valid"] for r in batch.values()),
                errors={k: r["errors"] for k, r in batch.items() if not r["valid"]},
                mean_request_sec=round(
                    mean(r["info"]["elapsed"] for r in batch.values()), 2
                ),
                finished=dict(
                    Counter(r["info"].get("finish", "archived") for r in batch.values())
                ),
                nonempty_reasoning=sum(
                    bool(r["info"].get("reasoning_chars")) for r in batch.values()
                ),
                tokens=sum(
                    r["info"]["usage"].get("total_tokens", 0) for r in batch.values()
                ),
            )
    return groups


def recent(run):
    result = {}
    for model in ("gemini", "qwen"):
        job = run[model]["group_0"]
        result[model] = dict(
            valid=job["valid"], info=job["info"], errors=job["errors"], candidates={}
        )
        for c in CIDS:
            regions = job["groups"].get(c, {})
            body = job["other"].get(c, {})
            result[model]["candidates"][c] = dict(
                body=body.get("body"),
                count_ok=body.get("person_count_correct"),
                regions={
                    k: {attr: v[attr] for attr in ["error", "severe", "score"]}
                    for k, v in regions.items()
                },
            )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    args = p.parse_args()
    if args.output is None:
        print(
            json.dumps(summarize(read_rows(args.source)), ensure_ascii=False, indent=2)
        )
        return
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    run = json.loads(args.source.read_bytes())
    ref = json.loads(checked(OLD / "data/review.json", REVIEW_SHA))
    rows = list(rows_from(run, ref))
    with (dest / "decisions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    require(summarize(read_rows(dest / "decisions.csv")) == summary, "CSV roundtrip")
    save(dest / "summary.json", summary)
    save(dest / "protocol.json", protocol_stats(run))
    save(dest / "recent.json", recent(run))


if __name__ == "__main__":
    main()
