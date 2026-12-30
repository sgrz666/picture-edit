"""Audit the independent high-resolution and full-frame controls after baseline."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from jsonschema import Draft7Validator

from freeze import ROOT, OLD, REVIEW_SHA, CIDS, SLOTS, checked, require, save, sha
from metrics import combinations, measure, positive, rows_from
from run import JOBS, SETTINGS, BIN_SHA
from weights import LOCK


def collect(directory, mode, records):
    settings = json.loads((directory / "run.json").read_bytes())
    cmd = settings["command"]
    require(
        settings["settings"] == SETTINGS
        and settings["model"] == LOCK
        and settings["server_sha256"] == BIN_SHA,
        "config",
    )
    if mode == "roi":
        require(
            cmd[cmd.index("--image-min-tokens") + 1] == "1024", "missing min tokens"
        )
    path = ROOT / "data" / (mode + ".json")
    source = checked(path, settings["input_sha256"][mode])
    if mode == "roi":
        require(sha(source) == JOBS[mode], "inputs changed")
    jobs = json.loads(source)
    require([j["key"] for j in jobs] == settings["keys"], "keys")
    prompts = []
    predictions = {}
    errors = []
    for job in jobs:
        key = job["key"]
        ans = json.loads((directory / (key + ".json")).read_bytes())
        require(
            ans["key"] == key and ans["image_sha256"] == [j[2] for j in job["images"]],
            key,
        )
        prompts.append(ans["usage"]["prompt_tokens"])
        if mode == "roi":
            require(
                ans["request_sha256"] == records["qwen"][key]["info"]["request_sha256"],
                "payload mismatch",
            )
        try:
            pred = json.loads(ans["content"])
            require(
                ans["finish"] == "stop"
                and not ans["reasoning_chars"]
                and Draft7Validator(job["schema"]).is_valid(pred)
                and pred["evidence"].strip(),
                key,
            )
        except (ValueError, TypeError):
            errors.append(key)
            pred = {}
        predictions[key] = dict(
            **pred, sha256=ans["image_sha256"][0], request_sha256=ans["request_sha256"]
        )
    timer = json.loads((directory / (mode + "-time.json")).read_bytes())
    require(timer["count"] == len(jobs), "timer count")
    return predictions, dict(
        n=len(jobs),
        errors=errors,
        wall_sec=timer["seconds"],
        prompt_min=min(prompts),
        prompt_max=max(prompts),
        prompt_mean=round(mean(prompts), 2),
        input_sha256=sha(source),
    )


def equal_scores(rows):
    paired = [r for r in rows if r["severe"] is not None]
    out = {}
    for model in ["gg", "qg", "gs", "qs"]:
        counts = []
        for n in range(1, 6):
            for slot in SLOTS:
                vals = [
                    r[model + "_score"]
                    for r in paired
                    if r["slot"] == slot and r["id"].startswith(f"Task_{n:03}/")
                ]
                known = [v for v in vals if v is not None]
                counts.append((len(known), len(set(known))))
        out[model] = dict(
            eight_equal=counts.count((8, 1)),
            fewer_than_two=sum(n < 2 for n, _ in counts),
            all_available_equal=sum(n >= 2 and k == 1 for n, k in counts),
        )
    return out


def alarm(pred):
    val = pred.get("type")
    return None if val in (None, "uncertain") else val != "none"


def count_conflict(text):
    """Exploratory text check, added after viewing the answers. Never an RL gate."""
    return bool(re.search(r"(?:三|四|[34])(?:位|名|个)(?:女性|男性)?主体", text))


def analysis(records, roi, whole, ref):
    rows = list(rows_from(records, ref))
    for r in rows:
        key = "roi_" + r["id"][5:].replace("/", "_") + "_" + str(SLOTS.index(r["slot"]))
        res = roi[key]
        require(res["sha256"] == r["png"], key)
        r["high"] = positive(res["label"]) if "label" in res else None
    full = []
    for key, item in sorted(ref.items()):
        p = whole["whole_" + key.replace("/", "_")]
        require(p["sha256"] == item["sha"], key)
        sample = next(r for r in rows if r["id"] == key)
        full.append(
            dict(
                id=key,
                slot="image",
                truth=sample["whole_body"],
                flag=alarm(p),
                count_conflict=count_conflict(p.get("evidence", "")),
                type=p.get("type"),
                gemini=sample["gs_body"],
                gemini_group=sample["gg_body"],
            )
        )
    paired = [r for r in rows if r["severe"] is not None]
    recent = {}
    for cid in CIDS:
        key = "whole_recent_" + cid
        p = whole[key]
        require(
            p["sha256"]
            == json.loads(checked(ROOT / "data/group.json", JOBS["group"]))[0][
                "images"
            ][4 + 2 * CIDS.index(cid)][2],
            key,
        )
        recent[cid] = p.get("type")

    def hands(items):
        return measure(items, "gap", lambda r: r["high"])

    def body(items):
        return measure(items, "truth", lambda r: r["flag"])

    def with_count(items):
        return measure(items, "truth", lambda r: r["count_conflict"] or r["flag"])

    return dict(
        roi_1024=dict(
            all=hands(rows),
            paired=hands(paired),
            extra=hands(rows[160:]),
            by_class={
                k: hands([r for r in rows if r["label"] == k])
                for k in sorted({r["label"] for r in rows})
            },
            with_gemini=combinations(paired, "gap", "gs_fusion", "high"),
            with_group=combinations(paired, "gap", "gg_fusion", "high"),
            distribution=dict(Counter(r.get("label") for r in roi.values())),
        ),
        whole=dict(
            posthoc_count=dict(
                all=with_count(full),
                paired=with_count(full[:40]),
                without_task9=with_count(
                    [r for r in full if not r["id"].startswith("Task_009/")]
                ),
                flagged=[r["id"] for r in full if r["count_conflict"]],
            ),
            all=body(full),
            paired=body(full[:40]),
            extra=body(full[40:]),
            recent=recent,
            by_task={str(i): body(full[8 * i - 8 : 8 * i]) for i in range(1, 11)},
            without_task9=body(
                [r for r in full if not r["id"].startswith("Task_009/")]
            ),
            with_gemini=combinations(full[:40], "truth", "gemini", "flag"),
            with_group=combinations(full[:40], "truth", "gemini_group", "flag"),
            hits={r["id"]: r["type"] for r in full if r["flag"] and r["truth"]},
            other_alarms={
                r["id"]: r["type"] for r in full if r["flag"] and not r["truth"]
            },
        ),
        group_variation=equal_scores(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("source", "roi_run", "whole_run", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    records = json.loads(args.source.read_bytes())
    ref = json.loads(checked(OLD / "data/review.json", REVIEW_SHA))
    roi, rinfo = collect(args.roi_run, "roi", records)
    whole, winfo = collect(args.whole_run, "whole", records)
    require(len(roi) == 320 and len(whole) == 88, "incomplete")
    stats = analysis(records, roi, whole, ref)
    stats.update(roi_run=rinfo, whole_run=winfo)
    args.output.mkdir(exist_ok=False, parents=True)
    save(args.output / "evidence.json", dict(roi=roi, whole=whole))
    save(args.output / "controls.json", stats)
    print(json.dumps(stats, ensure_ascii=False))
