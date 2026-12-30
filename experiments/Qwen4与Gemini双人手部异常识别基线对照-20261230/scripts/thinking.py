"""Matched 16-image diagnostic, explicitly selected after baseline. No tuning of labels."""

import argparse
import json
from pathlib import Path

from collect import decode, parse
from freeze import OLD, ROOT, REVIEW_SHA, checked, require, save, sha
from metrics import combinations, count_fingers, measure, rows_from
from run import BIN_SHA, JOBS, payload_for, settings_for
from weights import LOCK


def score(run, high, ref):
    rows = list(rows_from(run, ref))[:64]
    for r in rows:
        t, c = r["id"].split("/")
        job = high["single_" + str(int(t[-3:])) + "_" + c]
        hand = job["single"].get(r["slot"], {})
        for attr in ["severe", "fusion", "count", "score", "error"]:
            r["high_" + attr] = hand.get(attr)
        r["valid"] = job["valid"]
    result = {}
    for attr, key in [("fusion", "gap"), ("severe", "severe")]:

        def table(items, attr=attr, key=key):
            return {
                m: measure(items, key, lambda r: r[m + "_" + attr])
                for m in ["gs", "qs", "high"]
            }

        result[key] = dict(
            all=table(rows),
            valid=table([r for r in rows if r["valid"]]),
            with_gemini=combinations(rows, key, "gs_" + attr, "high_" + attr),
        )
    result["count"] = {
        m: count_fingers(rows, m + "_count") for m in ["gs", "qs", "high"]
    }
    result["severe_examples"] = [
        {
            k: r[k]
            for k in (
                "id",
                "slot",
                "defect",
                "gs_score",
                "qs_score",
                "high_score",
                "high_error",
                "valid",
            )
        }
        for r in rows
        if r["severe"]
    ]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "run", "destination"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run = json.loads(args.source.read_bytes())
    meta = json.loads((args.run / "run.json").read_bytes())
    cmd = meta["command"]
    require(
        meta["settings"] == settings_for(True)
        and meta["model"] == LOCK
        and meta["server_sha256"] == BIN_SHA
        and cmd[cmd.index("--reasoning-budget") + 1] == "3072"
        and "--image-min-tokens" not in cmd,
        "settings",
    )
    log = (args.run / "server.log").read_text(encoding="utf8")
    require(
        "loaded multimodal model" in log and log.count("truncated = 0") == 16, "server"
    )
    inputs = json.loads(checked(ROOT / "data/single.json", JOBS["single"]))[:16]
    require(meta["keys"] == [j["key"] for j in inputs], "job order")
    high = {}
    for j in inputs:
        k = j["key"]
        obj, info = decode(args.run / (k + ".json"), j)
        require(sha(payload_for(j, True)) == info["request_sha256"], k)
        high[k] = parse(j, obj, info)
    result = score(run, high, json.loads(checked(OLD / "data/review.json", REVIEW_SHA)))
    result["status"] = dict(
        verified=len(high),
        reasoning_nonempty=sum(t["info"]["reasoning_chars"] > 0 for t in high.values()),
        finished=sum(t["info"]["finish"] == "stop" for t in high.values()),
        valid=sum(t["valid"] for t in high.values()),
        failures={k: t["errors"] for k, t in high.items() if not t["valid"]},
        seconds=json.loads((args.run / "single-time.json").read_bytes())["seconds"],
        run_sha256=sha((args.run / "run.json").read_bytes()),
    )
    args.destination.mkdir(exist_ok=False, parents=True)
    save(args.destination / "high.json", high)
    save(args.destination / "thinking.json", result)
    print(json.dumps(result, ensure_ascii=False))
