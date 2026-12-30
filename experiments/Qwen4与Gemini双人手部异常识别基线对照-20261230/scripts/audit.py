"""Re-encode every request against its immutable response ledger. No inference."""

import argparse
import json
from pathlib import Path
from statistics import mean

from freeze import ROOT, checked, require, save, sha
from run import BIN_SHA, JOBS, SETTINGS, payload_for
from weights import LOCK


def audit(run, modes):
    meta = json.loads((run / "run.json").read_bytes())
    require(
        meta["model"] == LOCK
        and meta["settings"] == SETTINGS
        and meta["server_sha256"] == BIN_SHA,
        run,
    )
    require(list(meta["input_sha256"]) == list(modes), "unexpected modes")
    log = (run / "server.log").read_text(encoding="utf8")
    require(
        "loaded multimodal model" in log and "mmproj-Qwen4-35B-A3B-Q8_0.gguf" in log,
        "missing vision",
    )
    require(
        log.count("stop processing:")
        == len(meta["keys"])
        == log.count("truncated = 0"),
        "truncated",
    )
    cmd = meta["command"]
    keys = []
    batches = {}
    for mode, count in modes.items():
        expected = meta["input_sha256"][mode]
        if mode in JOBS:
            require(expected == JOBS[mode], mode)
        jobs = json.loads(checked(ROOT / "data" / (mode + ".json"), expected))
        elapsed = json.loads((run / (mode + "-time.json")).read_bytes())
        require(len(jobs) == count == elapsed["count"], mode)
        requests, answers, prompts = [], [], []
        for job in jobs:
            k = job["key"]
            keys.append(k)
            raw = (run / (k + ".json")).read_bytes()
            row = json.loads(raw)
            require(
                row["key"] == k
                and row["image_sha256"] == [im[2] for im in job["images"]],
                k,
            )
            require(row["finish"] == "stop" and row["reasoning_chars"] == 0, k)
            require(
                sha(payload_for(job)) == row["request_sha256"], f"payload mismatch {k}"
            )
            requests.append(row["request_sha256"])
            answers.append(sha(raw))
            prompts.append(row["usage"]["prompt_tokens"])
        batches[mode] = dict(
            jobs=count,
            images=sum(len(j["images"]) for j in jobs),
            manifest=expected,
            request_hash=sha("".join(requests).encode()),
            response_hash=sha("".join(answers).encode()),
            elapsed_sec=round(elapsed["seconds"], 3),
            prompt_min=min(prompts),
            prompt_max=max(prompts),
            prompt_mean=round(mean(prompts), 2),
        )
    require(keys == meta["keys"], "ordered key mismatch")
    return dict(
        verified=len(keys),
        multimodal_loaded=True,
        truncated=0,
        settings=meta["settings"],
        parallel=int(cmd[cmd.index("--parallel") + 1]),
        total_ctx=int(cmd[cmd.index("-c") + 1]),
        min_image_tokens=int(cmd[cmd.index("--image-min-tokens") + 1])
        if "--image-min-tokens" in cmd
        else None,
        run_sha256=sha((run / "run.json").read_bytes()),
        runtime_scripts=meta["script_sha256"],
        batches=batches,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("runs", nargs=4, type=Path)
    args = p.parse_args()
    reports = {}
    for r, m in zip(
        args.runs,
        [{"group": 6}, {"single": 40, "roi": 320}, {"roi": 320}, {"whole": 88}],
        strict=True,
    ):
        reports[r.name] = audit(r, m)
        print(r.name, reports[r.name]["verified"], flush=True)
    save(args.dest, reports)
