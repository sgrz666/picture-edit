"""独立重算候选、检查覆盖及正式库重复。--sample 只用前 N 张做离线预检。"""
import argparse
from collections import Counter
from pathlib import Path
import sys
import json
import time

from inventory import BASE, check, load, sha, signature
from auto import live_keys, validate
import mine


def verify(run, sample):
    sys.path.insert(0, str(BASE / "source"))
    import two_man_pair_mine as m
    plan = load(BASE / "data/v12.json")
    tag = signature(load(run / "models-0.json"))
    inputs = plan["images"][:sample]
    seen = mine.old_pairs(plan["images"])
    data = []
    for row in inputs:
        f = BASE / "data/cache" / tag / (row["sha"] + ".npz")
        data.append(row | mine.read_feature(f, row["sha"], tag))
    valid = mine.dedup(data)
    print("reference", mine.calibrate(data, m), flush=True)
    selected, _ = mine.select(valid, m, seen)
    queue = json.loads(json.dumps(selected, allow_nan=False))
    validate(queue, {x["rel"]: x for x in data}, mine.TIERS)
    enrolled = set()
    for name in ("xiaohongshu(two)", "xiaohognshu(two-rl)"):
        enrolled.update(live_keys(Path("/data/shangguanrz/datasets") / name)[0])
    print("checked", len(data), "valid", len(valid),
          "tiers", dict(Counter(t for r in queue for t in r["tiers"])), flush=True)
    if sample:
        return
    check(plan)
    meta = load(run / "models-0.json")
    for file, digest in (meta["files"] | meta["code"] | meta["pose"]["files"]).items():
        if sha(Path(file)) != digest:
            raise ValueError("model or source changed: " + file)
    output = run / "auto"
    info = load(output / "summary.json")
    if (info["status"] != "complete" or info["visual_review"] != "not_run" or info["training_approved"]
            or info["input_sha"] != plan["input_sha"] or queue != load(run / "pairs/review_queue.json")):
        raise ValueError("inconsistent run")
    details = load(output / "round2_images.json")
    if (sha(output / "round2_images.json") != info["round2_image_manifest_sha"]
            or [(x["rel"], x["sha"]) for x in details] != [(x["rel"], x["sha"]) for x in inputs if x["new"]]):
        raise ValueError("missing round 2 images")
    result = {}
    for name in ("sft", "rl"):
        path = output / name / "pairs_manifest.json"
        manifest = load(path)
        expected = [dict(r, visual_review="not_run", training_approved=False) for r in queue
                    if name in r["tiers"] and tuple(sorted((r["sha_a"],r["sha_b"]))) not in enrolled]
        if (manifest["pairs"] != expected or manifest["total_pairs"] != len(expected)
                or sha(path) != info["tiers"][name]["manifest_sha"]):
            raise ValueError("candidate drift: " + name)
        result[name] = {r["pair_id"] for r in expected}
    if not result["sft"] <= result["rl"] or len(result["rl"]) != info["unique_candidates"]:
        raise ValueError("tier overlap mismatch")
    counts = Counter(x for r in queue if r["pair_id"] in result["rl"] for x in (r["sha_a"], r["sha_b"]))
    if not all(r["auto_pairs"] == counts[r["sha"]] for r in details):
        raise ValueError("image-to-pair counts changed")
    print("verified", len(details), "round 2 records, no existing pair in either direction")


def wait_for_completion(run):
    while True:
        lines = (run / "status.jsonl").read_text().splitlines()
        if lines:
            last = json.loads(lines[-1])
            if last["phase"] == "complete":
                return
            if last["phase"] == "failed":
                raise RuntimeError(last["reason"])
        if not Path("/proc", (run / "controller.pid").read_text().strip()).exists():
            raise RuntimeError("controller exited without a terminal status")
        time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--sample", type=int)
    p.add_argument("--wait", action="store_true", help="等待服务器自动配对完成后，独立回读并重算")
    args = p.parse_args()
    if args.wait:
        wait_for_completion(args.run)
    verify(args.run, args.sample)
