"""一次性补配作业。允许接管已启动的分片，验收通过才发布自动候选清单。"""
import argparse
from collections import Counter
import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from inventory import BASE, PICS, check, load, save, sha, signature


def event(run, phase, **info):
    row = dict(time=dt.datetime.now(dt.timezone.utc).isoformat(), phase=phase, **info)
    with (run / "status.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    print(json.dumps(row), flush=True)


def live_keys(dataset):
    frames = dataset / "frames/frames.jsonl"
    pairs = dataset / "pairs/pairs.jsonl"
    stamps = [sha(frames), sha(pairs)]
    with frames.open() as f:
        table = {row["frame_id"]: row["rgb_sha256"] for row in map(json.loads, f)}
    keys = set()
    with pairs.open() as f:
        for row in map(json.loads, f):
            k = tuple(sorted(table[row[side+"_frame_id"]] for side in ("source", "target")))
            keys.add(k)
    if [sha(frames), sha(pairs)] != stamps:
        raise RuntimeError("formal dataset changed during check")
    return keys, stamps


def validate(rows, sources, tiers):
    ids = set()
    identities = set()
    for r in rows:
        k = tuple(sorted((r["sha_a"], r["sha_b"])))
        if k[0] == k[1] or k in identities or r["pair_id"] in ids:
            raise ValueError("duplicate or self pair")
        ids.add(r["pair_id"])
        identities.add(k)
        flags = []
        for suffix in ("a", "b"):
            rel = r["dir_"+suffix]+"/"+r["src_"+suffix]
            row = sources[rel]
            if (row["status"] != "ok" or row["sha"] != r["sha_"+suffix]
                    or r["src_path_"+suffix] != str(PICS / rel)
                    or row["raw_persons_detected"] != 2 or row["faces"] != 2):
                raise ValueError("invalid pair endpoint")
            flags.append(row["new"])
        if not any(flags) or r["cross_round"] != (flags[0] != flags[1]):
            raise ValueError("wrong round")
        if not set(r["tiers"]) <= set(tiers):
            raise ValueError("unknown tier")
    return ids


def finalize(run):
    import mine
    plan = load(BASE / "data/v12.json")
    check(plan)
    raw = run / "pairs"
    rows = load(raw/"coverage.json")
    if [{k:r[k] for k in ("rel","sha","new")} for r in rows] != plan["images"]:
        raise ValueError("image coverage mismatch")
    sources = {r["rel"]: r for r in rows}
    if len(sources) != 2136 or sum(r["new"] for r in rows) != 906:
        raise ValueError("unexpected V12 totals")
    queue = load(raw/"review_queue.json")
    validate(queue, sources, mine.TIERS)
    live, bindings = set(), {}
    for name in ("xiaohongshu(two)", "xiaohognshu(two-rl)"):
        keys, bindings[name] = live_keys(Path("/data/shangguanrz/datasets") / name)
        live.update(keys)
    dest = run / "auto"
    dest.mkdir()
    totals = {}
    results = {}
    for tier, cfg in mine.TIERS.items():
        manifest = load(raw/tier/"pairs_manifest.json")
        selected = [r for r in queue if mine.passes(r,cfg)]
        if (selected != manifest["pairs"] or manifest["total_pairs"] != len(selected)
                or selected != [r for r in queue if tier in r["tiers"]]
                or manifest["criteria"] != mine.SHARED | cfg):
            raise ValueError("tier mismatch")
        if any(not mine.pose_ok(r) or r["mask_pose"] < mine.SHARED["mask_pose_min"] for r in selected):
            raise ValueError("pose threshold not satisfied")
        if tier == "v12_rl_thresholds":
            continue
        keep = [r for r in selected if tuple(sorted((r["sha_a"],r["sha_b"]))) not in live]
        for r in keep:
            results[r["pair_id"]] = r
        published = [dict(r, visual_review="not_run", training_approved=False) for r in keep]
        manifest.update(pairs=published, total_pairs=len(keep), visual_review="not_run", training_approved=False)
        (dest/tier).mkdir()
        path = dest/tier/"pairs_manifest.json"
        save(path, manifest)
        if load(path) != manifest:
            raise ValueError("manifest readback failed")
        totals[tier] = dict(candidates=len(keep), already_in_dataset=len(selected)-len(keep),
                            cross_round=sum(r["cross_round"] for r in keep), manifest_sha=sha(path))
    selected = list(results.values())
    files = Counter(k for r in selected for k in (r["sha_a"],r["sha_b"]))
    notes = {Path(r["rel"]).parent.name for r in rows if r["new"] and files[r["sha"]]}
    statuses = Counter()
    for r in rows:
        if not r["new"]:
            continue
        r["auto_pairs"] = files[r["sha"]]
        statuses[r["status"] if r["status"] != "ok" else
                 ("paired" if r["auto_pairs"] else "no_qualifying_pair")] += 1
    if sum(statuses.values()) != 906 or not selected:
        raise RuntimeError("failed automatic coverage check")
    save(dest/"round2_images.json", [r for r in rows if r["new"]])
    save(dest/"already_present.json", [r["pair_id"] for r in queue
         if tuple(sorted((r["sha_a"],r["sha_b"]))) in live])
    summary = dict(status="complete", visual_review="not_run", training_approved=False, total_images=len(rows),
                   second_round=906, second_round_notes=168, disposition=statuses, paired_notes=len(notes),
                   unique_candidates=len(selected), tiers=totals, input_sha=signature(plan["images"]),
                   cache=load(raw/"summary.json"), dataset_manifests=bindings, script_sha=sha(Path(__file__)),
                   round2_image_manifest_sha=sha(dest/"round2_images.json"))
    save(dest/"summary.json", summary)
    if load(dest/"summary.json") != summary:
        raise RuntimeError("summary readback failed")
    return totals


def wait_for_workers(run, count, launcher):
    last = None
    change = time.monotonic()
    while True:
        counts = [len(p.read_text().splitlines()) if p.exists() else 0
                  for p in (run/f"features-{i}.jsonl" for i in range(count))]
        done = sum((run/f"done-{i}.json").is_file() for i in range(count))
        if counts != last:
            event(run, "features", rows=sum(counts), shards=counts, completed=done)
            last = counts
            change = time.monotonic()
        if done == count:
            return
        if launcher is not None and launcher.poll() is not None:
            raise RuntimeError("worker failed")
        if time.monotonic() - change > 900:
            raise RuntimeError("no feature progress in 15 minutes")
        time.sleep(20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--attach", type=int, help="已在运行的分片数")
    group.add_argument("--gpus", type=int, nargs="+", help="新任务所用 GPU 序号")
    args = ap.parse_args()
    if not re.fullmatch("[a-z0-9_-]+", args.name) or (args.attach is not None and args.attach < 1):
        ap.error("invalid job")
    run = BASE/"output"/args.name
    proc = None
    if args.gpus:
        if run.exists():
            raise FileExistsError(run)
        check(load(BASE/"data/v12.json"))
        proc = subprocess.Popen(["bash", str(BASE/"scripts/run_features.sh"), args.name, *map(str,args.gpus)])
        while not run.is_dir():
            if proc.poll() is not None:
                raise RuntimeError("failed to launch")
            time.sleep(1)
    with (run/"controller.pid").open("x") as f:
        print(os.getpid(), file=f)
    try:
        wait_for_workers(run, args.attach or len(args.gpus), proc)
        event(run, "pairing")
        subprocess.run([sys.executable, str(BASE/"scripts/mine.py"),str(run)], check=True)
        event(run, "validating")
        totals = finalize(run)
        event(run, "complete", tiers=totals)
    except Exception as e:
        event(run, "failed", reason=repr(e))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    main()
