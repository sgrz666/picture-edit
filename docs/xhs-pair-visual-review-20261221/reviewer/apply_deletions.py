#!/usr/bin/env python3
"""Delete the human-approved pairs from pic-v8 / pic-v9 / pic-v10.

Order of operations (red line: images are never deleted without a verified
backup):
  1. read the human verdicts (last one per sid wins)
  2. resolve each pair to its source dir via the review inventory
  3. copy anything that has no backup yet, then MD5-verify EVERY backup
  4. only then delete the source pair directories
  5. verify: sources gone, backups intact
  6. update pairs_manifest.json (filtered + audit field), keeping a .bak copy

  --dry-run   does steps 1-3 and prints the plan, deleting nothing
"""
import argparse
import datetime
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

PIC_BASE = Path("/data/shangguanrz/xiaohongshu/raw-picures")
ASSETS = Path("/data/shangguanrz/xhs_review_v8_v10")
STAGE = "visual_review_20261221"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(p):
    out = []
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--assets", default=str(ASSETS))
    ap.add_argument("--out", default=str(ASSETS / "final"))
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    assets = Path(args.assets)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) human verdicts (last per sid)
    human = {}
    for r in load_jsonl(args.verdicts):
        human[r["sid"]] = r
    delete_sids = {sid for sid, r in human.items() if r["v"] == "delete"}
    keep_sids = {sid for sid, r in human.items() if r["v"] != "delete"}
    print(f"human verdicts: {len(human)}  delete={len(delete_sids)}  keep={len(keep_sids)}")

    # 2) resolve to source dirs
    inv = {}
    for p in sorted(assets.glob("*/inventory.json")):
        for e in json.load(open(p, encoding="utf-8")):
            inv[e["sid"]] = e

    plan, missing_inv = [], []
    for sid in sorted(delete_sids):
        e = inv.get(sid)
        if not e:
            missing_inv.append(sid)
            continue
        src = PIC_BASE / e["batch"] / "pairs" / e["set"] / e["dir"]
        dst = PIC_BASE / e["batch"] / "todelete" / STAGE / e["tier"] / e["set"] / e["dir"]
        plan.append({"sid": sid, "batch": e["batch"], "set": e["set"], "tier": e["tier"],
                     "pair_id": e["pair_id"], "dir": e["dir"],
                     "src": str(src), "dst": str(dst),
                     "machine": human[sid].get("machine", ""),
                     "human_reason": human[sid].get("r", "")})
    if missing_inv:
        print(f"WARNING: {len(missing_inv)} sids not found in inventory: {missing_inv[:5]}")

    vetoed = []
    for sid in sorted(keep_sids):
        e = inv.get(sid)
        if not e:
            continue
        vetoed.append({"sid": sid, "batch": e["batch"], "set": e["set"],
                       "pair_id": e["pair_id"], "machine": human[sid].get("machine", ""),
                       "backup_exists": (PIC_BASE / e["batch"] / "todelete" / STAGE /
                                         e["tier"] / e["set"] / e["dir"]).exists()})

    per_batch = Counter((p["batch"], p["set"]) for p in plan)
    print("delete plan by batch/set:")
    for k in sorted(per_batch):
        print(f"   {k[0]}/{k[1]}: {per_batch[k]}")
    print(f"vetoed (kept): {len(vetoed)}")
    for v in vetoed:
        print(f"   keep {v['batch']}/{v['set']} {v['pair_id']} machine={v['machine']} "
              f"backup_copied={v['backup_exists']}")

    # 3) ensure a verified backup for every pair
    copied, already, mismatch, src_missing, backup_failed = 0, 0, 0, 0, 0
    for p in plan:
        src, dst = Path(p["src"]), Path(p["dst"])
        if not src.exists():
            src_missing += 1
            p["status"] = "src_missing"
            continue
        if not dst.exists():
            if not args.apply:
                p["status"] = "would_copy"
                continue
            dst.mkdir(parents=True, exist_ok=True)
            ok = True
            for f in sorted(src.iterdir()):
                if f.is_file():
                    shutil.copy2(f, dst / f.name)
                    if md5(f) != md5(dst / f.name):
                        ok = False
            if ok:
                copied += 1
                p["status"] = "copied"
            else:
                backup_failed += 1
                p["status"] = "backup_mismatch"
            continue
        ok = True
        sf = sorted(f.name for f in src.iterdir() if f.is_file())
        df = sorted(f.name for f in dst.iterdir() if f.is_file())
        if sf != df:
            ok = False
        else:
            for f in sf:
                if md5(src / f) != md5(dst / f):
                    ok = False
                    break
        if ok:
            already += 1
            p["status"] = "backup_ok"
        else:
            mismatch += 1
            p["status"] = "backup_mismatch"

    print(f"backups: copied={copied} already_verified={already} mismatch={mismatch} "
          f"src_missing={src_missing} backup_failed={backup_failed}")

    if not args.apply:
        report = {"mode": "dry-run", "delete_count": len(plan), "keep_count": len(vetoed),
                   "per_batch": {f"{k[0]}/{k[1]}": v for k, v in per_batch.items()},
                   "plan": plan, "vetoed": vetoed}
        (out / "deletion_plan.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
        print(f"DRY-RUN -> {out / 'deletion_plan.json'}")
        return

    # 4) delete, but only where the backup verified
    deleted, blocked = 0, 0
    for p in plan:
        if p.get("status") != "backup_ok" and p.get("status") != "copied":
            blocked += 1
            p["deleted"] = False
            continue
        src = Path(p["src"])
        shutil.rmtree(src)
        p["deleted"] = True
        deleted += 1
    print(f"deleted={deleted} blocked(no verified backup)={blocked}")

    # 5) verify
    still, gone_ok = 0, 0
    for p in plan:
        if p.get("deleted"):
            if Path(p["src"]).exists():
                still += 1
            else:
                gone_ok += 1
        else:
            if Path(p["src"]).exists():
                gone_ok += 1
    backups_intact = sum(1 for p in plan if Path(p["dst"]).exists())
    print(f"verify: sources_removed={gone_ok} sources_still_there={still} backups_intact={backups_intact}")

    # 6) update manifests
    stamp = datetime.date.today().strftime("%Y-%m-%d")
    man_changes = []
    by_manifest = defaultdict(set)
    for p in plan:
        if p.get("deleted"):
            by_manifest[(p["batch"], p["set"])].add(p["dir"])
    for (batch, setname), dirs in sorted(by_manifest.items()):
        mp = PIC_BASE / batch / "pairs" / setname / "pairs_manifest.json"
        if not mp.exists():
            continue
        bak = mp.with_name(f"pairs_manifest.json.bak_{stamp}_visual_review")
        shutil.copy2(mp, bak)
        data = json.load(open(mp, encoding="utf-8"))
        before = len(data.get("pairs", []))
        data["pairs"] = [x for x in data.get("pairs", []) if x.get("dir") not in dirs]
        after = len(data["pairs"])
        data["total_pairs"] = after
        data["deleted_visual_review"] = {
            "date": stamp,
            "removed": before - after,
            "pair_dirs": sorted(dirs),
            "backup": str(bak),
            "backup_root": str(PIC_BASE / batch / "todelete" / STAGE),
            "human_approved": True,
        }
        mp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        man_changes.append({"batch": batch, "set": setname, "before": before, "after": after,
                            "manifest": str(mp), "backup": str(bak)})
        print(f"manifest {batch}/{setname}: {before} -> {after} (bak {bak.name})")

    report = {
        "date": stamp,
        "mode": "applied",
        "human_verdicts": len(human),
        "delete_count": deleted,
        "blocked": blocked,
        "vetoed_count": len(vetoed),
        "backups_copied": copied,
        "backups_already_verified": already,
        "backup_mismatch": mismatch,
        "sources_still_there": still,
        "backups_intact": backups_intact,
        "per_batch": {f"{k[0]}/{k[1]}": v for k, v in per_batch.items()},
        "manifest_changes": man_changes,
        "vetoed": vetoed,
        "deleted_pairs": [{"sid": p["sid"], "batch": p["batch"], "set": p["set"],
                           "pair_id": p["pair_id"], "machine": p["machine"],
                           "src": p["src"], "dst": p["dst"],
                           "human_reason": p["human_reason"]}
                          for p in plan if p.get("deleted")],
    }
    (out / "deletion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print(f"report -> {out / 'deletion_report.json'}")


if __name__ == "__main__":
    main()
