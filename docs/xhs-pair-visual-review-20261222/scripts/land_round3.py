#!/usr/bin/env python3
"""Land round-2 final visual-review verdicts for the 2026-12-22/23 XHS review wave.

For every pair whose final verdict is `bad`:
  1. copy the pair dir to <batch>/todelete/visual_review_20261222/... and MD5-verify
     every file against the source,
  2. only after the backup verifies, delete the source pair dir,
  3. filter the pair's manifest (backup -> *.bak_2026-12-23_visual_review), rewrite
     total_pairs and add an audit field.

Idempotent: if src is already gone but a verified backup exists, the pair is
recorded as already_deleted and not touched again.
`bad` pairs only. `review` pairs are left untouched for manual adjudication.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

X = Path("/data/shangguanrz/xiaohongshu")
STAGE = "visual_review_20261222"
STAMP = "2026-12-23"
AUDIT_KEY = "deleted_visual_review_20261222"

ASSET_ROOTS = [Path("/data/shangguanrz/xhs_review_extra"), Path("/data/shangguanrz/xhs_review_extra2")]
OUT = Path("/data/shangguanrz/xhs_review_final_20261222")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def todelete_path(e):
    b, s, d = e["batch"], e["set"], e["dir"]
    if b == "a3vid":
        return X / "author/3.小野一舟/todelete" / STAGE / "two" / s / d
    if b == "v4":
        return X / "raw-picures/pic-v4/todelete" / STAGE / "one" / s / d
    if b == "v5":
        sub = "one" if e["tier"] == "v5_one" else "two"
        return X / "raw-picures/pic-v5/todelete" / STAGE / sub / s / d
    if b == "v11":
        return X / "raw-picures/pic-v11/todelete" / STAGE / "two" / s / d
    if b == "v1rl":
        return X / "raw-picures/pic-v1/todelete" / STAGE / "one/rl" / d
    raise ValueError(f"unknown batch {b}")


def manifest_for(e):
    b, s = e["batch"], e["set"]
    if b == "a3vid":
        sub = "pairs_manifest_video.json" if e["dir"].startswith("vpair_") else "pairs_manifest_photo.json"
        return X / "author/3.小野一舟/two/pairs-final" / s / sub
    if b == "v4":
        return X / "raw-picures/pic-v4/one/pairs-final" / s / "pairs_manifest.json"
    if b == "v5":
        sub = "one" if e["tier"] == "v5_one" else "two"
        return X / "raw-picures/pic-v5" / sub / "pairs-final" / s / "pairs_manifest.json"
    if b == "v11":
        return X / "raw-picures/pic-v11/pairs" / s / "pairs_manifest.json"
    if b == "v1rl":
        return X / "raw-picures/pic-v1/pairs-final/rl/final/pairs_manifest.json"
    raise ValueError(b)


def backup_root_for(e):
    return todelete_path(e).parent.parent.parent  # .../todelete/<STAGE>


def e_batch_root(p):
    """Batch-level root that holds the todelete tree for a plan item."""
    b = p["batch"]
    if b == "a3vid":
        return str(X / "author/3.小野一舟")
    if b == "v4":
        return str(X / "raw-picures/pic-v4")
    if b == "v5":
        return str(X / "raw-picures/pic-v5")
    if b == "v11":
        return str(X / "raw-picures/pic-v11")
    if b == "v1rl":
        return str(X / "raw-picures/pic-v1")
    raise ValueError(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    inv = {}
    for root in ASSET_ROOTS:
        for p in sorted(root.glob("*/*/inventory.json")):
            for e in json.load(open(p, encoding="utf-8")):
                inv[e["sid"]] = e

    verdicts = [json.loads(l) for l in open(args.verdicts, encoding="utf-8") if l.strip()]
    bad = [v for v in verdicts if v["verdict"] == "bad"]
    review = [v for v in verdicts if v["verdict"] == "review"]
    print(f"verdicts={len(verdicts)} bad={len(bad)} review={len(review)} inventory={len(inv)}")

    plan = []
    for v in bad:
        e = inv.get(v["sid"])
        if e is None:
            print("WARN no inventory for", v["sid"])
            continue
        src = Path(e["pairs_root"]) / e["dir"]
        dst = todelete_path(e)
        plan.append({"sid": v["sid"], "batch": e["batch"], "set": e["set"], "tier": e["tier"],
                     "pair_id": e["pair_id"], "dir": e["dir"], "reason": v.get("reason", ""),
                     "src": str(src), "dst": str(dst), "manifest": str(manifest_for(e))})

    per = Counter((p["batch"], p["set"]) for p in plan)
    print("delete plan by batch/set:", dict(per))

    # sanity: a3vid bad must be video pairs only
    for p in plan:
        if p["batch"] == "a3vid" and not p["dir"].startswith("vpair_"):
            print("WARN non-video a3vid bad:", p["dir"])

    # 1) backup + verify + delete
    copied = already = mismatch = src_missing_no_backup = deleted = 0
    for p in plan:
        src, dst = Path(p["src"]), Path(p["dst"])
        if src.exists():
            if not args.apply:
                p["status"] = "would_copy_delete"
                continue
            dst.mkdir(parents=True, exist_ok=True)
            ok = True
            src_files = sorted(f for f in src.iterdir() if f.is_file())
            for f in src_files:
                shutil.copy2(f, dst / f.name)
                if md5(f) != md5(dst / f.name):
                    ok = False
            dst_files = sorted(f.name for f in dst.iterdir() if f.is_file())
            if sorted(f.name for f in src_files) != dst_files:
                ok = False
            if not ok:
                mismatch += 1
                p["status"] = "backup_mismatch"
                continue
            copied += 1
            shutil.rmtree(src)
            deleted += 1
            p["status"] = "copied_deleted"
        elif dst.exists() and any(dst.iterdir()):
            already += 1
            p["status"] = "already_deleted_backup_ok"
        else:
            # look for a backup created earlier under this batch's todelete tree
            alt = None
            base = dst.parents[3] if len(dst.parents) > 3 else None
            for cand in Path(e_batch_root(p)).glob(f"todelete/**/{p['dir']}"):
                if cand.is_dir() and any(cand.iterdir()):
                    alt = cand
                    break
            if alt is not None:
                already += 1
                p["dst"] = str(alt)
                p["status"] = "already_deleted_backup_ok"
            else:
                src_missing_no_backup += 1
                p["status"] = "src_missing_no_backup"
                print("WARN src missing and no backup:", p["src"], p["dst"])

    if not args.apply:
        (OUT / "deletion_plan.json").write_text(json.dumps(
            {"mode": "dry-run", "bad": len(plan), "per_batch": {f"{k[0]}/{k[1]}": v for k, v in per.items()},
             "plan": plan}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("DRY-RUN written", OUT / "deletion_plan.json")
        return

    print(f"backup/delete: copied_deleted={copied} already_deleted={already} "
          f"mismatch={mismatch} missing_no_backup={src_missing_no_backup}")

    # 2) verify deleted gone + backups intact
    still_there = sum(1 for p in plan if Path(p["src"]).exists())
    backups_intact = sum(1 for p in plan if Path(p["dst"]).exists() and any(Path(p["dst"]).iterdir()))
    print(f"verify: src_still_there={still_there} backups_intact={backups_intact}/{len(plan)}")

    # 3) manifest sync
    by_manifest = defaultdict(set)
    by_manifest_tier = defaultdict(set)
    for p in plan:
        if p["status"] in ("copied_deleted", "already_deleted_backup_ok"):
            by_manifest[p["manifest"]].add(p["dir"])
            by_manifest_tier[(p["batch"], p["set"])].add(p["dir"])

    man_changes = []
    for mp_s, dirs in sorted(by_manifest.items()):
        mp = Path(mp_s)
        if not mp.exists():
            print("WARN manifest missing", mp)
            continue
        bak = mp.with_name(mp.name + f".bak_{STAMP}_visual_review")
        n = 1
        while bak.exists():
            bak = mp.with_name(mp.name + f".bak_{STAMP}_visual_review_{n}")
            n += 1
        shutil.copy2(mp, bak)
        data = json.load(open(mp, encoding="utf-8"))
        before = len(data.get("pairs", []))
        removed = [x for x in data.get("pairs", []) if x.get("dir") in dirs]
        data["pairs"] = [x for x in data.get("pairs", []) if x.get("dir") not in dirs]
        after = len(data["pairs"])
        data["total_pairs"] = after
        # stage root = common todelete/STAGE root of this manifest's deleted dst dirs
        dsts = [Path(p["dst"]) for p in plan if p["manifest"] == mp_s and p["status"] in ("copied_deleted", "already_deleted_backup_ok")]
        stage_root = str(dsts[0].parents[3]) if dsts else ""
        data[AUDIT_KEY] = {
            "date": STAMP,
            "removed": len(removed),
            "pair_dirs": sorted(dirs),
            "backup": str(bak),
            "backup_root": stage_root,
            "by": "两轮 AI 目检（第1轮 note 拼图 + 第2轮高分辨率 A|B 复核），用户授权直接删除",
        }
        mp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        man_changes.append({"manifest": str(mp), "backup": str(bak), "before": before, "after": after,
                            "removed": len(removed), "expected_removed": len(dirs)})
        print(f"manifest {mp.relative_to(X)}: {before} -> {after} (removed {len(removed)}/{len(dirs)}, bak {bak.name})")

    # 4) cross-check dir count vs manifest total_pairs
    checks = []
    for (b, s), dirs in sorted(by_manifest_tier.items()):
        e0 = next(p for p in plan if p["batch"] == b and p["set"] == s)
        mp = Path(e0["manifest"])
        d = json.load(open(mp, encoding="utf-8"))
        root = Path(e0["src"]).parent
        ndirs = sum(1 for x in root.iterdir() if x.is_dir() and (x.name.startswith("pair_") or x.name.startswith("vpair_")))
        checks.append({"batch": b, "set": s, "manifest": str(mp), "total_pairs": d.get("total_pairs"),
                       "pair_dirs_on_disk": ndirs, "match": ndirs == d.get("total_pairs")})
        print(f"check {b}/{s}: manifest_total={d.get('total_pairs')} dirs_on_disk={ndirs} match={ndirs == d.get('total_pairs')}")

    report = {
        "date": STAMP, "stage": STAGE, "mode": "applied",
        "verdicts_total": len(verdicts), "bad": len(bad), "review": len(review),
        "deleted_this_run": copied, "already_deleted_before": already,
        "backup_mismatch": mismatch, "src_missing_no_backup": src_missing_no_backup,
        "sources_still_there": still_there, "backups_intact": backups_intact,
        "per_batch": {f"{k[0]}/{k[1]}": v for k, v in per.items()},
        "manifest_changes": man_changes, "dir_vs_manifest_checks": checks,
        "deleted_pairs": [{"sid": p["sid"], "batch": p["batch"], "set": p["set"], "tier": p["tier"],
                           "pair_id": p["pair_id"], "src": p["src"], "dst": p["dst"],
                           "status": p["status"], "reason": p["reason"]} for p in plan],
        "review_pairs": [{"sid": v["sid"], "pair_id": v["pair_id"], "batch": v["batch"], "set": v["set"],
                          "reason": v.get("reason", "")} for v in review],
    }
    (OUT / "deletion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("report ->", OUT / "deletion_report.json")


if __name__ == "__main__":
    main()
