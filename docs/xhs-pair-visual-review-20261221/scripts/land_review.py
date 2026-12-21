#!/usr/bin/env python3
"""Land the final visual-review verdicts on the server.

Reads the authoritative per-pair verdict table (pair_verdicts.jsonl) and, for
every pair judged bad, copies the pair directory into the source root's
todelete/visual_review_20261221/<tier>/<set>/<pair_id>/ tree with MD5
verification.

Source pair directories are NEVER deleted here -- deletion needs explicit user
approval and is a separate, audited step.
"""
import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

PIC_BASE = Path("/data/shangguanrz/xiaohongshu/raw-picures")
STAGE = "visual_review_20261221"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--assets-root", default="/data/shangguanrz/xhs_review_v8_v10")
    ap.add_argument("--out", default="/data/shangguanrz/xhs_review_v8_v10/final")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    assets = Path(args.assets_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    inv = {}
    for inv_path in sorted(assets.glob("*/inventory.json")):
        for e in json.load(open(inv_path, encoding="utf-8")):
            inv[e["sid"]] = e

    verdicts = [json.loads(l) for l in open(args.verdicts, encoding="utf-8") if l.strip()]

    bad = [v for v in verdicts if v["verdict"] == "bad"]
    review = [v for v in verdicts if v["verdict"] == "review"]

    copied = missing = mismatch = skipped = 0
    records = []
    for v in bad:
        e = inv.get(v["sid"])
        if e is None:
            missing += 1
            continue
        pairs_root = e.get("pairs_root")
        if pairs_root:
            src = Path(pairs_root) / e["dir"]
            parts = Path(pairs_root).parts
            # <root>/<tier>/pairs-final/<set>  ->  <root>/<tier>
            # <root>/<tier>/pairs/<set>         ->  <root>/<tier>
            if len(parts) >= 3 and parts[-3] in ("pairs-final", "pairs"):
                sroot = Path(*parts[:-3])
            else:
                sroot = Path(*parts[:-2])
        else:
            src = PIC_BASE / e["batch"] / "pairs" / e["set"] / e["dir"]
            sroot = PIC_BASE / e["batch"]
        dst = sroot / "todelete" / STAGE / e["tier"] / e["set"] / e["dir"]
        rec = {
            "sid": v["sid"], "batch": v["batch"], "tier": e["tier"], "set": e["set"],
            "pair_id": e["pair_id"], "reason": v.get("reason", ""),
            "src_dir": str(src), "dst_dir": str(dst), "verdict": "proposed_delete",
        }
        if not src.exists():
            missing += 1
            rec["status"] = "src_missing"
            records.append(rec)
            continue
        if not args.apply:
            rec["status"] = "dry_run"
            records.append(rec)
            continue
        if dst.exists():
            skipped += 1
            rec["status"] = "dst_exists"
            records.append(rec)
            continue
        dst.mkdir(parents=True, exist_ok=True)
        ok = True
        for f in sorted(src.iterdir()):
            if not f.is_file():
                continue
            shutil.copy2(f, dst / f.name)
            if md5(f) != md5(dst / f.name):
                ok = False
        if ok:
            copied += 1
            rec["status"] = "copied"
        else:
            mismatch += 1
            rec["status"] = "md5_mismatch"
        records.append(rec)

    manifest = {
        "note": "AI visual review of never-reviewed XHS pairs (pic-v8/pic-v9/pic-v10). "
                "Bad pairs are COPIED to todelete/" + STAGE + "/ with MD5 verified; "
                "source pair dirs are NOT deleted. Deletion requires explicit user approval.",
        "total_reviewed": len(verdicts),
        "bad_count": len(bad),
        "review_count": len(review),
        "copied": copied, "missing_sources": missing, "md5_mismatch": mismatch,
        "dst_already_exists": skipped,
        "applied": bool(args.apply),
        "records": records,
    }
    (out / "todelete_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(out / "verdicts.jsonl", "w", encoding="utf-8") as fh:
        for v in verdicts:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")

    per = defaultdict(Counter)
    for v in verdicts:
        per[v["batch"]][v["verdict"]] += 1
    (out / "review_stats.json").write_text(
        json.dumps({b: dict(c) for b, c in per.items()}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    print("== final verdicts by batch ==")
    for b in sorted(per):
        c = per[b]
        print(f"  {b}: total={sum(c.values())} good={c['good']} review={c['review']} bad={c['bad']}")
    print(f"copied={copied} missing={missing} mismatch={mismatch} skipped={skipped}")
    print(f"outputs -> {out}")


if __name__ == "__main__":
    main()
