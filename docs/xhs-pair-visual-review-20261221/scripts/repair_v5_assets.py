#!/usr/bin/env python3
"""Repair v5 review assets after the v5/one + v5/two output-dir collision.

`build_review_assets_extra.py` wrote both tiers into `v5/<set>/`, so the later
`two` build overwrote `inventory.json` and `note_sheets/index.json` while the
`one` sheets stayed on disk as orphans. This script:

  1. rescans `pic-v5/one/pairs-final/<set>` to rebuild the missing inventory
     (same schema / sid / sha256 / prescreen as the builder);
  2. merges it with the existing `v5/two` inventory (one first, two second);
  3. regenerates `note_sheets/index.json` from the merged inventory and checks
     that the generated sheet names match the sheets already on disk;
  4. backs up the old metadata to `*.bak_2026-12-22_v5fix` before writing.

Read-only on dataset images; never touches or deletes any sheet image.
"""
import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_review_assets_extra import (  # noqa: E402
    MAX_FRAMES_PER_SHEET, X, parse_name, prescreen, sha256,
)

SOURCES = [
    ("v5", "one", "sft", X / "raw-picures/pic-v5/one/pairs-final/sft"),
    ("v5", "one", "rl",  X / "raw-picures/pic-v5/one/pairs-final/rl"),
]
EXPECTED = {"sft": 2718, "rl": 5142}
BAK = ".bak_2026-12-22_v5fix"


def scan_source(label, tier, setname, root):
    tier_id = f"{label}_{tier}"
    inv = []
    for pdir in sorted(root.iterdir()):
        if not pdir.is_dir() or not pdir.name.startswith(("pair_", "vpair_")):
            continue
        ag = sorted(pdir.glob("a_*"))
        bg = sorted(pdir.glob("b_*"))
        if len(ag) != 1 or len(bg) != 1:
            continue
        a, b = str(ag[0]), str(bg[0])
        na, fa = parse_name(a)
        nb, fb = parse_name(b)
        inv.append({
            "sid": f"{tier_id}_{setname}_{pdir.name}",
            "tier": tier_id, "set": setname, "batch": label,
            "pairs_root": str(root),
            "pair_id": pdir.name, "dir": pdir.name,
            "note_a": na, "note_b": nb, "frame_a": fa, "frame_b": fb,
            "a": a, "b": b, "cross_note": na != nb,
            "a_sha256": sha256(a), "b_sha256": sha256(b),
            "prescreen": prescreen(a, b) or "clean",
        })
    return inv


def build_index(inv):
    notes = defaultdict(dict)
    for e in inv:
        notes[e["note_a"]].setdefault(e["frame_a"], [e["a"], set()])[1].add(e["set"])
        notes[e["note_b"]].setdefault(e["frame_b"], [e["b"], set()])[1].add(e["set"])
    index = {}
    for note in sorted(notes):
        frames = []
        for fk in sorted(notes[note], key=lambda s: (len(s), s)):
            path, sets = notes[note][fk]
            frames.append((f"f{fk} [{','.join(sorted(sets))}]", path, fk, sorted(sets)))
        chunks = [frames[i:i + MAX_FRAMES_PER_SHEET]
                  for i in range(0, len(frames), MAX_FRAMES_PER_SHEET)]
        for ci, ch in enumerate(chunks, 1):
            name = (f"note_{note}.jpg" if len(chunks) == 1
                    else f"note_{note}_p{ci}.jpg")
            index[name] = {
                "note": note, "part": ci, "parts": len(chunks),
                "n_frames": len(ch),
                "frames": [{"key": k, "path": p, "sets": st}
                           for _, p, k, st in ch],
            }
    return index, len(notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="/data/shangguanrz/xhs_review_extra")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rescan", action="store_true",
                    help="ignore cached v5/one inventory and rescan source pairs")
    args = ap.parse_args()
    out_root = Path(args.out_root)
    cache_dir = Path(__file__).resolve().parent

    ok = True
    for _, tier, setname, root in SOURCES:
        sdir = out_root / "v5" / setname
        inv_path = sdir / "inventory.json"
        idx_path = sdir / "note_sheets" / "index.json"
        existing = json.load(open(inv_path, encoding="utf-8"))
        tiers = Counter(e.get("tier") for e in existing)
        print(f"[v5/{setname}] existing inventory={len(existing)} tiers={dict(tiers)}")
        if set(tiers) != {"v5_two"}:
            print(f"  ERROR: existing inventory is not pure v5_two, refusing to merge: {tiers}")
            ok = False
            continue
        if not root.is_dir():
            print(f"  ERROR: missing source root {root}")
            ok = False
            continue

        cache_path = cache_dir / f"v5_one_{setname}_inventory.json"
        if cache_path.exists() and not args.rescan:
            one = json.load(open(cache_path, encoding="utf-8"))
            print(f"  loaded v5/one from cache: {len(one)} pairs")
        else:
            one = scan_source("v5", tier, setname, root)
            cache_path.write_text(json.dumps(one, ensure_ascii=False), encoding="utf-8")
            print(f"  scanned v5/one: {len(one)} pairs (expected {EXPECTED[setname]})")
        if len(one) != EXPECTED[setname]:
            print("  ERROR: pair count mismatch")
            ok = False
            continue
        merged = one + existing
        sids = [e["sid"] for e in merged]
        if len(set(sids)) != len(sids):
            print("  ERROR: duplicate sids in merged inventory")
            ok = False
            continue

        index, n_notes = build_index(merged)
        disk = {p.name for p in (sdir / "note_sheets").glob("note_*.jpg")}
        gen = set(index)
        stale = sorted(disk - gen)
        gen_only = sorted(gen - disk)
        # Stale sheets are unsuffixed leftovers from an earlier build whose note
        # is now split into _p1/_p2 sheets; they have no current index entry.
        bad_stale = [n for n in stale
                     if not (re.fullmatch(r"note_[0-9a-f]{24}\.jpg", n)
                             and f"note_{n[5:-4]}_p1.jpg" in gen)]
        if gen_only or bad_stale:
            print(f"  ERROR: sheet name mismatch: disk={len(disk)} gen={len(gen)} "
                  f"gen_only={gen_only[:5]} bad_stale={bad_stale[:5]}")
            ok = False
            continue
        print(f"  stale unsuffixed sheets (kept on disk, excluded from index): {len(stale)}")
        for n in stale:
            print(f"    stale: {n}")

        missing = [e["a"] for e in merged if not Path(e["a"]).is_file()]
        missing += [e["b"] for e in merged if not Path(e["b"]).is_file()]
        if missing:
            print(f"  ERROR: {len(missing)} missing source images, e.g. {missing[:2]}")
            ok = False
            continue

        cross = sum(1 for e in merged if e["cross_note"])
        pres = Counter(e["prescreen"] for e in merged)
        print(f"  merged pairs={len(merged)} notes={n_notes} sheets={len(index)} "
              f"cross={cross} prescreen={dict(pres)}")
        if args.dry_run:
            continue

        for p in (inv_path, idx_path):
            bak = p.with_name(p.name + BAK)
            if not bak.exists():
                shutil.copy2(p, bak)
        inv_path.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
        idx_path.write_text(json.dumps({"n_notes": len(index), "notes": index},
                                       ensure_ascii=False), encoding="utf-8")
        print(f"  wrote {inv_path} ({len(merged)}) and {idx_path} ({len(index)}), "
              f"backup suffix {BAK}")

    if not ok:
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
