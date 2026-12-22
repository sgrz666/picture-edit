#!/usr/bin/env python3
"""Split the local review mirror into work chunks for parallel visual review.

Walks any nested layout of <root>/<label>/[<set>/]{note_sheets,pair_sheets}/*.jpg
so it works for both the pic-v* root and the a3vid/v4/v5 root.
Note sheets not listed in their folder's index.json are skipped (stale sheets
from earlier builds that have no pair mapping)."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1
            else r"D:\codeplus\pictureedit\.workbuddy-ai\tmp\xhs_review_v8_v10")
OUT = ROOT / "worklists"
PER_CHUNK = 26

if OUT.exists():
    for old in OUT.glob("chunk_*.json"):
        old.unlink()
OUT.mkdir(parents=True, exist_ok=True)

units = []
skipped = []
for ns in sorted(ROOT.rglob("note_sheets")):
    if not ns.is_dir():
        continue
    label = ns.parent.parent.name
    idx_path = ns / "index.json"
    allowed = None
    if idx_path.exists():
        allowed = set(json.load(open(idx_path, encoding="utf-8")).get("notes", {}))
    for f in sorted(ns.glob("note_*.jpg")):
        if allowed is not None and f.name not in allowed:
            skipped.append(str(f))
            continue
        units.append({"kind": "note", "batch": label, "path": str(f)})
for ps in sorted(ROOT.rglob("pair_sheets")):
    if not ps.is_dir():
        continue
    label = ps.parent.parent.name
    for f in sorted(ps.glob("cross_*.jpg")):
        units.append({"kind": "pair", "batch": label, "path": str(f)})

chunks = [units[i:i + PER_CHUNK] for i in range(0, len(units), PER_CHUNK)]
manifest = []
for i, ch in enumerate(chunks, 1):
    p = OUT / f"chunk_{i:02d}.json"
    p.write_text(json.dumps(ch, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest.append({"chunk": p.name, "files": len(ch),
                     "notes": sum(1 for u in ch if u["kind"] == "note"),
                     "pairs": sum(1 for u in ch if u["kind"] == "pair")})
(OUT / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"root": str(ROOT), "total_units": len(units), "chunks": len(chunks),
                  "note_units": sum(1 for u in units if u["kind"] == "note"),
                  "pair_units": sum(1 for u in units if u["kind"] == "pair"),
                  "skipped_stale": len(skipped)}, ensure_ascii=False))
for s in skipped:
    print("  skip:", s)
for m in manifest:
    print(f"  {m['chunk']}: files={m['files']} notes={m['notes']} pairs={m['pairs']}")
