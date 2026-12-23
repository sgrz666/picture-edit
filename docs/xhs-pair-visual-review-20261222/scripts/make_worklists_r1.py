#!/usr/bin/env python3
"""Build round-1 review worklists from local mirrors of xhs_review_extra (+extra2).
Skips a3vid photo note sheets (already reviewed 2026-11-24) and stale sheets not in index.json."""
import json, sys
from pathlib import Path

ROOTS = [Path(p) for p in sys.argv[1:-1]]
PER = int(sys.argv[-1])
OUT = Path(__file__).resolve().parent / "xhs_review_round1"
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("chunk_*.json"):
    old.unlink()

units = []
for root in ROOTS:
    for ns in sorted(root.rglob("note_sheets")):
        label = ns.parent.parent.name
        setname = ns.parent.name
        idxp = ns / "index.json"
        if not idxp.exists():
            continue
        idx = json.load(open(idxp, encoding="utf-8"))
        for name, ent in sorted(idx["notes"].items()):
            fp = ns / name
            if not fp.exists():
                continue
            frames = ent["frames"]
            is_video = any(str(f["key"]).startswith("f") for f in frames)
            if label == "a3vid" and not is_video:
                continue  # already reviewed 2026-11-24 (photo part)
            units.append({
                "kind": "note", "batch": label, "set": setname,
                "sheet": str(fp.resolve()), "note": ent["note"],
                "part": ent.get("part", 1), "parts": ent.get("parts", 1),
                "frames": [{"key": str(f["key"]), "label": "f" + str(f["key"]),
                            "sets": f["sets"]} for f in frames],
            })
    for ps in sorted(root.rglob("pair_sheets")):
        label = ps.parent.parent.name
        setname = ps.parent.name
        invp = ps.parent / "inventory.json"
        cross = []
        if invp.exists():
            inv = json.load(open(invp, encoding="utf-8"))
            cross = [{"pair_id": e["pair_id"], "note_a": e["note_a"], "note_b": e["note_b"],
                      "frame_a": e["frame_a"], "frame_b": e["frame_b"]}
                     for e in inv if e.get("cross_note")]
        for k, f in enumerate(sorted(ps.glob("cross_*.jpg"))):
            chunk = cross[k * 8:(k + 1) * 8]
            units.append({"kind": "pair", "batch": label, "set": setname,
                          "sheet": str(f.resolve()), "pairs": chunk})

chunks = [units[i:i + PER] for i in range(0, len(units), PER)]
manifest = []
for i, ch in enumerate(chunks, 1):
    p = OUT / f"chunk_{i:03d}.json"
    p.write_text(json.dumps(ch, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest.append({"chunk": p.name, "n": len(ch),
                     "notes": sum(1 for u in ch if u["kind"] == "note"),
                     "pairs": sum(1 for u in ch if u["kind"] == "pair")})
(OUT / "index.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
print("roots", [str(r) for r in ROOTS])
print("units", len(units), "chunks", len(chunks), "per", PER)
byb = {}
for u in units:
    k = f'{u["batch"]}/{u["set"]}/{u["kind"]}'
    byb[k] = byb.get(k, 0) + 1
for k in sorted(byb):
    print("  ", k, byb[k])
