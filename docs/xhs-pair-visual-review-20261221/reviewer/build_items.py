#!/usr/bin/env python3
"""Check that every flagged pair's original A/B image exists in the local mirror."""
import json
import os
from pathlib import Path

ROOT = Path(r"D:\codeplus\pictureedit\.workbuddy-ai\tmp\xhs_review_v8_v10")
MIRROR = ROOT / "verify_images"
DOCS = Path(r"D:\codeplus\pictureedit\docs\xhs-pair-visual-review-20261221")

inv = {}
for inv_path in sorted(ROOT.glob("*/inventory.json")):
    for e in json.load(open(inv_path, encoding="utf-8")):
        inv[e["sid"]] = e

rows = [json.loads(l) for l in open(DOCS / "verdicts.jsonl", encoding="utf-8") if l.strip()]
flagged = [r for r in rows if r["verdict"] in ("bad", "review")]
print("flagged pairs:", len(flagged), " bad:", sum(1 for r in flagged if r["verdict"] == "bad"),
      " review:", sum(1 for r in flagged if r["verdict"] == "review"))

items, missing = [], []
for r in flagged:
    e = inv.get(r["sid"])
    if not e:
        missing.append((r["sid"], "no inventory entry", None, None))
        continue
    a_local = MIRROR / e["a"].lstrip("/").replace("/", os.sep)
    b_local = MIRROR / e["b"].lstrip("/").replace("/", os.sep)
    for lbl, l, src in (("a", a_local, e["a"]), ("b", b_local, e["b"])):
        if not l.exists():
            missing.append((r["sid"], lbl, str(src), str(l)))
    items.append({
        "sid": r["sid"], "batch": r["batch"], "set": r["set"], "tier": r["tier"],
        "pair_id": r["pair_id"], "note_a": r["note_a"], "note_b": r["note_b"],
        "frame_a": r["frame_a"], "frame_b": r["frame_b"],
        "machine": r["verdict"], "reason": r["reason"], "source": r["source"],
        "a": e["a"], "b": e["b"],
        "scores": e.get("scores", {}),
    })

print("items built:", len(items))
print("missing images:", len(missing))
for m in missing[:10]:
    print("   ", m[0], m[1], m[2])

(DOCS / "items.json").write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
print("wrote", DOCS / "items.json")

if missing:
    srcs = sorted({m[2] for m in missing if m[2]})
    (ROOT / "missing_images.txt").write_text("\n".join(srcs) + "\n", encoding="utf-8")
    print("wrote missing list:", len(srcs))
