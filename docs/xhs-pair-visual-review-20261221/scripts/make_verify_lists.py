#!/usr/bin/env python3
"""Build full-resolution verification worklists from round-1 frame flags.

Round 1 flags frames inside note sheets (thumbnails). Round 2 re-checks every
flagged pair against the ORIGINAL a/b images, because the 2026-12-06 pic-v6 pass
showed thumbnail-scale review can systematically misjudge a second person.
"""
import json
import sys
from pathlib import Path

ROOT = Path(r"D:\codeplus\pictureedit\.workbuddy-ai\tmp\xhs_review_v8_v10")
OUT = ROOT / "verifylists"
PER_CHUNK = 22

verdicts_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "round1_verdicts.jsonl"

bad, review = {}, {}
pair_flags = {}
for line in open(verdicts_path, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    row = json.loads(line)
    if "note" in row:
        for fl in row.get("flags", []):
            k = (row["batch"], row["note"], str(fl["f"]))
            if fl["v"] == "bad":
                bad[k] = fl.get("r", "")
            elif fl["v"] == "review":
                review.setdefault(k, fl.get("r", ""))
    elif row.get("kind") == "pair":
        for fl in row.get("flags", []):
            pair_flags[(row["batch"], fl["pair_id"])] = (fl["v"], fl.get("r", ""))

# load inventories to map (batch, note, frame) -> pair
index = {}
for inv_path in sorted(ROOT.glob("pic-*/inventory.json")):
    batch = inv_path.parent.name
    for e in json.load(open(inv_path, encoding="utf-8")):
        for side in ("a", "b"):
            k = (batch, e["note_" + side], str(e["frame_" + side]))
            index.setdefault(k, []).append(e)

todo = {}
for k, reason in list(bad.items()) + list(review.items()):
    for e in index.get(k, []):
        key = e["sid"]
        if key not in todo:
            todo[key] = {
                "sid": e["sid"], "batch": e["batch"], "set": e["set"],
                "tier": e["tier"], "pair_id": e["pair_id"],
                "note_a": e["note_a"], "note_b": e["note_b"],
                "frame_a": e["frame_a"], "frame_b": e["frame_b"],
                "a": e["a"], "b": e["b"],
                "flags": [],
            }
        todo[key]["flags"].append({"f": k[2], "v": "bad" if k in bad else "review",
                                   "r": reason})

items = sorted(todo.values(), key=lambda x: (x["batch"], x["set"], x["pair_id"]))

# pair-sheet level flags (cross-note sheets) are verified directly by pair_id
by_sid = {}
for inv_path in sorted(ROOT.glob("*/inventory.json")):
    for e in json.load(open(inv_path, encoding="utf-8")):
        by_sid[e["sid"]] = e
for (batch, pid), (v, r) in sorted(pair_flags.items()):
    e = next((x for x in by_sid.values()
              if x["batch"] == batch and x["pair_id"] == pid), None)
    if e is None:
        continue
    items.append({
        "sid": e["sid"], "batch": batch, "set": e["set"], "tier": e["tier"],
        "pair_id": pid, "note_a": e["note_a"], "note_b": e["note_b"],
        "frame_a": e["frame_a"], "frame_b": e["frame_b"],
        "a": e["a"], "b": e["b"],
        "flags": [{"f": "pair", "v": v, "r": r}],
    })
items.sort(key=lambda x: (x["batch"], x["set"], x["pair_id"]))
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("chunk_*.json"):
    old.unlink()
chunks = [items[i:i + PER_CHUNK] for i in range(0, len(items), PER_CHUNK)]
for i, ch in enumerate(chunks, 1):
    (OUT / f"chunk_{i:02d}.json").write_text(json.dumps(ch, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
(OUT / "index.json").write_text(json.dumps({"pairs_to_verify": len(items),
                                             "chunks": len(chunks)}, ensure_ascii=False),
                                encoding="utf-8")
print(json.dumps({"flagged_frames": len(bad) + len(review),
                  "bad_frames": len(bad), "review_frames": len(review),
                  "pairs_to_verify": len(items), "chunks": len(chunks)},
                 ensure_ascii=False))
