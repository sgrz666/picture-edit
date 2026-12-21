#!/usr/bin/env python3
"""Merge round-1 frame flags and round-2 full-resolution verdicts into one
authoritative per-pair verdict table for every pair in the reviewed batches."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\codeplus\pictureedit\.workbuddy-ai\tmp\xhs_review_v8_v10")
OUT = ROOT / "pair_verdicts.jsonl"


def pkey(batch, setname, pair_id):
    m = re.match(r"(pair_\d+)", pair_id or "")
    return (batch, setname, m.group(1) if m else (pair_id or ""))


# ---- round 1: frame level ----
r1_bad, r1_review, r1_pairs = {}, {}, []
r1_path = ROOT / "round1_verdicts.jsonl"
if r1_path.exists():
    for line in open(r1_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "note" in row:
            for fl in row.get("flags", []):
                k = (row["batch"], row["note"], str(fl["f"]))
                if fl["v"] == "bad":
                    r1_bad[k] = fl.get("r", "")
                else:
                    r1_review.setdefault(k, fl.get("r", ""))
        elif row.get("kind") == "pair":
            for fl in row.get("flags", []):
                r1_pairs.append((row["batch"], fl["pair_id"], fl["v"], fl.get("r", "")))

# ---- round 2: pair level (authoritative) ----
r2 = {}
r2_path = ROOT / "round2_verdicts.jsonl"
if r2_path.exists():
    for line in open(r2_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        b = {"vv8": "pic-v8", "vv9": "pic-v9", "vv10": "pic-v10"}.get(row["sid"].split("_")[0], "?")
        s = "sft" if "_sft_" in row["sid"] else "rl"
        r2[pkey(b, s, row["pair_id"])] = row

rows = []
stats = Counter()
for inv_path in sorted(ROOT.glob("*/inventory.json")):
    for e in json.load(open(inv_path, encoding="utf-8")):
        k = pkey(e["batch"], e["set"], e["pair_id"])
        ka = (e["batch"], e["note_a"], str(e["frame_a"]))
        kb = (e["batch"], e["note_b"], str(e["frame_b"]))
        r1_reasons = [f"{ka[2]}:{r1_bad[ka]}" for _ in [0] if ka in r1_bad]
        r1_reasons += [f"{kb[2]}:{r1_bad[kb]}" for _ in [0] if kb in r1_bad]
        r1_v = "bad" if r1_reasons else ("review" if (ka in r1_review or kb in r1_review) else "good")

        r2row = r2.get(k)
        if r2row:
            v, reason, source = r2row["v"], r2row.get("r", ""), "round2"
            if r2row.get("adjudicated"):
                source += "+" + r2row["adjudicated"]
        else:
            v = r1_v
            source = "round1"
            reason = "; ".join(r1_reasons) if r1_v == "bad" else ""
        rows.append({
            "sid": e["sid"], "tier": e["tier"], "set": e["set"], "batch": e["batch"],
            "pair_id": e["pair_id"], "note_a": e["note_a"], "note_b": e["note_b"],
            "frame_a": e["frame_a"], "frame_b": e["frame_b"],
            "verdict": v, "reason": reason, "source": source,
        })
        stats[(e["batch"], e["set"], v)] += 1
        stats[(e["batch"], "ALL", v)] += 1

with open(OUT, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"pairs={len(rows)}  round2 covered={len(r2)}")
for b in sorted({k[0] for k in stats if k[1] == "ALL"}):
    for s in sorted({k[1] for k in stats if k[0] == b and k[1] != "ALL"}):
        d = {k[2]: v for k, v in stats.items() if k[0] == b and k[1] == s}
        print(f"  {b}/{s}: good={d.get('good',0)} review={d.get('review',0)} bad={d.get('bad',0)}")
    d = {k[2]: v for k, v in stats.items() if k[0] == b and k[1] == "ALL"}
    print(f"  {b}/ALL: good={d.get('good',0)} review={d.get('review',0)} bad={d.get('bad',0)}")
print("->", OUT)
