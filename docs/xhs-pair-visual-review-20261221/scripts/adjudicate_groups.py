#!/usr/bin/env python3
"""Group-level adjudication of the cross-note identity disputes.

The reviewers saw the same note groups and reached opposite conclusions
(chunk 17/19 said "different people", chunk 18/20 said "same couple" or
"cannot tell").  Rather than pick a reviewer, apply the objective criterion
they independently derived: a cross-note pair is a different couple when its
face_min falls below the within-note lower bound of either note (same-note
pairs are the same people by construction, so that bound is the threshold
below which the match is worse than the pipeline's own same-note pairs).

Structural verdicts (collage / printed photo / player UI / third person) are
objective and are never overridden.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"D:\codeplus\pictureedit\.workbuddy-ai\tmp\xhs_review_v8_v10")
P = ROOT / "round2_verdicts.jsonl"
rows = [json.loads(l) for l in open(P, encoding="utf-8") if l.strip()]

STRUCT_BAD = ("拼贴", "相纸", "纸质照片", "印刷人像", "播放器", "控件", "九宫格", "辅助线",
               "群像", "三人", "第三人", "遮脸", "口罩", "手机挡脸", "手捂脸")
IDENT_BAD = ("非同一对", "换人", "身份错配", "不同人", "两组人", "不是同一对", "对不上",
             "眼型", "痣", "刘海", "发色", "脸型", "妆造", "假发")


def struct_bad(reason, verdict):
    if verdict != "bad":
        return False
    r = reason or ""
    return any(k in r for k in STRUCT_BAD) and not any(k in r for k in IDENT_BAD)


def ident_bad(reason, verdict):
    if verdict != "bad":
        return False
    r = reason or ""
    return any(k in r for k in IDENT_BAD) and not any(k in r for k in STRUCT_BAD)


inv, inv_by_key = {}, {}
for inv_path in sorted(ROOT.glob("*/inventory.json")):
    for e in json.load(open(inv_path, encoding="utf-8")):
        inv[e["sid"]] = e
        m = re.match(r"(pair_\d+)", e["pair_id"])
        inv_by_key[(e["batch"], e["set"], m.group(1) if m else e["pair_id"])] = e

within = defaultdict(list)
for e in inv.values():
    if e["note_a"] == e["note_b"]:
        fm = e.get("scores", {}).get("face_min")
        if fm is not None:
            within[e["note_a"]].append(fm)
bound = {n: (min(v) if v else None) for n, v in within.items()}


def face_verdict(e):
    if e is None:
        return None, None
    bs = [bound.get(e["note_a"]), bound.get(e["note_b"])]
    bs = [x for x in bs if x is not None]
    fm = e.get("scores", {}).get("face_min")
    if fm is None or not bs:
        return None, None
    thr = min(bs)
    if fm < thr:
        return "bad", f"跨 note face_min={fm} < 两侧 note 同人下界 {thr:.3f}，判为不同两人"
    return "review", f"跨 note face_min={fm} ≥ 两侧 note 同人下界 {thr:.3f}，但妆造/假发差异大，人工再判"


# group by (note_a, note_b) for cross-note pairs
groups = defaultdict(list)
for r in rows:
    b, s = {"vv8": "pic-v8", "vv9": "pic-v9", "vv10": "pic-v10"}.get(r["sid"].split("_")[0], "?"), \
        ("sft" if "_sft_" in r["sid"] else "rl")
    m = re.match(r"(pair_\d+)", r["pair_id"])
    e = inv_by_key.get((b, s, m.group(1) if m else r["pair_id"]))
    if e is None or e["note_a"] == e["note_b"]:
        continue
    groups[(e["note_a"], e["note_b"])].append((r, e))

changed = []
for (na, nb), lst in sorted(groups.items()):
    verdicts = {r["v"] for r, _ in lst}
    has_id_bad = any(ident_bad(r.get("r", ""), r["v"]) for r, _ in lst)
    if not has_id_bad or len(verdicts) == 1:
        continue
    for r, e in lst:
        if struct_bad(r.get("r", ""), r["v"]):
            continue                      # structural bad stands
        if r["v"] == "bad" and not ident_bad(r.get("r", ""), r["v"]):
            continue
        fv, fr = face_verdict(e)
        if fv is None:
            continue
        if r["v"] != fv:
            changed.append((na, nb, r["pair_id"], r["v"], fv))
            r["v"] = fv
            r["reason"] = fr + "（group 身份冲突，按标定准则统一）"
            r["adjudicated"] = "group_facecal"

with open(P, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

c = Counter(r["v"] for r in rows)
print(f"rows={len(rows)} -> {dict(c)}")
print(f"group-level identity re-adjudications: {len(changed)}")
for na, nb, pid, old, new in changed:
    print(f"   {pid}  {na[:8]}<->{nb[:8]}  {old} -> {new}")
print()
print("note-group verdict distribution:")
for (na, nb), lst in sorted(groups.items()):
    d = Counter(r["v"] for r, _ in lst)
    print(f"   {na[:10]} <-> {nb[:10]}: {dict(d)}")
