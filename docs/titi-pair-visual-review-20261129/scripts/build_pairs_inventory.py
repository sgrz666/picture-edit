#!/usr/bin/env python3
"""4.是踢踢呀 SFT/RL 配对视觉筛选：全量清单构建。

读 8 份 pairs_manifest_{photo,video}.json（one/two × sft/rl），
合并为 pair_visual_review_20261129/pairs.json。

条目键 = (tier, pair_id)；sets 记录该对出现在哪些档位目录。
SFT 对必然也是 RL 对（RL 目录是超集），sets=["sft","rl"] 时目检一次即覆盖两档。
"""
import json
import sys
from pathlib import Path

ROOT = Path("/data/shangguanrz/xiaohongshu/author/4.是踢踢呀")
OUT_DIR = ROOT / "pair_visual_review_20261129"
OUT = OUT_DIR / "pairs.json"

TIER_SETS = [("one", "sft"), ("one", "rl"), ("two", "sft"), ("two", "rl")]
KEEP_METRICS = [
    "bg_sim", "face_sim", "l1_bg", "person_col_sim", "pose_diff",
    "mask_pose", "center_dist", "bg_color_sim", "pfrac_ratio",
]


def main():
    merged = {}
    for tier, set_name in TIER_SETS:
        base = ROOT / tier / "pairs-final" / set_name
        for kind in ("photo", "video"):
            mf = base / f"pairs_manifest_{kind}.json"
            if not mf.exists():
                print(f"[warn] missing {mf}", file=sys.stderr)
                continue
            data = json.loads(mf.read_text(encoding="utf-8"))
            rows = data.get("pairs", [])
            n_new = 0
            n_upd = 0
            for r in rows:
                pair_id = r.get("pair_id")
                if not pair_id:
                    continue
                key = (tier, pair_id)
                note = r.get("note") or r.get("video_id") or ""
                entry = merged.get(key)
                if entry is None:
                    entry = {
                        "tier": tier,
                        "pair_id": pair_id,
                        "kind": kind,
                        "sets": [],
                        "src_key": f"{tier}|{kind}|{note}",
                        "note": note,
                        "metrics": {},
                        "a": None,
                        "b": None,
                        "a_by_set": {},
                        "b_by_set": {},
                    }
                    merged[key] = entry
                    n_new += 1
                else:
                    n_upd += 1
                if set_name not in entry["sets"]:
                    entry["sets"].append(set_name)
                a_file = r.get("a_file")
                b_file = r.get("b_file")
                entry["a_by_set"][set_name] = str(base / r["dir"] / a_file) if a_file else None
                entry["b_by_set"][set_name] = str(base / r["dir"] / b_file) if b_file else None
                if entry["a"] is None or set_name == "sft":
                    entry["a"] = entry["a_by_set"][set_name]
                    entry["b"] = entry["b_by_set"][set_name]
                for m in KEEP_METRICS:
                    if m in r and m not in entry["metrics"]:
                        entry["metrics"][m] = r[m]
                    elif m in r and set_name == "sft":
                        entry["metrics"][m] = r[m]
            print(f"{tier}/{set_name}/{kind}: {len(rows)} rows (+{n_new} new, ={n_upd} merged)")

    items = sorted(merged.values(), key=lambda e: (e["tier"], e["kind"], e["pair_id"]))
    for e in items:
        e["sets"] = sorted(e["sets"])

    # 一致性检查：SFT/RL 按 pair_id 独立编号，同名不代表同内容，不做 sft⊆rl 检查；只查文件缺失
    stats = {}
    problems = []
    for e in items:
        for p in (e["a"], e["b"]):
            if not p or not Path(p).exists():
                problems.append(("missing_file", e["tier"], e["pair_id"], p))
                e["missing"] = True
    by_key = {}
    for e in items:
        k = (e["tier"], tuple(e["sets"]))
        by_key[k] = by_key.get(k, 0) + 1
    stats["by_tier_sets"] = {"%s/%s" % (t, "+".join(s)): n for (t, s), n in sorted(by_key.items())}
    stats["by_tier_kind"] = {
        "%s/%s" % (t, k): sum(1 for e in items if e["tier"] == t and e["kind"] == k)
        for t in ("one", "two") for k in ("photo", "video")
    }
    stats["total"] = len(items)
    stats["phase_sft"] = sum(1 for e in items if "sft" in e["sets"])
    stats["phase_rl_only"] = sum(1 for e in items if e["sets"] == ["rl"])
    stats["problems"] = problems[:50]
    stats["problem_count"] = len(problems)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
