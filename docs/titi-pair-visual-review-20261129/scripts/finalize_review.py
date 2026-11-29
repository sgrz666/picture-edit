#!/usr/bin/env python3
"""汇总目检判定：把坏对 copy 到 todelete/（不删除），写 moved_manifest.json 与统计。

用法：python3 finalize_review.py [--dry-run]
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path("/data/shangguanrz/xiaohongshu/author/4.是踢踢呀")
REVIEW = ROOT / "pair_visual_review_20261129"
ITEMS = json.loads((REVIEW / "pairs.json").read_text(encoding="utf-8"))
BY_KEY = {(e["tier"], e["pair_id"]): e for e in ITEMS}

DATE = "2026-11-29"
REASON_HEAD = "SFT/RL 配对人工目检（A|B 拼图逐对查看）：以下对目检不合格，已 copy 至 todelete/ 待复核，未删除原目录"


def collect_verdicts():
    """最后一条记录生效；返回 bad={(tier,pair_id):reason}, reviewed_pairs=set, ok_count"""
    bad = {}
    ok_count = 0
    sheet_seen = set()
    for line in (REVIEW / "verdicts.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("zoom"):
            z = rec["zoom"]
            key_raw = z.get("pair", "")
            if "|" in key_raw:
                tier, pid = key_raw.split("|", 1)
                if (tier, pid) in BY_KEY:
                    if z.get("verdict") == "bad":
                        bad[(tier, pid)] = z.get("reason", "")
                    else:
                        bad.pop((tier, pid), None)
            continue
        sheet = rec.get("sheet")
        if sheet and sheet not in sheet_seen:
            sheet_seen.add(sheet)
        for b in rec.get("bad", []) or []:
            tier, pid, reason = b[0], b[1], b[2] if len(b) > 2 else ""
            bad[(tier, pid)] = reason
        for d in rec.get("doubt", []) or []:
            # doubt 只在后续被修正时清掉；最终 still-doubt 的按待复核不算坏对
            pass
        ok_count += rec.get("ok", 0)
    return bad, ok_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bad, ok_count = collect_verdicts()
    items_out = []
    copied = 0
    for (tier, pid), reason in sorted(bad.items()):
        e = BY_KEY.get((tier, pid))
        if e is None:
            print(f"[skip] unknown pair {tier}/{pid}")
            continue
        entry = {
            "tier": tier,
            "pair_id": pid,
            "sets": e["sets"],
            "kind": e["kind"],
            "note": e["note"],
            "src_key": e["src_key"],
            "phase": "sft" if "sft" in e["sets"] else "rl",
            "reason": reason,
        }
        metrics = {k: e["metrics"][k] for k in ("bg_sim", "face_sim", "l1_bg") if k in e["metrics"]}
        entry["metrics"] = metrics
        items_out.append(entry)
        for set_name in e["sets"]:
            src = ROOT / tier / "pairs-final" / set_name / pid
            dst = ROOT / "todelete" / tier / set_name / pid
            if not src.exists():
                print(f"[warn] missing src {src}")
                continue
            if args.dry_run:
                print(f"[dry] copy {src} -> {dst}")
            else:
                if dst.exists():
                    print(f"[exists] {dst}")
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src, dst)
                    copied += 1

    manifest = {
        "date": DATE,
        "reason": REASON_HEAD,
        "review_dir": str(REVIEW),
        "total_flagged": len(items_out),
        "items": items_out,
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=1)[:2000])
        print(f"[dry-run] would flag {len(items_out)} pairs, copy {copied} dirs")
        return

    (REVIEW / "moved_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    # 统计
    stats = {
        "date": DATE,
        "total_pairs_in_inventory": len(ITEMS),
        "phase1_sft_pairs": sum(1 for e in ITEMS if "sft" in e["sets"]),
        "phase2_rl_only_pairs": sum(1 for e in ITEMS if e["sets"] == ["rl"]),
        "flagged_sft": sum(1 for e in items_out if e["phase"] == "sft"),
        "flagged_rl": sum(1 for e in items_out if e["phase"] == "rl"),
        "flagged_total": len(items_out),
        "dirs_copied_to_todelete": copied,
        "by_tier": {},
    }
    for tier in ("one", "two"):
        stats["by_tier"][tier] = {
            "flagged": sum(1 for e in items_out if e["tier"] == tier),
        }
    (REVIEW / "review_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print("moved_manifest.json / review_stats.json saved under", REVIEW)
    print(f"verdict sheets: {len(set(json.loads(l)['sheet'] for l in (REVIEW/'verdicts.jsonl').read_text(encoding='utf-8').splitlines() if l.strip() and json.loads(l).get('sheet')))}")


if __name__ == "__main__":
    main()
