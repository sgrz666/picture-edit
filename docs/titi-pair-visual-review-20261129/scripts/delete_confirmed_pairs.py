#!/usr/bin/env python3
"""用户确认后，删除已 copy 到 todelete/ 的坏对原目录。

安全措施：
- 只删 moved_manifest.json 里列出的 (tier, set, pair_id) 精确路径，无通配符；
- 删除前逐项校验 todelete 副本存在且与源目录逐字节一致，不一致即中止；
- 删除后复查：源已不存在、副本仍在。
用法：python3 delete_confirmed_pairs.py [--dry-run]
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

REVIEW = Path(__file__).resolve().parent.parent
ROOT = REVIEW.parent
MF = REVIEW / "moved_manifest.json"


def dir_hash(d: Path):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(d.iterdir()) if f.is_file()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    mf = json.loads(MF.read_text(encoding="utf-8"))
    items = mf["items"]
    print(f"manifest items: {len(items)}")

    # 第一步：全量校验备份
    plan = []
    for it in items:
        for s in it["sets"]:
            src = ROOT / it["tier"] / "pairs-final" / s / it["pair_id"]
            dst = ROOT / "todelete" / it["tier"] / s / it["pair_id"]
            if not src.is_dir():
                print(f"[skip] src missing (already deleted?): {src}")
                continue
            if not dst.is_dir():
                raise SystemExit(f"ABORT: backup missing {dst}")
            if dir_hash(src) != dir_hash(dst):
                raise SystemExit(f"ABORT: backup mismatch {dst}")
            plan.append((src, dst))
    print(f"verified backups: {len(plan)}; plan delete {len(plan)} source dirs")

    # 第二步：删除
    deleted = 0
    for src, _ in plan:
        if args.dry_run:
            print(f"[dry] rm -rf {src}")
        else:
            shutil.rmtree(src)
            deleted += 1
            print(f"deleted {src}")

    # 第三步：复查
    if not args.dry_run:
        bad = [str(s) for s, _ in plan if s.exists()]
        miss = [str(d) for _, d in plan if not d.is_dir()]
        print(f"post-check: sources remaining={len(bad)} backups missing={len(miss)}")
        if bad or miss:
            raise SystemExit("post-check FAILED")
        mf["deleted_originals"] = True
        mf["deleted_at"] = "2026-11-29"
        mf["deleted_note"] = "用户 2026-11-29 确认后删除 pairs-final 原目录；todelete/ 副本保留为存档"
        mf["deleted_count"] = deleted
        MF.write_text(json.dumps(mf, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"manifest updated: deleted_originals={deleted}")


if __name__ == "__main__":
    main()
