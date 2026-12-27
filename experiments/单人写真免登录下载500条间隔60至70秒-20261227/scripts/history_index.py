"""只读索引既有笔记目录和已审清单，避免和跨目录续采重复。"""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
X = Path("/data/shangguanrz/xiaohongshu")
OUT = X / "免登录下载/单人" / ROOT.name
LEGACY = ROOT.parent / "单人笔记OpenCLI慢速续采-20261226" / "output"


def bind_sources():
    for name, digest in (
        ("search_single_batch", "52f65ac96b416f258f5c3a06f8e3e444fbf5386ec4b52610fc3338900e7c7d4b"),
        ("batch_xhs_download", "942e7461762dd462c02f9b4ae88f19aa4c24610e77b849ab04143346edc45c52"),
    ):
        if hashlib.sha256((ROOT / "source" / (name + ".py")).read_bytes()).hexdigest() != digest:
            raise ValueError("source version changed")
    sys.path.insert(0, str(ROOT / "source"))


def main():
    bind_sources()
    import search_single_batch as search
    roots = [X / x for x in search.DEFAULT_DEDUP_SUBDIRS] + [LEGACY]
    if not LEGACY.is_dir():
        raise FileNotFoundError("previous queue unavailable")
    existing, scanned = search.scan_existing_note_ids(roots)
    disk = len(existing)
    for f in (X / "免登录下载").rglob("approved_ids.txt"):
        if OUT not in f.parents:
            existing.update(n for n in f.read_text().split() if search.NOTE_ID_RE.fullmatch(n))
    with (OUT / "private/existing.json").open("x") as f:
        json.dump(sorted(existing), f)
    print(json.dumps(dict(roots=len(scanned), disk=disk, excluded=len(existing))))


if __name__ == "__main__":
    os.umask(0o077)
    main()
