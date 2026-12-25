"""冻结本次输入。只读 V12，拒绝遗漏、混入与同名替换。"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
X = Path("/data/shangguanrz/xiaohongshu")
V12 = X / "raw-picures/pic-v12"
PICS = V12 / "two/pictures"
DOWNLOAD = X / "logs/manifest_v12_twopair_r2_a1.json"
REVIEWS = X / "review_queue_v11v12_20261222/verdicts.jsonl"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=1)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources(root):
    files = sorted(p for p in root.glob("*/*") if p.is_file())
    if not files or any(p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp") for p in files):
        raise ValueError("unexpected input tree")
    with ThreadPoolExecutor(6) as pool:
        return {str(p.relative_to(root)): h for p, h in zip(files, pool.map(sha, files))}


def inventory():
    items = load(DOWNLOAD)["notes"]
    notes = {x["note_id"]: x["status"] for x in items}
    if len(notes) != len(items) or Counter(notes.values()) != {
            "skipped_existing": 266, "downloaded": 197, "no_valid_media": 1}:
        raise ValueError("download manifest changed")
    files = sources(PICS)
    rows = []
    for rel, digest in files.items():
        note, name = rel.split("/")
        if notes[note] == "no_valid_media" or not name.startswith(note + "_"):
            raise ValueError(rel)
        rows.append(dict(rel=rel, sha=digest, new=notes[note] == "downloaded"))
    late = {r["rel"].split("/")[0] for r in rows if r["new"]}
    if (len(rows), sum(r["new"] for r in rows), len(late)) != (2136, 906, 168):
        raise ValueError("V12 scope changed")
    return dict(root=str(PICS), download_sha=sha(DOWNLOAD), images=rows, input_sha=signature(rows))


def check(plan):
    if inventory() != plan:
        raise ValueError("inputs changed, freeze a fresh run")


if __name__ == "__main__":
    dest = BASE / "data" / sys.argv[1]
    if dest.exists():
        check(load(dest))
        print("all input hashes unchanged")
    else:
        obj = inventory()
        save(dest, obj)
        print(len(obj["images"]), obj["input_sha"])
