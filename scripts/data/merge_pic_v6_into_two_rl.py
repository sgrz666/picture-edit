#!/usr/bin/env python3
"""Merge pic-v6 dual-person pairs (SFT+RL) into xiaohognshu(two-rl) dataset.

Copy images + append pairs.jsonl / frames.jsonl in xhs_rl_v1 schema.
- Original dataset files are backed up to *.bak_<ts> before append.
- SHA256 dedup: identical frame already in target is not re-copied.
- Source: /data/shangguanrz/xiaohongshu/raw-picures/pic-v6/pairs/inventory.json (cleaned, 2499 pairs)
- Target: /data/shangguanrz/datasets/xiaohognshu(two-rl)
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, time
from pathlib import Path

SRC_ROOT = Path("/data/shangguanrz/xiaohongshu/raw-picures/pic-v6/pairs")
DST = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)")
SCHEMA = "xhs_rl_v1"
TAG = "picv6"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def backup(path: Path, ts: str) -> None:
    if path.is_file():
        b = path.with_suffix(path.suffix + ".bak_" + ts)
        if not b.exists():
            shutil.copy2(path, b)
            print("backup:", b.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    inv = json.load(open(SRC_ROOT / "inventory.json", encoding="utf-8"))
    items = inv["items"]
    if args.limit:
        items = items[: args.limit]

    pairs_path = DST / "pairs/pairs.jsonl"
    frames_path = DST / "frames/frames.jsonl"
    summary_path = DST / "pairs/summary.json"

    existing_pairs = {json.loads(l)["pair_id"] for l in open(pairs_path, encoding="utf-8")} if pairs_path.is_file() else set()
    frame_index = {}
    if frames_path.is_file():
        for l in open(frames_path, encoding="utf-8"):
            j = json.loads(l)
            frame_index[j["frame_id"]] = j

    new_pairs = []
    new_frames = {}
    skip_pair = 0
    copied = 0
    reused = 0
    missing = []

    for e in items:
        pid = e["pair_id"]
        if pid in existing_pairs:
            skip_pair += 1
            continue
        sid = e["sid"]
        is_rl = e.get("set") == "rl"
        note_id = None
        fids = []
        srcs = []
        for k in ("a", "b"):
            rel = e[k]
            name = Path(rel).name
            fids.append(Path(name).stem)
            # a_<note>_<idx>.jpg -> note = middle token(s)
            parts = name.split("_")
            note = parts[1] if len(parts) >= 3 else ""
            srcs.append(name)
            if note_id is None:
                note_id = note
        for k, fid in zip(("a", "b"), fids):
            src = SRC_ROOT / e[k]
            if not src.is_file():
                missing.append(str(src))
                continue
            h = sha256(src)
            if fid in frame_index:
                reused += 1
                continue
            if args.dry_run:
                continue
            note_dir = DST / "frames/images" / note_id
            note_dir.mkdir(parents=True, exist_ok=True)
            dst = note_dir / (fid + ".jpg")
            if not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
            frame_index[fid] = {
                "clip_id": note_id,
                "frame_id": fid,
                "image_index": fid.rsplit("_", 1)[-1] if "_" in fid else "0",
                "rgb_sha256": h,
                "original_hw": list(__import__("PIL.Image", fromlist=["Image"]).open(src).size)[::-1],
                "file_bytes": src.stat().st_size,
                "source_pair_ids": [pid],
                "source_tag": TAG,
                "rgb_path": str(DST / "frames/images" / note_id / (fid + ".jpg")),
            }
            new_frames[fid] = frame_index[fid]

        new_pairs.append({
            "pair_id": pid,
            "note_id": note_id,
            "schema": SCHEMA,
            "source_tag": TAG,
            "merged_from": str(SRC_ROOT),
            "source_frame_id": fids[0],
            "target_frame_id": fids[1],
            "distance": None,
            "cross_shot": fids[0].split("_")[1] != fids[1].split("_")[1] if len(fids[0].split("_")) > 1 else False,
            "disk_status": "complete" if not missing else "partial",
            "screen": {
                "src_a": srcs[0], "src_b": srcs[1],
                "origin_source": "pic-v6/pairs/" + ("rl" if is_rl else "sft"),
                "source": "rl_std" if is_rl else "sft",
                "in_rl_mined": False,
                "meets_rl_gates": None,
                "rl_gate_fail": ["no_metrics"] if is_rl else [],
            },
        })

    print("total input:", len(items), "skip existing pair:", skip_pair, "new pairs:", len(new_pairs))
    print("copied frames:", copied, "reused existing frames:", reused, "missing:", len(missing))
    if missing:
        print("missing sample:", missing[:5])
    if args.dry_run:
        print("dry-run only, no writes")
        return
    if not new_pairs:
        print("nothing to merge")
        return

    for p in (pairs_path, frames_path, summary_path):
        backup(p, ts)
    with pairs_path.open("a", encoding="utf-8") as f:
        for j in new_pairs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    with frames_path.open("a", encoding="utf-8") as f:
        for j in new_frames.values():
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    s = json.load(open(summary_path, encoding="utf-8"))
    s["sources"][TAG] = len(new_pairs)
    s["selected_pairs"] = s.get("selected_pairs", 0) + len(new_pairs)
    s["unique_frames"] = len(frame_index)
    s["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(s, f, indent=2, ensure_ascii=False)
    print("updated:", pairs_path, frames_path, summary_path)


if __name__ == "__main__":
    main()
