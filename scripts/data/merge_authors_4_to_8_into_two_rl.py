#!/usr/bin/env python3
"""Merge cleaned dual-person pairs from author 4..8 into xiaohognshu(two-rl).

Sources:
- author4 (4.是踢踢呀/two/pairs-final/rl, excluding 5 pairs in todelete/two/)
- author5 (5.左点儿儿/two/pairs-final/rl)
- author6 (6.去年的画/two/pairs-final/rl)
- author7 (7.南桉-/two/pairs-final/rl)
- author8 (8.KIHONG_/two/choose/{sft,rl}/video_pairs, deduplicated SFT+RL, disk-verified)

Conventions:
- Schema: xhs_rl_v1
- Canonical frame_id: strip leading a_/b_ from filename stem (matching author1..3 & picv5)
- SHA256 deduplication against existing frames.jsonl
- Existing pairs/frames/summary files are backed up to *.bak_<ts> before append.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from PIL import Image

XHS_AUTHOR = Path("/data/shangguanrz/xiaohongshu/author")
DST = Path("/data/shangguanrz/datasets/xiaohognshu(two-rl)")
SCHEMA = "xhs_rl_v1"

AUTHORS_4_TO_7 = [
    ("author4", "4.是踢踢呀"),
    ("author5", "5.左点儿儿"),
    ("author6", "6.去年的画"),
    ("author7", "7.南桉-"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_ab(stem: str) -> str:
    return stem[2:] if stem.startswith(("a_", "b_")) else stem


def clip_id_from_fid(fid: str) -> str:
    return fid.split("_", 1)[0]


def image_index_from_fid(fid: str) -> str:
    return fid.rsplit("_", 1)[-1] if "_" in fid else "0"


def backup(path: Path, ts: str) -> None:
    if path.is_file():
        b = path.with_suffix(path.suffix + ".bak_" + ts)
        if not b.exists():
            shutil.copy2(path, b)
            print("backup:", b.name)


def load_bad_author4(author_dir: Path) -> set[tuple[str, str]]:
    bad: set[tuple[str, str]] = set()
    for s in ("sft", "rl"):
        td = author_dir / "todelete/two" / s
        if not td.is_dir():
            continue
        for pd in td.iterdir():
            if not pd.is_dir():
                continue
            imgs = sorted(f.name for f in pd.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
            a_f = [x for x in imgs if x.startswith("a_")]
            b_f = [x for x in imgs if x.startswith("b_")]
            if a_f and b_f:
                bad.add((a_f[0], b_f[0]))
    return bad


def load_choose_lookup(author_dir: Path) -> dict[tuple[str, str], tuple[str, str, dict]]:
    """Map (a_file, b_file) -> (tier, kind, manifest_entry), prioritizing sft over rl."""
    lookup: dict[tuple[str, str], tuple[str, str, dict]] = {}
    for tier in ("rl", "sft"):
        for kind in ("photo_pairs", "video_pairs"):
            mf = author_dir / "two/choose" / tier / kind / "pairs_manifest.json"
            if not mf.is_file():
                continue
            data = json.loads(mf.read_text(encoding="utf-8"))
            for p in data.get("pairs", []):
                lookup[(p["a_file"], p["b_file"])] = (tier, kind, p)
    return lookup


def build_screen(meta: dict | None, tier: str, is_video: bool, origin_source: str) -> dict:
    if meta is None:
        return {"origin_source": origin_source, "source": "sft" if tier == "sft" else "rl_std"}
    if is_video:
        sc = {
            "bg_sim": meta.get("bg_sim"),
            "face_sim": meta.get("face_sim"),
            "face_verified": meta.get("face_verified"),
            "pose_diff_mean": meta.get("pose_diff_mean"),
            "pose_diff_max": meta.get("pose_diff_max"),
            "mask_pose": meta.get("mask_pose"),
            "l1_bg": meta.get("l1_bg"),
            "person_col_sim": meta.get("person_col_sim"),
            "center_dist": meta.get("center_dist"),
            "pfrac_ratio": meta.get("pfrac_ratio"),
            "dt_sec": meta.get("dt_sec"),
            "origin_source": origin_source,
            "source": "sft" if tier == "sft" else "rl_std",
        }
        return {k: v for k, v in sc.items() if v is not None}
    sc = {
        "src_a": meta.get("src_a"),
        "src_b": meta.get("src_b"),
        "bg_sim": meta.get("bg_sim"),
        "face_min": meta.get("face_min"),
        "face_mean": meta.get("face_mean"),
        "pose_mean": meta.get("pose_mean"),
        "mask_pose": meta.get("mask_pose"),
        "l1_bg": meta.get("l1_bg"),
        "person_col_sim": meta.get("person_col_sim"),
        "pfrac_ratio": meta.get("pfrac_ratio"),
        "ar_ratio": meta.get("ar_ratio"),
        "origin_source": origin_source,
        "source": "sft" if tier == "sft" else "rl_std",
    }
    return {k: v for k, v in sc.items() if v is not None}


def collect_candidates(export_kihong_final: bool, dry_run: bool) -> list[dict]:
    candidates: list[dict] = []

    # 1. Authors 4..7
    for tag, folder in AUTHORS_4_TO_7:
        adir = XHS_AUTHOR / folder
        bad_set = load_bad_author4(adir) if tag == "author4" else set()
        lookup = load_choose_lookup(adir)
        pf_rl = adir / "two/pairs-final/rl"
        skipped_bad = 0
        for pd in sorted(x for x in pf_rl.iterdir() if x.is_dir()):
            imgs = sorted(f for f in pd.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
            a_files = [f for f in imgs if f.name.startswith("a_")]
            b_files = [f for f in imgs if f.name.startswith("b_")]
            if not a_files or not b_files:
                raise RuntimeError(f"Unexpected pair contents in {pd}: {[f.name for f in imgs]}")
            pa, pb = a_files[0], b_files[0]
            if (pa.name, pb.name) in bad_set:
                skipped_bad += 1
                continue
            tier, kind, meta = lookup[(pa.name, pb.name)]
            is_video = kind == "video_pairs"
            source_tag = f"{tag}_video_{tier}" if is_video else tag
            pid = f"{tag}_{pd.name}"
            origin = f"author/{folder}/two/pairs-final/{'sft' if tier == 'sft' else 'rl'}"
            candidates.append(
                {
                    "pair_id": pid,
                    "source_tag": source_tag,
                    "merged_from": str(pf_rl),
                    "src_a_path": pa,
                    "src_b_path": pb,
                    "is_video": is_video,
                    "tier": tier,
                    "meta": meta,
                    "origin_source": origin,
                }
            )
        print(f"collected {tag} ({folder}): skipped_bad={skipped_bad}")

    # 2. Author 8 (8.KIHONG_): SFT + RL deduplicated by (video_id, frame_a, frame_b)
    k_dir = XHS_AUTHOR / "8.KIHONG_"
    seen_k: set[tuple[str, int, int]] = set()
    k_sft_clean: list[tuple[Path, dict]] = []
    k_rl_clean: list[tuple[Path, dict]] = []
    for tier in ("sft", "rl"):
        vp_dir = k_dir / "two/choose" / tier / "video_pairs"
        mf = json.loads((vp_dir / "pairs_manifest.json").read_text(encoding="utf-8"))
        for p in mf.get("pairs", []):
            pdir = vp_dir / p["dir"]
            if not pdir.is_dir():
                continue
            pa = pdir / p["a_file"]
            pb = pdir / p["b_file"]
            if not pa.is_file() or not pb.is_file():
                continue
            if tier == "sft":
                k_sft_clean.append((pdir, p))
            else:
                k_rl_clean.append((pdir, p))
            key = (p["video_id"], int(p["frame_a"]), int(p["frame_b"]))
            if key in seen_k:
                continue
            seen_k.add(key)
            source_tag = f"author8_video_{tier}"
            pid = f"{source_tag}_{p['pair_id']}"
            origin = f"author/8.KIHONG_/two/choose/{tier}/video_pairs"
            candidates.append(
                {
                    "pair_id": pid,
                    "source_tag": source_tag,
                    "merged_from": str(vp_dir),
                    "src_a_path": pa,
                    "src_b_path": pb,
                    "is_video": True,
                    "tier": tier,
                    "meta": p,
                    "origin_source": origin,
                }
            )
    print(f"collected author8 (8.KIHONG_): clean_sft={len(k_sft_clean)}, clean_rl={len(k_rl_clean)}, union={len(seen_k)}")

    if export_kihong_final and not dry_run:
        for tier, items in (("sft", k_sft_clean), ("rl", k_rl_clean)):
            out_d = k_dir / "two/pairs-final" / tier
            out_d.mkdir(parents=True, exist_ok=True)
            manifest_pairs = []
            for pdir, p in items:
                link = out_d / pdir.name
                if not link.exists():
                    rel = os.path.relpath(pdir, out_d)
                    os.symlink(rel, link)
                manifest_pairs.append(p)
            (out_d / "pairs_manifest.json").write_text(
                json.dumps({"total_pairs": len(manifest_pairs), "pairs": manifest_pairs}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(f"exported 8.KIHONG_/two/pairs-final/{{sft,rl}} (symlinks)")

    return candidates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--export-kihong-final", action="store_true")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d_%H%M%S")
    pairs_path = DST / "pairs/pairs.jsonl"
    frames_path = DST / "frames/frames.jsonl"
    summary_path = DST / "pairs/summary.json"

    existing_pairs = [json.loads(l) for l in pairs_path.open(encoding="utf-8")]
    existing_pids = {r["pair_id"] for r in existing_pairs}
    existing_pair_keys = {(r["source_frame_id"], r["target_frame_id"]) for r in existing_pairs}

    frame_index: dict[str, dict] = {}
    for l in frames_path.open(encoding="utf-8"):
        j = json.loads(l)
        frame_index[j["frame_id"]] = j

    candidates = collect_candidates(args.export_kihong_final, args.dry_run)

    new_pairs: list[dict] = []
    new_frames: dict[str, dict] = {}
    skip_existing = 0
    copied_frames = 0
    reused_frames = 0
    sha_mismatch = 0

    for c in candidates:
        pid = c["pair_id"]
        pa, pb = c["src_a_path"], c["src_b_path"]
        fid_a, fid_b = strip_ab(pa.stem), strip_ab(pb.stem)

        if pid in existing_pids or (fid_a, fid_b) in existing_pair_keys:
            skip_existing += 1
            continue

        clip_a, clip_b = clip_id_from_fid(fid_a), clip_id_from_fid(fid_b)
        dst_a = DST / "frames/images" / clip_a / f"{fid_a}{pa.suffix.lower()}"
        dst_b = DST / "frames/images" / clip_b / f"{fid_b}{pb.suffix.lower()}"

        for src, fid, clip_id, dst_img in ((pa, fid_a, clip_a, dst_a), (pb, fid_b, clip_b, dst_b)):
            h = sha256(src)
            if fid in frame_index:
                if frame_index[fid]["rgb_sha256"] != h:
                    sha_mismatch += 1
                    raise RuntimeError(f"SHA256 mismatch for {fid}: {src} vs {frame_index[fid]['rgb_path']}")
                reused_frames += 1
                if pid not in frame_index[fid]["source_pair_ids"]:
                    frame_index[fid]["source_pair_ids"].append(pid)
                continue
            if not args.dry_run:
                dst_img.parent.mkdir(parents=True, exist_ok=True)
                if not dst_img.exists():
                    shutil.copy2(src, dst_img)
            copied_frames += 1
            with Image.open(src) as im:
                w, h_px = im.size
            rec = {
                "clip_id": clip_id,
                "frame_id": fid,
                "image_index": image_index_from_fid(fid),
                "rgb_sha256": h,
                "original_hw": [h_px, w],
                "file_bytes": src.stat().st_size,
                "source_pair_ids": [pid],
                "source_tag": c["source_tag"],
                "rgb_path": str(dst_img),
            }
            frame_index[fid] = rec
            new_frames[fid] = rec

        meta = c["meta"]
        row = {
            "pair_id": pid,
            "note_id": clip_a,
            "schema": SCHEMA,
            "source_tag": c["source_tag"],
            "merged_from": c["merged_from"],
            "source_frame_id": fid_a,
            "target_frame_id": fid_b,
            "source_rgb_path": str(dst_a),
            "target_rgb_path": str(dst_b),
            "distance": meta.get("dt_sec") if c["is_video"] else None,
            "cross_shot": clip_a != clip_b,
            "disk_status": "complete",
            "screen": build_screen(meta, c["tier"], c["is_video"], c["origin_source"]),
        }
        if c["is_video"]:
            row["video_id"] = clip_a
            row["media_type"] = "video"
        existing_pids.add(pid)
        existing_pair_keys.add((fid_a, fid_b))
        new_pairs.append(row)

    print(
        f"Summary: candidates={len(candidates)} skip_existing={skip_existing} "
        f"new_pairs={len(new_pairs)} new_frames={len(new_frames)} "
        f"reused_frames={reused_frames} sha_mismatch={sha_mismatch}"
    )
    print("By source_tag:", dict(Counter(r["source_tag"] for r in new_pairs)))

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

    # Rewrite frames.jsonl so updated source_pair_ids on reused frames are persisted cleanly
    with frames_path.open("w", encoding="utf-8") as f:
        for j in frame_index.values():
            f.write(json.dumps(j, ensure_ascii=False) + "\n")

    all_pairs = existing_pairs + new_pairs
    sources_cnt = dict(Counter(r.get("source_tag", "unknown") for r in all_pairs))
    photo_cnt = sum(1 for r in all_pairs if r.get("media_type") != "video" and "video" not in r.get("source_tag", ""))
    video_cnt = len(all_pairs) - photo_cnt
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    s["sources"] = sources_cnt
    s["selected_pairs"] = len(all_pairs)
    s["unique_frames"] = len(frame_index)
    s["notes_with_frames"] = len({r["clip_id"] for r in frame_index.values()})
    s["photo_pairs"] = photo_cnt
    s["video_pairs"] = video_cnt
    s["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    summary_path.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Updated:", pairs_path, frames_path, summary_path)


if __name__ == "__main__":
    main()
