#!/usr/bin/env python3
"""Build visual-review assets for pic-v8 / pic-v9 / pic-v10 double-person pairs
that have never been visually reviewed (paired but not reviewed).

Asset model
------------
1. inventory.json      : one row per pair -> sid, tier, set, pair_id, note ids,
                          frame keys, absolute a/b paths, sha256, prescreen flag.
2. note_sheets/        : one image per (batch, note). Contains every frame that
                          participates in that note's pairs (sft and/or rl),
                          labelled "f<idx> [sft,rl]". Bad frames cluster per note,
                          so frame-level verdicts here determine most pair verdicts.
3. pair_sheets/        : one image per group of 8 cross-note pairs (A|B, 300px).
                          Same-note pairs are covered by their note sheet.

Read-only on the dataset: this script never deletes or moves source material.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BATCHES = ["pic-v8", "pic-v9", "pic-v10"]
SETS = ["sft", "rl"]
BASE = Path("/data/shangguanrz/xiaohongshu/raw-picures")
OUT_ROOT = Path("/data/shangguanrz/xhs_review_v8_v10")
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

IMG_H = 260
PAIR_H = 300
COLS = 3
PAD, GAP, LABEL_H = 12, 10, 22


def font(sz):
    for idx in (2, 0):
        try:
            return ImageFont.truetype(FONT_PATH, sz, index=idx)
        except Exception:
            continue
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frame_key(src):
    """6b1f684a000000000b03b145_4.jpg -> 4"""
    stem = Path(src).stem
    return stem.rsplit("_", 1)[-1] if "_" in stem else stem


def load_pairs(batch, setname):
    mpath = BASE / batch / "pairs" / setname / "pairs_manifest.json"
    manifest = json.load(open(mpath))
    root = BASE / batch / "pairs" / setname
    out = []
    for it in manifest.get("pairs", []):
        pdir = root / it["dir"]
        a = pdir / it["a_file"]
        b = pdir / it["b_file"]
        out.append({
            "pair_id": it["pair_id"],
            "dir": it["dir"],
            "note_a": it["dir_a"],
            "note_b": it["dir_b"],
            "frame_a": frame_key(it["src_a"]),
            "frame_b": frame_key(it["src_b"]),
            "a": str(a), "b": str(b),
            "cross_note": it["dir_a"] != it["dir_b"],
            "scores": {k: it.get(k) for k in
                       ("bg_sim", "l1_bg", "person_col_sim", "face_min", "face_mean",
                        "pose_mean", "pose_max", "mask_pose", "sharpness_lap")
                       if k in it},
        })
    return out


def prescreen(a, b):
    """Objective pre-filter. Returns reason string or None."""
    try:
        ia = Image.open(a).convert("L").resize((64, 64))
        ib = Image.open(b).convert("L").resize((64, 64))
    except Exception:
        return "unreadable"
    arr_a = np.asarray(ia, dtype="float32")
    arr_b = np.asarray(ib, dtype="float32")
    if float(np.abs(arr_a - arr_b).mean()) < 3.0:
        return "near_identical"
    for arr in (arr_a, arr_b):
        if arr.mean() < 12 or arr.mean() > 243:
            return "black_or_blank"
    for p in (a, b):
        with Image.open(p) as im:
            w, h = im.size
        if min(w, h) < 200:
            return "too_small"
    return None


def note_sheet(frames, out_path, title):
    f = font(15)
    ft = font(19)
    cols = COLS
    rows = math.ceil(len(frames) / cols)
    with Image.open(frames[0][1]) as probe:
        ar = probe.size[0] / probe.size[1]
    cell_w = int(IMG_H * ar)
    W = PAD * 2 + cols * cell_w + (cols - 1) * GAP
    H = PAD + 34 + rows * (IMG_H + LABEL_H + GAP)
    sheet = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    d.text((PAD, 8), title, fill=(15, 15, 15), font=ft)
    for i, (label, path) in enumerate(frames):
        r, c = divmod(i, cols)
        x = PAD + c * (cell_w + GAP)
        y = PAD + 34 + r * (IMG_H + LABEL_H + GAP)
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                w, h = im.size
                im = im.resize((max(1, int(w * IMG_H / h)), IMG_H), Image.LANCZOS)
            sheet.paste(im, (x, y))
            d.rectangle([x, y, x + im.size[0] - 1, y + IMG_H - 1], outline=(200, 200, 200))
        except Exception:
            d.rectangle([x, y, x + cell_w, y + IMG_H], fill=(230, 200, 200))
            d.text((x + 4, y + 4), "READ FAIL", fill=(200, 0, 0), font=f)
        d.text((x + 2, y + IMG_H + 3), label, fill=(25, 25, 25), font=f)
    sheet.save(out_path, quality=88, optimize=True)


def pair_sheet(items, out_path, title):
    f = font(15)
    ft = font(19)
    cols = 2
    rows = math.ceil(len(items) / cols)
    with Image.open(items[0][1]) as probe:
        ar = probe.size[0] / probe.size[1]
    side_w = int(PAIR_H * ar)
    cell_w = side_w * 2 + 10
    W = PAD * 2 + cols * cell_w + (cols - 1) * GAP
    H = PAD + 34 + rows * (PAIR_H + LABEL_H + GAP)
    sheet = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    d.text((PAD, 8), title, fill=(15, 15, 15), font=ft)
    for i, (label, ap, bp) in enumerate(items):
        r, c = divmod(i, cols)
        x = PAD + c * (cell_w + GAP)
        y = PAD + 34 + r * (PAIR_H + LABEL_H + GAP)
        for j, p in enumerate((ap, bp)):
            px = x + j * (side_w + 10)
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    im = im.resize((max(1, int(w * PAIR_H / h)), PAIR_H), Image.LANCZOS)
                sheet.paste(im, (px, y))
                d.rectangle([px, y, px + im.size[0] - 1, y + PAIR_H - 1], outline=(200, 200, 200))
                d.text((px + 3, y + 3), "A" if j == 0 else "B", fill=(255, 255, 0), font=f)
            except Exception:
                d.rectangle([px, y, px + side_w, y + PAIR_H], fill=(230, 200, 200))
                d.text((px + 4, y + 4), "READ FAIL", fill=(200, 0, 0), font=f)
        d.text((x + 2, y + PAIR_H + 3), label, fill=(25, 25, 25), font=f)
    sheet.save(out_path, quality=88, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--batches", nargs="*", default=BATCHES)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    if not args.dry_run:
        if out_root.exists():
            shutil.rmtree(out_root)
        out_root.mkdir(parents=True)

    summary = {"batches": {}, "totals": {}}
    for batch in args.batches:
        bdir = out_root / batch
        if not args.dry_run:
            bdir.mkdir(parents=True, exist_ok=True)
        inv_all = []
        note_frames = defaultdict(dict)   # note -> frame_key -> (path, setname)
        cross_pairs = []
        for setname in SETS:
            pairs = load_pairs(batch, setname)
            tid = batch.replace("pic-", "v") + "_two"
            for e in pairs:
                e["tier"] = tid
                e["set"] = setname
                e["batch"] = batch
                e["sid"] = f"{tid}_{setname}_{e['pair_id']}"
                e["a_sha256"] = sha256(e["a"])
                e["b_sha256"] = sha256(e["b"])
                e["prescreen"] = prescreen(e["a"], e["b"]) or "clean"
                inv_all.append(e)
                note_frames[e["note_a"]].setdefault(e["frame_a"], [e["a"], set()])[1].add(setname)
                note_frames[e["note_b"]].setdefault(e["frame_b"], [e["b"], set()])[1].add(setname)
                if e["cross_note"]:
                    cross_pairs.append(e)
        if not args.dry_run:
            (bdir / "inventory.json").write_text(
                json.dumps(inv_all, ensure_ascii=False, indent=1), encoding="utf-8")
            ns_dir = bdir / "note_sheets"
            ps_dir = bdir / "pair_sheets"
            ns_dir.mkdir(exist_ok=True)
            ps_dir.mkdir(exist_ok=True)
            index = {}
            for note in sorted(note_frames):
                frames = []
                for fk in sorted(note_frames[note], key=lambda s: (len(s), s)):
                    path, sets = note_frames[note][fk]
                    frames.append((f"f{fk} [{','.join(sorted(sets))}]", path))
                name = f"note_{note}.jpg"
                note_sheet(frames, ns_dir / name,
                           f"{batch}  note {note[:12]}  frames={len(frames)}")
                index[name] = {"note": note, "n_frames": len(frames),
                               "frames": [{"key": k, "path": note_frames[note][k][0],
                                           "sets": sorted(note_frames[note][k][1])}
                                          for k in sorted(note_frames[note],
                                                          key=lambda s: (len(s), s))]}
            (ns_dir / "index.json").write_text(
                json.dumps({"n_notes": len(index), "notes": index}, ensure_ascii=False), encoding="utf-8")
            for i in range(0, len(cross_pairs), 8):
                chunk = cross_pairs[i:i + 8]
                items = [(f"{e['pair_id']}  A:{e['note_a'][:8]}/f{e['frame_a']}  B:{e['note_b'][:8]}/f{e['frame_b']}",
                          e["a"], e["b"]) for e in chunk]
                pair_sheet(items, ps_dir / f"cross_{i // 8:04d}.jpg",
                           f"{batch} cross-note pairs {i}-{i + len(chunk) - 1}")
        summary["batches"][batch] = {
            "pairs": len(inv_all),
            "notes": len(note_frames),
            "cross_note_pairs": len(cross_pairs),
            "note_sheets": len(note_frames),
            "pair_sheets": math.ceil(len(cross_pairs) / 8),
            "prescreen_hits": sum(1 for e in inv_all if e["prescreen"] != "clean"),
        }
        print(f"[{batch}] pairs={len(inv_all)} notes={len(note_frames)} "
              f"cross={len(cross_pairs)} sheets={math.ceil(len(cross_pairs) / 8)} "
              f"prescreen_hits={summary['batches'][batch]['prescreen_hits']}")

    summary["totals"] = {
        "pairs": sum(b["pairs"] for b in summary["batches"].values()),
        "note_sheets": sum(b["note_sheets"] for b in summary["batches"].values()),
        "pair_sheets": sum(b["pair_sheets"] for b in summary["batches"].values()),
        "cross_note_pairs": sum(b["cross_note_pairs"] for b in summary["batches"].values()),
        "prescreen_hits": sum(b["prescreen_hits"] for b in summary["batches"].values()),
    }
    if not args.dry_run:
        (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print("TOTAL", json.dumps(summary["totals"], ensure_ascii=False))


if __name__ == "__main__":
    main()
