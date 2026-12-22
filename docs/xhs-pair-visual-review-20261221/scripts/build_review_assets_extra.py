#!/usr/bin/env python3
"""Build review assets for the second wave of never-reviewed XHS pairs:
  * author/3.小野一舟 two/tier video pairs (vpair_*) - 2,699 pairs / 202 videos
  * raw-picures/pic-v4 one  (photo pairs)
  * raw-picures/pic-v5 one + two (photo pairs)

Pair dirs are read directly (these sources have no single authoritative
manifest for every set), the a_*/b_* jpg names carry the note id and frame key.
Same asset model as build_v8_v10_review_assets.py: inventory.json + one sheet
per note + A|B sheets for cross-note pairs. Read-only on the dataset.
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

X = Path("/data/shangguanrz/xiaohongshu")
OUT_ROOT = Path("/data/shangguanrz/xhs_review_extra")
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

IMG_H = 260
PAIR_H = 300
COLS = 3
MAX_FRAMES_PER_SHEET = 12
PAD, GAP, LABEL_H = 12, 10, 22

# label, tier, set, pairs_root
SOURCES = [
    ("a3vid", "two", "sft", X / "author/3.小野一舟/two/pairs-final/sft"),
    ("a3vid", "two", "rl",  X / "author/3.小野一舟/two/pairs-final/rl"),
    ("v4",    "one", "sft", X / "raw-picures/pic-v4/one/pairs-final/sft"),
    ("v4",    "one", "rl",  X / "raw-picures/pic-v4/one/pairs-final/rl"),
    ("v5",    "one", "sft", X / "raw-picures/pic-v5/one/pairs-final/sft"),
    ("v5",    "one", "rl",  X / "raw-picures/pic-v5/one/pairs-final/rl"),
    ("v5",    "two", "sft", X / "raw-picures/pic-v5/two/pairs-final/sft"),
    ("v5",    "two", "rl",  X / "raw-picures/pic-v5/two/pairs-final/rl"),
]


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


def parse_name(path):
    """a_<note24>_f00099.jpg -> (note24, 'f00099');  a_<note24>_12.jpg -> (note24, '12')"""
    stem = Path(path).stem
    parts = stem.split("_")
    if len(parts) >= 3 and len(parts[1]) >= 16:
        return parts[1][:24], "_".join(parts[2:])
    if len(parts) >= 2 and len(parts[1]) >= 16:
        return parts[1][:24], ""
    return stem, ""


def prescreen(a, b):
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
    f, ft = font(15), font(19)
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
    f, ft = font(15), font(19)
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


def scan_source(label, tier, setname, root):
    tier_id = f"{label}_{tier}"
    inv = []
    notes = defaultdict(dict)
    cross = []
    for pdir in sorted(root.iterdir()):
        if not pdir.is_dir() or not pdir.name.startswith(("pair_", "vpair_")):
            continue
        ag = sorted(pdir.glob("a_*"))
        bg = sorted(pdir.glob("b_*"))
        if len(ag) != 1 or len(bg) != 1:
            continue
        a, b = str(ag[0]), str(bg[0])
        na, fa = parse_name(a)
        nb, fb = parse_name(b)
        e = {
            "sid": f"{tier_id}_{setname}_{pdir.name}",
            "tier": tier_id, "set": setname, "batch": label,
            "pairs_root": str(root),
            "pair_id": pdir.name, "dir": pdir.name,
            "note_a": na, "note_b": nb, "frame_a": fa, "frame_b": fb,
            "a": a, "b": b, "cross_note": na != nb,
            "a_sha256": sha256(a), "b_sha256": sha256(b),
            "prescreen": prescreen(a, b) or "clean",
        }
        inv.append(e)
        notes[na].setdefault(fa, [a, set()])[1].add(setname)
        notes[nb].setdefault(fb, [b, set()])[1].add(setname)
        if e["cross_note"]:
            cross.append(e)
    return inv, notes, cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    if not args.dry_run:
        if out_root.exists():
            shutil.rmtree(out_root)
        out_root.mkdir(parents=True)

    summary = {}
    # Sources sharing (label, setname) share one output directory (v5/one and
    # v5/two both live under v5/<set>), so merge them before writing metadata.
    groups = {}
    for label, tier, setname, root in SOURCES:
        if not root.is_dir():
            print(f"[skip] {label}/{tier}/{setname}: {root} missing")
            continue
        inv, notes, cross = scan_source(label, tier, setname, root)
        g = groups.setdefault((label, setname), {
            "inv": [], "notes": defaultdict(dict), "cross": [],
        })
        g["inv"].extend(inv)
        for note, fmap in notes.items():
            for fk, (path, sets) in fmap.items():
                g["notes"][note].setdefault(fk, [path, set()])[1].update(sets)
        g["cross"].extend(cross)
        summary[f"{label}/{tier}/{setname}"] = {
            "pairs": len(inv), "notes": len(notes), "cross_note_pairs": len(cross),
            "note_sheets": len(notes), "pair_sheets": math.ceil(len(cross) / 8),
            "prescreen_hits": sum(1 for e in inv if e["prescreen"] != "clean"),
        }
        print(f"[{label}/{tier}/{setname}] pairs={len(inv)} notes={len(notes)} "
              f"cross={len(cross)} prescreen={summary[f'{label}/{tier}/{setname}']['prescreen_hits']}")

    total_sheets = 0
    for (label, setname), g in groups.items():
        inv, notes, cross = g["inv"], g["notes"], g["cross"]
        sdir = out_root / label / setname
        if args.dry_run:
            total_sheets += len(notes)
            continue
        (sdir / "note_sheets").mkdir(parents=True, exist_ok=True)
        (sdir / "pair_sheets").mkdir(parents=True, exist_ok=True)
        (sdir / "inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
        index = {}
        for note in sorted(notes):
            frames = []   # (label, path, key, sets)
            for fk in sorted(notes[note], key=lambda s: (len(s), s)):
                path, sets = notes[note][fk]
                frames.append((f"f{fk} [{','.join(sorted(sets))}]", path, fk, sorted(sets)))
            # video notes can carry dozens of frames; keep each sheet at <=12
            # frames so every cell stays >=260px tall after the client downscales
            chunks = [frames[i:i + MAX_FRAMES_PER_SHEET]
                      for i in range(0, len(frames), MAX_FRAMES_PER_SHEET)]
            for ci, ch in enumerate(chunks, 1):
                name = (f"note_{note}.jpg" if len(chunks) == 1
                        else f"note_{note}_p{ci}.jpg")
                note_sheet([(lab, p) for lab, p, _, _ in ch],
                           sdir / "note_sheets" / name,
                           f"{label}/{setname} note {note[:12]} "
                           f"part {ci}/{len(chunks)} frames={len(ch)}")
                index[name] = {
                    "note": note, "part": ci, "parts": len(chunks),
                    "n_frames": len(ch),
                    "frames": [{"key": k, "path": p, "sets": st}
                               for _, p, k, st in ch],
                }
        total_sheets += len(index)
        (sdir / "note_sheets" / "index.json").write_text(
            json.dumps({"n_notes": len(index), "notes": index}, ensure_ascii=False),
            encoding="utf-8")
        for i in range(0, len(cross), 8):
            chunk = cross[i:i + 8]
            items = [(f"{e['pair_id']} A:{e['note_a'][:8]}/{e['frame_a']} B:{e['note_b'][:8]}/{e['frame_b']}",
                      e["a"], e["b"]) for e in chunk]
            pair_sheet(items, sdir / "pair_sheets" / f"cross_{i // 8:04d}.jpg",
                       f"{label}/{setname} cross-note pairs {i}-{i + len(chunk) - 1}")
    if not args.dry_run:
        (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print("TOTAL pairs:", sum(v["pairs"] for v in summary.values()),
          "note_sheets:", total_sheets,
          "pair_sheets:", sum(v["pair_sheets"] for v in summary.values()))


if __name__ == "__main__":
    main()
