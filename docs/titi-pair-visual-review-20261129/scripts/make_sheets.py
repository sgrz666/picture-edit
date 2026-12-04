#!/usr/bin/env python3
"""目检拼图：每张 sheet 12 对（3 列 × 4 行），每格左 A（source）| 右 B（target）。

用法：
  python3 make_sheets.py --pairs pairs.json --phase sft --start 0 --count 480 --out-dir sheets
  python3 make_sheets.py --pairs pairs.json --zoom "one|pair_001_68f20f91" --out-dir sheets

--phase sft  取 sets 含 sft 的对（阶段1）
--phase rl   取 sets==["rl"] 的对（阶段2，SFT 已覆盖的不再看）
--zoom       单对高清放大复核，IMG_H=760
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMG_H = 300
ZOOM_H = 760
CELL_W = 508
ZOOM_W = 1200
LABEL_H = 34
COLS, ROWS = 3, 4
PER_SHEET = COLS * ROWS
PAD = 20
HEADER_H = 46
FOOTER_H = 26
GAP_X, GAP_Y = 16, 14

INK = (27, 36, 48)
MUTED = (110, 122, 138)
LINE = (200, 208, 216)
BAD_RED = (220, 38, 38)


def load_font(size):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def fit_box(path, max_w, max_h):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(max_w / w, max_h / h, 1.0)
    if s < 1.0:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return im, (w, h)


def render(entries, out_path, img_h, cell_w, title, foot):
    cols, rows = COLS, ROWS
    cell_h = LABEL_H + img_h + 6
    W = PAD * 2 + cols * cell_w + (cols - 1) * GAP_X
    H = PAD + HEADER_H + rows * (cell_h + GAP_Y) - GAP_Y + FOOTER_H + PAD
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f_label = load_font(16)
    f_small = load_font(13)
    f_head = load_font(18)

    d.text((PAD, PAD), title, font=f_head, fill=INK)
    half = cell_w // 2 - 4
    for i, e in enumerate(entries):
        col, row = i % cols, i // cols
        x = PAD + col * (cell_w + GAP_X)
        y = PAD + HEADER_H + row * (cell_h + GAP_Y)
        label = f"{e['_idx']:04d} {e['pair_id']} [{'+'.join(e['sets'])}] {e['kind']}"
        d.text((x + 2, y + 2), label, font=f_label, fill=INK)
        iy = y + LABEL_H
        try:
            a, _ = fit_box(e["a"], half, img_h)
            b, _ = fit_box(e["b"], half, img_h)
        except Exception as exc:
            d.text((x + 2, iy + img_h // 2), f"LOAD FAIL: {exc}", font=f_label, fill=BAD_RED)
            continue
        total = a.width + 8 + b.width
        sx = x + (cell_w - total) // 2
        canvas.paste(a, (sx, iy))
        canvas.paste(b, (sx + a.width + 8, iy))
        d.rectangle([sx, iy, sx + a.width - 1, iy + a.height - 1], outline=LINE, width=1)
        d.rectangle([sx + a.width + 8, iy, sx + a.width + 8 + b.width - 1, iy + b.height - 1],
                    outline=LINE, width=1)
        d.text((sx, iy - 1), "A", font=f_small, fill=MUTED)
        d.text((sx + a.width + 8, iy - 1), "B", font=f_small, fill=MUTED)

    d.text((PAD, H - PAD - 18), foot, font=f_small, fill=MUTED)
    canvas.save(out_path)
    return W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(Path(__file__).resolve().parent.parent / "pairs.json"))
    ap.add_argument("--phase", choices=["sft", "rl", "rl2"])
    ap.add_argument("--verdicts", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=PER_SHEET)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--zoom", default=None, help="tier|pair_id")
    args = ap.parse_args()

    items = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.zoom:
        tier, pair_id = args.zoom.split("|", 1)
        sel = [e for e in items if e["tier"] == tier and e["pair_id"] == pair_id]
        if not sel:
            raise SystemExit(f"not found: {args.zoom}")
        e = sel[0]
        e["_idx"] = 0
        out = out_dir / f"zoom_{tier}_{pair_id}.png"
        w, h = render([e], out, ZOOM_H, ZOOM_W,
                      f"ZOOM {tier} {pair_id} [{'+'.join(e['sets'])}] {e['kind']}",
                      f"A={e['a']}  B={e['b']}")
        print("saved", out, (w, h))
        return

    if args.phase == "sft":
        sel = [e for e in items if "sft" in e["sets"]]
    elif args.phase == "rl2":
        # 阶段2：RL-only 对，且其 src_key 无 SFT 覆盖，或其 SFT 对有淘汰记录
        import collections
        verdict_path = Path(args.verdicts) if args.verdicts else None
        bad_keys = set()
        if verdict_path and verdict_path.exists():
            for line in verdict_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if isinstance(rec, dict) and rec.get("zoom"):
                    z = rec["zoom"]
                    if z.get("verdict") == "bad" and "|" in z.get("pair", ""):
                        tier, pid = z["pair"].split("|", 1)
                        for e2 in items:
                            if e2["tier"] == tier and e2["pair_id"] == pid:
                                bad_keys.add(e2["src_key"])
                elif isinstance(rec, dict):
                    for b in rec.get("bad", []) or []:
                        tier, pid = b[0], b[1]
                        for e2 in items:
                            if e2["tier"] == tier and e2["pair_id"] == pid:
                                bad_keys.add(e2["src_key"])
        sft_keys = {e["src_key"] for e in items if "sft" in e["sets"]}
        sel = [e for e in items
               if e["sets"] == ["rl"]
               and (e["src_key"] not in sft_keys or e["src_key"] in bad_keys)]
        print(f"bad_sft_src_keys={len(bad_keys)} rl2_pairs={len(sel)}")
    else:
        sel = [e for e in items if e["sets"] == ["rl"]]
    for i, e in enumerate(sel):
        e["_idx"] = i + 1

    batch = sel[args.start: args.start + args.count]
    if not batch:
        raise SystemExit("empty batch")
    author = Path(args.pairs).resolve().parent.parent.name
    first_no = args.start // PER_SHEET + 1
    last_no = (args.start + len(batch) - 1) // PER_SHEET + 1
    made = []
    for no in range(first_no, last_no + 1):
        chunk = batch[(no - first_no) * PER_SHEET: (no - first_no + 1) * PER_SHEET]
        if not chunk:
            break
        out = out_dir / f"s_{args.phase}_{no:03d}.png"
        w, h = render(
            chunk, out, IMG_H, CELL_W,
            f"{author} {args.phase} sheet {no:03d} | pairs {chunk[0]['_idx']}-{chunk[-1]['_idx']} "
            f"of {len(sel)}",
            f"left A (source) | right B (target) - flag bad pairs - "
            f"{Path(args.pairs).name}",
        )
        made.append(str(out))
    print(f"made {len(made)} sheets -> {out_dir}")
    for m in made:
        print(m)


if __name__ == "__main__":
    main()
