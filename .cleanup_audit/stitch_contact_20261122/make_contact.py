# -*- coding: utf-8 -*-
"""把 output/generation/initial 下 40 张初始化验证图拼成一张带 pair 标签的接触表。只读原图，只写一个新的报告文件。"""
import glob
import math
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = "/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1"
SRC = os.path.join(ROOT, "output/generation/initial")
OUT = os.path.join(ROOT, "report/expanded-run/initial-40-contact-v1.png")

TILE_W = 300
PAD = 8
LABEL_H = 26
COLS = 5
BG = (24, 26, 34)
FG = (230, 230, 230)

files = sorted(glob.glob(os.path.join(SRC, "pair_*_seed42.png")))
assert len(files) == 40, "expect 40 init images, got %d" % len(files)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
except Exception:
    font = ImageFont.load_default()

# 统一按第一张的宽高比定 tile 高，逐张 thumbnail（不放大，只缩小）
tiles = []
for p in files:
    im = Image.open(p).convert("RGB")
    h = round(im.height * TILE_W / im.width)
    tiles.append((os.path.basename(p), im.resize((TILE_W, h), Image.LANCZOS)))

tile_h = max(t.height for _, t in tiles)
rows = math.ceil(len(tiles) / COLS)
cell_w = TILE_W + PAD * 2
cell_h = tile_h + LABEL_H + PAD * 2

W = COLS * cell_w + PAD
H = rows * cell_h + PAD
sheet = Image.new("RGB", (W, H), BG)
draw = ImageDraw.Draw(sheet)

for i, (name, tile) in enumerate(tiles):
    r, c = divmod(i, COLS)
    x = PAD + c * cell_w + (cell_w - PAD - tile.width) // 2
    y = PAD + r * cell_h
    sheet.paste(tile, (x, y))
    # pair_469_690609d1_seed42.png -> pair_469 690609d1
    stem = name[len("pair_"):-len("_seed42.png")]
    pid, rgb = stem.split("_", 1)
    label = "%s  %s" % (pid, rgb)
    tw = draw.textlength(label, font=font)
    draw.text((PAD + c * cell_w + (cell_w - PAD - tw) / 2, y + tile_h + 4), label, fill=FG, font=font)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
sheet.save(OUT)
print("saved", OUT, sheet.size, "tiles", len(tiles))
