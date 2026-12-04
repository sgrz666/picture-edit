# -*- coding: utf-8 -*-
"""40 对 val 初始化结果的四列接触表：Source | SDPose | GT | Output。
口径与 baseline-panel-v1.py 完全一致（同一 canvas 契约、同一条件图来源），
只是从 6 对扩到 manifest 全部 40 对，并按每 10 对一张拆分。只读，不覆盖任何既有产物。"""
import json
import math
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps, ImageFont

root = Path('/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1')
sys.path.insert(0, str(root / 'source/runtime-v3'))
from src.data.canvas_contract import CanvasSpec

pairs = {x['pair_id']: x for x in json.loads((root / 'data/evaluation.json').read_text())}
records = json.loads((root / 'output/generation/initial/manifest.json').read_text())['records']
assert len(records) == 40, 'expect 40 records, got %d' % len(records)

COLS = [('Source', 'source'), ('SDPose', 'sdpose'), ('GT', 'gt'), ('Output init', 'out')]
TILE = (232, 205)
PITCH_X, PITCH_Y = 240, 240
PER_SHEET = 10
HEADER = 34

try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
except Exception:
    font = ImageFont.load_default()


def row_images(rec):
    pair = pairs[rec['pair_id']]
    condition = json.loads((root / f"conditions/{rec['pair_id']}.json").read_text())
    imgs = {}
    for key, cv in [('source_rgb', 'source_canvas'), ('target_rgb', 'target_canvas')]:
        with Image.open(pair[key]['path']) as im:
            imgs[key] = CanvasSpec.from_record(pair[cv]).image(im.convert('RGB'))
    with Image.open(condition['images'][1]['file']['path']) as im:
        sdpose = im.convert('RGB')
    with Image.open(rec['path']) as im:
        out = im.convert('RGB')
    return [('Source', imgs['source_rgb']), ('SDPose', sdpose), ('GT', imgs['target_rgb']),
            ('Output init', out)]


parts = math.ceil(len(records) / PER_SHEET)
outputs = []
for p in range(parts):
    chunk = records[p * PER_SHEET:(p + 1) * PER_SHEET]
    canvas = Image.new('RGB', (4 * PITCH_X + 16, HEADER + len(chunk) * PITCH_Y + 8), '#171c22')
    draw = ImageDraw.Draw(canvas)
    for col, (title, _) in enumerate(COLS):
        draw.text((col * PITCH_X + 8, 9), title, fill='white', font=font)
    for i, rec in enumerate(chunk):
        y = HEADER + i * PITCH_Y
        draw.text((8, y + 2), rec['pair_id'], fill='#9fb2c8', font=font)
        for col, (_, im) in enumerate(row_images(rec)):
            tile = ImageOps.contain(im, TILE)
            canvas.paste(tile, (col * PITCH_X + (PITCH_X - tile.width) // 2,
                                y + 22 + (TILE[1] - tile.height) // 2))
    out = root / 'report/expanded-run' / ('initial-4col-40pairs-v1-part%d.png' % (p + 1))
    with out.open('xb') as f:
        canvas.save(f, format='PNG')
    outputs.append(str(out))
    print('saved', out, canvas.size)

print('pairs', len(records), 'parts', parts)
