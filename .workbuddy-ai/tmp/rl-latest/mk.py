"""双人 V9.1.1 FaceID RL —— update 60~68 出图拼图"""
from PIL import Image, ImageDraw, ImageFont
import json, os, statistics as st

F = "C:/Windows/Fonts/msyh.ttc"
FB = "C:/Windows/Fonts/msyhbd.ttc"
BG = (255, 255, 255)
INK = (26, 32, 38)
MUT = (112, 122, 132)
FAINT = (150, 158, 166)
POS = (176, 48, 42)      # advantage > 0
NEG = (44, 62, 80)       # advantage < 0
LINE = (228, 232, 237)

UPDATES = list(range(60, 69))
OUT = "D:/codeplus/pictureedit/reports/rl-latest-20261209"


def font(sz, bold=False):
    return ImageFont.truetype(FB if bold else F, sz)


def fit_h(im, h):
    im = im.convert('RGB')
    sc = h / im.height
    return im.resize((max(1, int(im.width * sc)), h), Image.LANCZOS)


def framed(im, color, bw=3):
    n = Image.new('RGB', (im.width + 2 * bw, im.height + 2 * bw), color)
    n.paste(im, (bw, bw))
    return n


def fmt(v, nd=3):
    return '—' if v != v else f'{v:.{nd}f}'


def load(u):
    d = json.load(open(f'rollout-{u:06d}/rollout.json'))
    rows = []
    for gi, g in enumerate(d['groups']):
        rw = [c['reward'] for c in g['candidates']]

        def m(k):
            v = [r.get(k) for r in rw if r.get(k) is not None]
            return st.mean(v) if v else float('nan')

        rows.append(dict(gi=gi, pair=g['pair_id'], adv=d['advantages'][gi],
                         imgs=[f"rollout-{u:06d}/0{gi}-{i:02d}.png" for i in range(8)],
                         id=m('identity'), hands=m('hands'), pose=m('pose'),
                         layout=m('layout'), bg=m('background')))
    return rows


# ---------------- 单次更新明细 ----------------
def build_update(u):
    rows = load(u)
    CH, GAP, MARGIN = 330, 14, 44
    slot = max(int(576 * CH / 768) for _ in [0])
    width = MARGIN * 2 + 8 * slot + 7 * GAP
    group_h = 70 + CH + 34
    height = MARGIN * 2 + 84 + len(rows) * (group_h + 26)

    canvas = Image.new('RGB', (width, height), BG)
    dr = ImageDraw.Draw(canvas)

    tf = font(34, True)
    dr.text((MARGIN, MARGIN), f'Update {u}', font=tf, fill=INK)
    tw = dr.textlength(f'Update {u}', font=tf)
    dr.text((MARGIN + tw + 22, MARGIN + 10),
            f'第 {u} 次 Guarded-GDPO 更新 · {len(rows)} 组 × 8 张 = {len(rows) * 8} 张',
            font=font(21), fill=MUT)
    dr.line([MARGIN, MARGIN + 62, width - MARGIN, MARGIN + 62], fill=LINE, width=2)

    y = MARGIN + 84
    for r in rows:
        dr.text((MARGIN, y), f"group {r['gi']}", font=font(21, True), fill=INK)
        gw = dr.textlength(f"group {r['gi']}", font=font(21, True))
        dr.text((MARGIN + gw + 14, y + 3), r['pair'], font=font(16), fill=FAINT)
        dr.text((MARGIN, y + 34),
                f"identity {fmt(r['id'])}　hands {fmt(r['hands'])}　pose {fmt(r['pose'])}　"
                f"layout {fmt(r['layout'])}　adv {min(r['adv']):+.2f} ~ {max(r['adv']):+.2f}",
                font=font(17), fill=MUT)

        iy = y + 70
        for i, p in enumerate(r['imgs']):
            im = fit_h(Image.open(p), CH)
            x0 = MARGIN + i * (slot + GAP)
            x = x0 + (slot - im.width) // 2
            col = POS if r['adv'][i] > 0 else NEG
            canvas.paste(framed(im, col), (x - 3, iy - 3))
            dr.text((x0 + 3, iy + CH + 8), f'#{i}  {r["adv"][i]:+.2f}',
                    font=font(18, True), fill=col)
        y += group_h + 26

    out = os.path.join(OUT, f'update-{u}.png')
    canvas.save(out)
    return out, canvas.size


# ---------------- 总览 ----------------
def build_overview():
    all_rows = []
    for u in UPDATES:
        for r in load(u):
            r['upd'] = u
            all_rows.append(r)

    TH, TW, GAP, GGAP = 150, 114, 6, 20
    MARGIN, LEFT = 40, 200
    width = MARGIN * 2 + LEFT + 8 * TW + 7 * GAP
    height = MARGIN * 2 + 96 + len(all_rows) * (TH + 26)

    canvas = Image.new('RGB', (width, height), BG)
    dr = ImageDraw.Draw(canvas)

    dr.text((MARGIN, MARGIN), f'Update 60 — 68 · 全部 {len(all_rows) * 8} 张生图',
            font=font(30, True), fill=INK)
    dr.text((MARGIN, MARGIN + 42),
            '红框 advantage > 0，深蓝框 < 0；每行一组 8 张，共 '
            f'{len(all_rows)} 组 {len(all_rows) * 8} 张',
            font=font(17), fill=MUT)
    dr.line([MARGIN, MARGIN + 70, width - MARGIN, MARGIN + 70], fill=LINE, width=2)

    y = MARGIN + 84
    prev = None
    for r in all_rows:
        if prev is not None and r['upd'] != prev:
            dr.line([MARGIN, y - 8, width - MARGIN, y - 8], fill=LINE, width=1)
            y += 6
        prev = r['upd']

        if r['gi'] == 0:
            dr.text((MARGIN, y + 4), f"Update {r['upd']}", font=font(20, True), fill=INK)
        dr.text((MARGIN, y + 34), f"group {r['gi']}", font=font(13), fill=MUT)
        dr.text((MARGIN, y + 58), f"id {fmt(r['id'], 2)}  hands {fmt(r['hands'], 2)}", font=font(12), fill=MUT)
        dr.text((MARGIN, y + 78), f"pose {fmt(r['pose'], 2)}  layout {fmt(r['layout'], 2)}", font=font(12), fill=MUT)
        dr.text((MARGIN, y + 102), f"adv {min(r['adv']):+.2f} ~ {max(r['adv']):+.2f}", font=font(12), fill=MUT)

        for i, p in enumerate(r['imgs']):
            im = fit_h(Image.open(p), TH)
            x0 = MARGIN + LEFT + i * (TW + GAP)
            x = x0 + (TW - im.width) // 2
            col = POS if r['adv'][i] > 0 else NEG
            canvas.paste(framed(im, col, 2), (x - 2, y - 2))
        y += TH + 26

    out = os.path.join(OUT, '00-总览-update60-68.png')
    canvas.save(out)
    return out, canvas.size


os.makedirs(OUT, exist_ok=True)
for u in UPDATES:
    p, s = build_update(u)
    print(p, s)
print(*build_overview())
