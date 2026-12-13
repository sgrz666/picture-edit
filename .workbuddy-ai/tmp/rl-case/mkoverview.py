from PIL import Image, ImageDraw, ImageFont
import json, statistics as st

F = "C:/Windows/Fonts/msyh.ttc"
FB = "C:/Windows/Fonts/msyhbd.ttc"
BG = (255, 255, 255)
INK = (26, 32, 38)
MUT = (110, 120, 130)
POS = (176, 48, 42)
NEG = (44, 62, 80)
LINE = (232, 236, 241)

TH = 128          # 缩略图高度
TW = 100          # 缩略图槽宽
GAP = 8
GROUP_GAP = 22    # 两组之间
MARGIN = 40
LEFT = 168        # 左侧标签列


def font(sz, bold=False):
    return ImageFont.truetype(FB if bold else F, sz)


def fit_h(im, h):
    im = im.convert('RGB')
    sc = h / im.height
    return im.resize((max(1, int(im.width * sc)), h), Image.LANCZOS)


def framed(im, color, bw=2):
    n = Image.new('RGB', (im.width + 2 * bw, im.height + 2 * bw), color)
    n.paste(im, (bw, bw))
    return n


rows = []
for upd in range(1, 8):
    d = json.load(open(f'rollouts/{upd:06d}.json'))
    for gi, g in enumerate(d['groups']):
        rw = [c['reward'] for c in g['candidates']]

        def m(k):
            v = [r[k] for r in rw if r.get(k) is not None]
            return st.mean(v) if v else float('nan')

        rows.append(dict(upd=upd, gi=gi, pair=g['pair_id'], adv=d['advantages'][gi],
                         imgs=[f"imgs/{upd:06d}/0{gi}-{i:02d}.png" for i in range(8)],
                         id=m('identity'), bind=m('binding'), hands=m('hands'), pose=m('pose')))

row_h = TH + 30
width = MARGIN * 2 + LEFT + 8 * TW + 7 * GAP
height = MARGIN * 2 + 72 + len(rows) * (row_h + 10)

canvas = Image.new('RGB', (width, height), BG)
dr = ImageDraw.Draw(canvas)

dr.text((MARGIN, MARGIN), '前 7 次更新 · 全部 112 张生图', font=font(30, True), fill=INK)
dr.text((MARGIN, MARGIN + 40),
        '红框 advantage > 0，蓝框 < 0；每行一组 8 张，共 14 组 112 张',
        font=font(17), fill=MUT)
dr.line([MARGIN, MARGIN + 66, width - MARGIN, MARGIN + 66], fill=LINE, width=2)

y = MARGIN + 78
prev_upd = None
for r in rows:
    if r['upd'] != prev_upd and prev_upd is not None:
        dr.line([MARGIN, y - 5, width - MARGIN, y - 5], fill=LINE, width=1)
    prev_upd = r['upd']

    if r['gi'] == 0:
        dr.text((MARGIN, y + 2), f"Update {r['upd']}", font=font(19, True), fill=INK)
    dr.text((MARGIN, y + 28), f"group {r['gi']}", font=font(13), fill=MUT)
    dr.text((MARGIN, y + 50), f"id {r['id']:.2f}  bind {r['bind']:.2f}", font=font(12), fill=MUT)
    dr.text((MARGIN, y + 70), f"hands {r['hands']:.2f}  pose {r['pose']:.2f}", font=font(12), fill=MUT)

    for i, p in enumerate(r['imgs']):
        im = fit_h(Image.open(p), TH)
        x0 = MARGIN + LEFT + i * (TW + GAP)
        x = x0 + (TW - im.width) // 2
        col = POS if r['adv'][i] > 0 else NEG
        canvas.paste(framed(im, col), (x - 2, y - 2))
    y += row_h + 10

canvas.save('sheets/overview.png')
print('overview', canvas.size)
