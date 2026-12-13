from PIL import Image, ImageDraw, ImageFont
import json, os, statistics as st

F = "C:/Windows/Fonts/msyh.ttc"
FB = "C:/Windows/Fonts/msyhbd.ttc"
BG = (255, 255, 255)
INK = (26, 32, 38)
MUT = (110, 120, 130)
POS = (176, 48, 42)
NEG = (44, 62, 80)
LINE = (226, 230, 235)

CH = 330          # 统一图片高度
GAP = 14
MARGIN = 44
LBL = 30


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


def build(upd):
    d = json.load(open(f'rollouts/{upd:06d}.json'))
    groups = d['groups']
    advs = d['advantages']

    prepared = []
    for gi, g in enumerate(groups):
        ims = [fit_h(Image.open(f"imgs/{upd:06d}/0{gi}-{i:02d}.png"), CH)
               for i in range(len(g['candidates']))]
        slot = max(im.width for im in ims)
        prepared.append((gi, g, advs[gi], ims, slot))

    slot_max = max(p[4] for p in prepared)
    width = MARGIN * 2 + 8 * slot_max + 7 * GAP
    group_h = 66 + CH + LBL
    height = MARGIN * 2 + 78 + len(groups) * (group_h + 24)

    canvas = Image.new('RGB', (width, height), BG)
    dr = ImageDraw.Draw(canvas)

    tf = font(34, True)
    dr.text((MARGIN, MARGIN), f'Update {upd}', font=tf, fill=INK)
    tw = dr.textlength(f'Update {upd}', font=tf)
    dr.text((MARGIN + tw + 22, MARGIN + 10),
            f'第 {upd} 次 Guarded-GDPO 更新 · {len(groups)} 组 × 8 张 = {len(groups) * 8} 张',
            font=font(22), fill=MUT)
    dr.line([MARGIN, MARGIN + 60, width - MARGIN, MARGIN + 60], fill=LINE, width=2)

    y = MARGIN + 78
    for gi, g, adv, ims, slot in prepared:
        rw = [c['reward'] for c in g['candidates']]

        def m(k):
            v = [r[k] for r in rw if r.get(k) is not None]
            return st.mean(v) if v else float('nan')

        dr.text((MARGIN, y), f"group {gi}　{g['pair_id']}", font=font(21, True), fill=INK)
        dr.text((MARGIN, y + 34),
                f"identity {m('identity'):.3f}　binding {m('binding'):.3f}　"
                f"hands {m('hands'):.3f}　pose {m('pose'):.3f}　"
                f"adv {min(adv):+.2f} ~ {max(adv):+.2f}",
                font=font(17), fill=MUT)

        iy = y + 66
        for i, im in enumerate(ims):
            x0 = MARGIN + i * (slot + GAP)
            x = x0 + (slot - im.width) // 2
            col = POS if adv[i] > 0 else NEG
            canvas.paste(framed(im, col), (x - 3, iy - 3))
            dr.text((x0 + 2, iy + CH + 6), f'#{i}  {adv[i]:+.2f}',
                    font=font(18, True), fill=col)
        y += group_h + 24

    out = f'sheets/update-{upd:02d}.png'
    canvas.save(out)
    return out, canvas.size


os.makedirs('sheets', exist_ok=True)
for u in range(1, 8):
    p, s = build(u)
    print(p, s)
