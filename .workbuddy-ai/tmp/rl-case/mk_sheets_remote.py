#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把双人 V9.1.1 FaceID RL 的全部 rollout 出图拼成面板 + 总览 + 验证图。"""
import json, os, glob, statistics as st
from PIL import Image, ImageDraw, ImageFont

SEG = '/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1/rl-direct-v1/output/segment-001'
OUT = '/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1/rl-direct-v1/report-contact-sheets-20261209'

BG = (255, 255, 255)
INK = (26, 32, 38)
MUT = (110, 120, 130)
POS = (176, 48, 42)
NEG = (44, 62, 80)
LINE = (226, 230, 235)

F = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FB = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'


def font(sz, bold=False):
    p = FB if bold else F
    for idx in (2, 0):
        try:
            return ImageFont.truetype(p, sz, index=idx)
        except Exception:
            continue
    return ImageFont.load_default()


def fit_h(im, h):
    im = im.convert('RGB')
    sc = h / im.height
    return im.resize((max(1, int(im.width * sc)), h), Image.LANCZOS)


def framed(im, color, bw=3):
    n = Image.new('RGB', (im.width + 2 * bw, im.height + 2 * bw), color)
    n.paste(im, (bw, bw))
    return n


def mean_of(cands, k):
    v = [c['reward'][k] for c in cands if c['reward'].get(k) is not None]
    return st.mean(v) if v else float('nan')


def load_rollouts():
    out = []
    for d in sorted(glob.glob(os.path.join(SEG, 'rollout-*'))):
        n = int(os.path.basename(d).split('-')[1])
        pngs = sorted(glob.glob(os.path.join(d, '*.png')))
        js = os.path.join(d, 'rollout.json')
        if not os.path.exists(js) or len(pngs) < 16:
            print('SKIP', d, len(pngs))
            continue
        out.append((n, d, json.load(open(js))))
    return out


def build_panel(n, d, rj, CH=300):
    groups = rj['groups']
    advs = rj['advantages']
    GAP, MARGIN = 12, 40
    prepared = []
    for gi, g in enumerate(groups):
        ims, xs = [], []
        for i, c in enumerate(g['candidates']):
            p = os.path.join(d, f'0{gi}-{i:02d}.png')
            if not os.path.exists(p):
                continue
            ims.append(fit_h(Image.open(p), CH))
        slot = max(im.width for im in ims) if ims else CH * 3 // 4
        prepared.append((gi, g, advs[gi], ims, slot))

    slot_max = max(p[4] for p in prepared)
    ncol = max(len(p[3]) for p in prepared)
    width = MARGIN * 2 + ncol * slot_max + (ncol - 1) * GAP
    row_h = 62 + CH + 30
    height = MARGIN * 2 + 80 + len(prepared) * (row_h + 18)
    canvas = Image.new('RGB', (width, height), BG)
    dr = ImageDraw.Draw(canvas)

    t1 = f'Update {n:03d}'
    dr.text((MARGIN, MARGIN), t1, font=font(34, True), fill=INK)
    tw = dr.textlength(t1, font=font(34, True))
    tot = sum(len(p[3]) for p in prepared)
    dr.text((MARGIN + tw + 20, MARGIN + 12),
            f'第 {n} 次 Guarded-GDPO 更新 · {len(groups)} 组 × 8 张 = {tot} 张 · rollout-{n:06d}',
            font=font(21), fill=MUT)
    dr.line([MARGIN, MARGIN + 58, width - MARGIN, MARGIN + 58], fill=LINE, width=2)

    y = MARGIN + 78
    for gi, g, adv, ims, slot in prepared:
        cands = g['candidates']
        dr.text((MARGIN, y), f'group {gi}　{g["pair_id"]}', font=font(20, True), fill=INK)
        dr.text((MARGIN, y + 30),
                f'identity {mean_of(cands, "identity"):.3f}　binding {mean_of(cands, "binding"):.3f}　'
                f'hands {mean_of(cands, "hands"):.3f}　pose {mean_of(cands, "pose"):.3f}　'
                f'adv {min(adv):+.2f} ~ {max(adv):+.2f}',
                font=font(16), fill=MUT)
        iy = y + 62
        for i, im in enumerate(ims):
            x0 = MARGIN + i * (slot + GAP)
            x = x0 + (slot - im.width) // 2
            col = POS if adv[i] > 0 else NEG
            canvas.paste(framed(im, col), (x - 3, iy - 3))
            dr.text((x0 + 2, iy + CH + 6), f'#{i}  {adv[i]:+.2f}', font=font(17, True), fill=col)
        y += row_h + 18
    return canvas


def build_overview(items, CH=120, per_page=12, page=1):
    GAP, MARGIN, LBLW = 5, 34, 84
    slot = int(CH * 0.78)
    ncol = 16
    width = MARGIN * 2 + LBLW + ncol * (slot + GAP)
    row_h = CH + 30
    height = MARGIN * 2 + 72 + per_page * row_h
    canvas = Image.new('RGB', (width, height), BG)
    dr = ImageDraw.Draw(canvas)
    t = f'全部出图总览 · 第 {page} 页'
    dr.text((MARGIN, MARGIN), t, font=font(30, True), fill=INK)
    tw = dr.textlength(t, font=font(30, True))
    dr.text((MARGIN + tw + 16, MARGIN + 9),
            f'{items[0][0]}–{items[-1][0]} 次更新 · 每行 = 1 次更新（2 组 × 8 张，左 8 右 8）· 红框 advantage>0',
            font=font(18), fill=MUT)
    dr.line([MARGIN, MARGIN + 52, width - MARGIN, MARGIN + 52], fill=LINE, width=2)

    y = MARGIN + 70
    for n, d, rj in items:
        dr.text((MARGIN, y + CH // 2 - 12), f'U{n:03d}', font=font(22, True), fill=INK)
        k = 0
        for gi, g in enumerate(rj['groups']):
            for i in range(len(g['candidates'])):
                p = os.path.join(d, f'0{gi}-{i:02d}.png')
                if not os.path.exists(p) or k >= ncol:
                    continue
                im = fit_h(Image.open(p), CH)
                x0 = MARGIN + LBLW + k * (slot + GAP) + (slot - im.width) // 2
                adv = rj['advantages'][gi][i]
                col = POS if adv > 0 else NEG
                canvas.paste(framed(im, col, 2), (x0 - 2, y - 2))
                k += 1
        y += row_h
    return canvas


def build_val(name, CH=300, cols=5):
    d = os.path.join(SEG, name)
    pngs = sorted(glob.glob(os.path.join(d, '*.png')))
    js = os.path.join(SEG, name + '.json')
    met = {}
    if os.path.exists(js):
        met = json.load(open(js)).get('metrics', {})
    GAP, MARGIN = 12, 40
    rows = (len(pngs) + cols - 1) // cols
    ims = [fit_h(Image.open(p), CH) for p in pngs]
    slot = max(i.width for i in ims) if ims else CH
    sub = (f'identity {met.get("identity", float("nan")):.4f}　'
           f'worst_person_identity {met.get("worst_person_identity", float("nan")):.4f}　'
           f'binding {met.get("binding", float("nan")):.4f}　'
           f'worst_person_binding {met.get("worst_person_binding", float("nan")):.4f}　'
           f'pose {met.get("pose", float("nan")):.4f}　hands {met.get("hands", float("nan")):.4f}　'
           f'layout {met.get("layout", float("nan")):.4f}')
    width = MARGIN * 2 + cols * slot + (cols - 1) * GAP
    _tmp = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    width = max(width, MARGIN * 2 + int(_tmp.textlength(sub, font=font(19))))
    height = MARGIN * 2 + 84 + rows * (CH + 40)
    canvas = Image.new('RGB', (width, height), BG)
    dr = ImageDraw.Draw(canvas)
    dr.text((MARGIN, MARGIN), f'固定 ODE 验证 · {name}', font=font(32, True), fill=INK)
    dr.text((MARGIN, MARGIN + 44), sub, font=font(19), fill=MUT)
    dr.line([MARGIN, MARGIN + 76, width - MARGIN, MARGIN + 76], fill=LINE, width=2)
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        x0 = MARGIN + c * (slot + GAP) + (slot - im.width) // 2
        y0 = MARGIN + 92 + r * (CH + 40)
        canvas.paste(im, (x0, y0))
        dr.text((MARGIN + c * (slot + GAP) + 2, y0 + CH + 4),
                os.path.basename(pngs[i]).replace('.png', ''), font=font(15), fill=MUT)
    return canvas


def main():
    os.makedirs(os.path.join(OUT, 'panels'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'overview'), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'validation'), exist_ok=True)

    items = load_rollouts()
    print('rollouts:', len(items))

    stats = []
    for n, d, rj in items:
        cv = build_panel(n, d, rj)
        cv.save(os.path.join(OUT, 'panels', f'update-{n:03d}.jpg'), quality=92)
        allc = [c for g in rj['groups'] for c in g['candidates']]
        stats.append({
            'update': n,
            'pairs': [g['pair_id'] for g in rj['groups']],
            'n': len(allc),
            'identity': mean_of(allc, 'identity'),
            'binding': mean_of(allc, 'binding'),
            'hands': mean_of(allc, 'hands'),
            'pose': mean_of(allc, 'pose'),
            'layout': mean_of(allc, 'layout'),
            'spatial_face': mean_of(allc, 'spatial_face'),
            'spatial_hand': mean_of(allc, 'spatial_hand'),
        })
        if n % 10 == 0:
            print('panel', n)

    for pi in range(0, len(items), 12):
        page = items[pi:pi + 12]
        build_overview(page, page=pi // 12 + 1).save(
            os.path.join(OUT, 'overview', f'overview-{pi // 12 + 1:02d}.jpg'), quality=90)

    for v in ('ode-sft', 'ode-000025', 'ode-000050'):
        if os.path.isdir(os.path.join(SEG, v)):
            build_val(v).save(os.path.join(OUT, 'validation', f'{v}.jpg'), quality=92)

    json.dump(stats, open(os.path.join(OUT, 'stats.json'), 'w'), ensure_ascii=False, indent=1)
    print('done')


main()
