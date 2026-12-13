#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为每次 rollout 生成一张 review 拼图：4 张条件输入 + 2 组 × 8 张候选。"""
import json, os, glob, statistics as st
from PIL import Image, ImageDraw, ImageFont

EXP = '/data/shangguanrz/pic-edit-experiments/two/qwen21_hi4d_dual/native-v911-xiaohongshu-dual-sft-rl-20261208-v1'
OUT = os.path.join(EXP, 'review')

BG = (255, 255, 255)
INK = (26, 32, 38)
MUT = (110, 120, 130)
POS = (176, 48, 42)
NEG = (44, 62, 80)
LINE = (226, 230, 235)
F = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FB = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
ROLE = {'source': '源图', 'combined_pose': '合并骨架',
        'person_0_pose': '人0骨架', 'person_1_pose': '人1骨架'}


def font(sz, bold=False):
    for idx in (2, 0):
        try:
            return ImageFont.truetype(FB if bold else F, sz, index=idx)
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


def fmt(x, d=3):
    return '—' if x != x else f'{x:.{d}f}'


def build(seg, n, d, rj, CH=250, IH=118):
    groups = rj['groups']
    advs = rj['advantages']
    GAP, MARGIN = 12, 40

    rows = []
    for gi, g in enumerate(groups):
        cond = json.load(open(g['condition']['path']))
        ins, labels = [], []
        for item in cond['images']:
            p = item['file']['path']
            if not os.path.exists(p):
                continue
            ins.append(fit_h(Image.open(p), IH))
            labels.append(ROLE.get(item['role'], item['role']))
        cands = []
        for i in range(len(g['candidates'])):
            p = os.path.join(d, f'0{gi}-{i:02d}.png')
            if os.path.exists(p):
                cands.append(fit_h(Image.open(p), CH))
        rows.append((gi, g, advs[gi], ins, labels, cands))

    cslot = max((max(c.width for c in r[5]) for r in rows if r[5]), default=CH)
    islot = max(112, max((max(i.width for i in r[3]) for r in rows if r[3]), default=IH))
    grid_w = 8 * cslot + 7 * GAP
    ins_w = 4 * islot + 3 * GAP
    probe = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    hdr_w = MARGIN * 2 + max(
        probe.textlength(f'group 0　{r[1]["pair_id"]}', font=font(19, True)) + 40 for r in rows)
    met_w = MARGIN * 2 + max(
        probe.textlength(f'identity 0.000　binding 0.000　hands 0.000　pose 0.000　adv -1.00 ~ +1.00',
                         font=font(16)) for _ in rows)
    width = max(grid_w, ins_w, hdr_w, met_w) + MARGIN * 2
    blk_h = 52 + IH + 28 + CH + 26
    height = MARGIN * 2 + 74 + len(rows) * (blk_h + 26)

    canvas = Image.new('RGB', (width, height), BG)
    dr = ImageDraw.Draw(canvas)

    t = f'Update {n:03d} · {seg}'
    dr.text((MARGIN, MARGIN), t, font=font(30, True), fill=INK)
    tw = dr.textlength(t, font=font(30, True))
    tot = sum(len(r[5]) for r in rows)
    dr.text((MARGIN + tw + 16, MARGIN + 9),
            f'rollout-{n:06d} · {len(groups)} 组 × 8 张 = {tot} 张 · 上排条件输入，下排生成候选（红框 advantage>0）',
            font=font(18), fill=MUT)
    dr.line([MARGIN, MARGIN + 52, width - MARGIN, MARGIN + 52], fill=LINE, width=2)

    y = MARGIN + 70
    for gi, g, adv, ins, labels, cands in rows:
        cs = g['candidates']
        dr.text((MARGIN, y), f'group {gi}　{g["pair_id"]}', font=font(19, True), fill=INK)
        dr.text((MARGIN, y + 24),
                f'identity {fmt(mean_of(cs, "identity"))}　binding {fmt(mean_of(cs, "binding"))}　'
                f'hands {fmt(mean_of(cs, "hands"))}　pose {fmt(mean_of(cs, "pose"))}　'
                f'adv {min(adv):+.2f} ~ {max(adv):+.2f}',
                font=font(16), fill=MUT)
        iy = y + 52
        for j, im in enumerate(ins):
            x0 = MARGIN + j * (islot + GAP)
            x = x0 + (islot - im.width) // 2
            canvas.paste(im, (x, iy))
            lw = dr.textlength(labels[j], font=font(14))
            dr.text((x0 + (islot - lw) / 2, iy + IH + 5), labels[j], font=font(14), fill=MUT)
        cy = iy + IH + 28
        for i, im in enumerate(cands):
            x0 = MARGIN + i * (cslot + GAP)
            x = x0 + (cslot - im.width) // 2
            col = POS if adv[i] > 0 else NEG
            canvas.paste(framed(im, col), (x - 3, cy - 3))
            dr.text((x0 + 2, cy + CH + 4), f'#{i}  {adv[i]:+.2f}', font=font(16, True), fill=col)
        y += blk_h + 26
    return canvas


def main():
    total = 0
    for seg in ('segment-001', 'segment-002', 'segment-003'):
        sdir = os.path.join(EXP, 'rl-direct-v1', 'output', seg)
        if not os.path.isdir(sdir):
            continue
        for d in sorted(glob.glob(os.path.join(sdir, 'rollout-*'))):
            n = int(os.path.basename(d).split('-')[1])
            pngs = glob.glob(os.path.join(d, '*.png'))
            js = os.path.join(d, 'rollout.json')
            if not os.path.exists(js) or len(pngs) < 16:
                print('SKIP', seg, n, len(pngs))
                continue
            rj = json.load(open(js))
            cv = build(seg.split('-')[1], n, d, rj)
            out = os.path.join(OUT, f's{seg.split("-")[1]}-u{n:03d}.jpg')
            cv.save(out, quality=90)
            total += 1
            if total % 20 == 0:
                print('done', total)
    print('total', total)


main()
