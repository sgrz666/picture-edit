from PIL import Image, ImageDraw, ImageFont
import json

F = "C:/Windows/Fonts/msyh.ttc"
FB = "C:/Windows/Fonts/msyhbd.ttc"


def font(sz, bold=False):
    return ImageFont.truetype(FB if bold else F, sz)


d = json.load(open('rollout-000001.json'))
adv = d['advantages'][0]
g = d['groups'][0]
rewards = [c['reward'] for c in g['candidates']]

BG = (255, 255, 255)
INK = (26, 32, 38)
MUT = (110, 120, 130)
POS = (176, 48, 42)
NEG = (44, 62, 80)


def framed(im, color, bw=4):
    n = Image.new('RGB', (im.width + 2 * bw, im.height + 2 * bw), color)
    n.paste(im, (bw, bw))
    return n


def fig_inputs():
    items = [('source.jpg', '源图 image1', '两人自拍 360x480'),
             ('pose_combined.png', '共享姿态 image2', 'SDPose 双人骨架'),
             ('pose_p0.png', '人物0 姿态 image3', '左侧人物参考'),
             ('pose_p1.png', '人物1 姿态 image4', '右侧人物参考')]
    W, H, GAP, M, LBL = 384, 480, 16, 24, 58
    canvas = Image.new('RGB', (4 * W + 3 * GAP + 2 * M, H + LBL + 2 * M), BG)
    dr = ImageDraw.Draw(canvas)
    for i, (f, t1, t2) in enumerate(items):
        im = Image.open(f).convert('RGB')
        sc = min(W / im.width, H / im.height)
        im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
        x = M + i * (W + GAP)
        y = M
        canvas.paste(im, (x + (W - im.width) // 2, y + (H - im.height) // 2))
        dr.rectangle([x, y, x + W - 1, y + H - 1], outline=(210, 214, 220), width=2)
        dr.text((x, y + H + 8), t1, font=font(22, True), fill=INK)
        dr.text((x, y + H + 34), t2, font=font(17), fill=MUT)
    canvas.save('fig_inputs.png')


def fig_grid():
    W, H, GAP, M, LBL = 384, 480, 14, 22, 62
    canvas = Image.new('RGB', (4 * W + 3 * GAP + 2 * M, 2 * (H + LBL) + GAP + 2 * M), BG)
    dr = ImageDraw.Draw(canvas)
    for i in range(8):
        r, c = divmod(i, 4)
        x = M + c * (W + GAP)
        y = M + r * (H + LBL + GAP)
        im = Image.open('00-%02d.png' % i).convert('RGB').resize((W, H), Image.LANCZOS)
        col = POS if adv[i] > 0 else NEG
        canvas.paste(framed(im, col), (x, y))
        dr.text((x + 2, y + H + 8), '#%d  adv %+.3f' % (i, adv[i]), font=font(21, True), fill=col)
        sub = 'id %.2f / bind %.2f / hands %.2f / pose %.2f' % (
            rewards[i]['identity'], rewards[i]['binding'], rewards[i]['hands'], rewards[i]['pose'])
        dr.text((x + 2, y + H + 34), sub, font=font(15), fill=MUT)
    canvas.save('fig_grid.png')


def fig_pair():
    picks = [(6, '组内最优 #6'), (5, '组内最差 #5')]
    W, H, GAP, M, LBL = 460, 575, 40, 24, 72
    canvas = Image.new('RGB', (2 * W + GAP + 2 * M, H + LBL + 2 * M), BG)
    dr = ImageDraw.Draw(canvas)
    for i, (idx, title) in enumerate(picks):
        x = M + i * (W + GAP)
        y = M
        im = Image.open('00-%02d.png' % idx).convert('RGB').resize((W, H), Image.LANCZOS)
        col = POS if adv[idx] > 0 else NEG
        canvas.paste(framed(im, col), (x, y))
        dr.text((x, y + H + 10), '%s   adv %+.3f' % (title, adv[idx]), font=font(26, True), fill=col)
        dr.text((x, y + H + 44), 'identity %.3f   binding %.3f   pose %.3f' % (
            rewards[idx]['identity'], rewards[idx]['binding'], rewards[idx]['pose']), font=font(17), fill=MUT)
    canvas.save('fig_pair.png')


fig_inputs()
fig_grid()
fig_pair()
print('ok')
