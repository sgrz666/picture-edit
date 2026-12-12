# -*- coding: utf-8 -*-
"""小红书配对规模全量审计（只读）。

遍历 /data/shangguanrz/xiaohongshu/ 下所有配对来源，按
单人SFT / 单人RL / 双人SFT / 双人RL 四个维度归类，统计：
  - 配对数：pair_* / vpair_* 子目录计数
  - 唯一图：维度内按图片文件名去重
  - 来源笔记/视频：从目录名提取 8 位 note id 去重

注意口径：
  1. RL 目录是对应 SFT 的超集（全量并集），二者行数不可相加当作唯一配对。
  2. 原始目录跨 author / 版本存在重复配对，配对计数非去重并集。
  3. pic-v6 / pic-v7 按 note 目录组织（无 pair_* 子目录），单独统计。

运行（远端，只读）：
  /home/shangguanrz/miniconda3/envs/deepgen/bin/python scripts/audit/audit_xhs_pair_scale.py
"""
import re
from pathlib import Path

B = Path('/data/shangguanrz/xiaohongshu')
NOTE_RE = re.compile(r'(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])')
IMG_EXT = {'.jpg', '.jpeg', '.png'}

groups = {'single_sft': [], 'single_rl': [], 'two_sft': [], 'two_rl': []}


def add(dim, sd, label, path):
    p = Path(path)
    if p.exists():
        groups[f'{dim}_{sd}'].append((label, p))


for a in sorted((B / 'author').iterdir(), key=lambda x: x.name):
    if not a.is_dir():
        continue
    for g, dim in [('one', 'single'), ('two', 'two')]:
        for st, sd in [('sft', 'sft'), ('rl', 'rl')]:
            add(dim, sd, f'{a.name}/{g}/{st}', a / g / 'pairs-final' / st)

add('single', 'sft', 'pic-v4/one/sft', B / 'raw-picures/pic-v4/one/pairs-final/sft')
add('single', 'rl', 'pic-v4/one/rl', B / 'raw-picures/pic-v4/one/pairs-final/rl')
add('single', 'sft', 'pic-v5/one/sft', B / 'raw-picures/pic-v5/one/pairs-final/sft')
add('single', 'rl', 'pic-v5/one/rl', B / 'raw-picures/pic-v5/one/pairs-final/rl')
add('two', 'sft', 'pic-v5/two/sft', B / 'raw-picures/pic-v5/two/pairs-final/sft')
add('two', 'rl', 'pic-v5/two/rl', B / 'raw-picures/pic-v5/two/pairs-final/rl')

add('single', 'sft', 'vedios-v1/sft', B / 'raw-vedio/vedios-v1/pairs-final/sft')
add('single', 'rl', 'vedios-v1/rl', B / 'raw-vedio/vedios-v1/pairs-final/rl')
add('single', 'sft', 'vedios-v2/one/sft', B / 'raw-vedio/vedios-v2/one/choose/sft/video_pairs')
add('single', 'rl', 'vedios-v2/one/rl', B / 'raw-vedio/vedios-v2/one/choose/rl/video_pairs')

add('two', 'sft', 'two-man-data/pairs', B / 'two-man-data/pairs/pairs')
add('two', 'sft', 'two-man-data/vedios', B / 'two-man-data/vedios/vedios-pairs')


def stat_dir(d):
    pairs = [p for p in d.iterdir() if p.is_dir() and re.match(r'v?pair_', p.name)]
    notes, imgs = set(), set()
    for p in pairs:
        notes.update(NOTE_RE.findall(p.name))
        for f in p.iterdir():
            if f.is_file() and f.suffix.lower() in IMG_EXT:
                imgs.add(f.name)
    return len(pairs), notes, imgs


summary = {}
for gname, items in groups.items():
    tot_p, all_notes, all_imgs = 0, set(), set()
    rows = []
    for label, d in items:
        p, notes, imgs = stat_dir(d)
        tot_p += p
        all_notes |= notes
        all_imgs |= imgs
        rows.append((label, p, len(notes), len(imgs)))
    summary[gname] = (tot_p, len(all_notes), len(all_imgs), rows)

extra = {}
for label, path in [
    ('oneman/pairs-final', B / 'oneman/pairs-final'),
    ('two-man-data/raw1/pairs(疑似与pairs重复)', B / 'two-man-data/raw1/pairs'),
    ('pic-v6/pairs(已并入two-rl)', B / 'raw-picures/pic-v6/pairs'),
    ('pic-v7/pairs(用户不处理)', B / 'raw-picures/pic-v7/pairs'),
]:
    p = Path(path)
    if not p.exists():
        continue
    if label.startswith('pic-v'):
        notes = {x.name for x in p.iterdir() if x.is_dir()}
        imgs = {f.name for f in p.rglob('*') if f.is_file() and f.suffix.lower() in IMG_EXT}
        extra[label] = (0, len(notes), len(imgs))
    else:
        pp, nn, ii = stat_dir(p)
        extra[label] = (pp, len(nn), len(ii))

print('=== 按维度归类（配对数=原始目录数；唯一图/来源笔记=维度内去重）===')
print(f"{'维度':<12}{'配对数':>8}{'唯一图':>9}{'来源笔记/视频':>14}")
name_map = {'single_sft': '单人SFT', 'single_rl': '单人RL', 'two_sft': '双人SFT', 'two_rl': '双人RL'}
gt = gi = gn = 0
for k in ['single_sft', 'single_rl', 'two_sft', 'two_rl']:
    p, n, i, _ = summary[k]
    gt += p
    gn += n
    gi += i
    print(f'{name_map[k]:<12}{p:>8}{i:>9}{n:>14}')
print(f"{'合计':<12}{gt:>8}{gi:>9}{gn:>14}")

print()
print('=== 逐来源明细 ===')
for k in ['single_sft', 'single_rl', 'two_sft', 'two_rl']:
    print(f'-- {name_map[k]} --')
    for label, p, n, i in summary[k][3]:
        print(f'  {label:<45} pairs={p:<6} notes={n:<5} imgs={i}')

print()
print('=== 独立来源 ===')
for label, (p, n, i) in extra.items():
    print(f'  {label:<45} pairs={p:<6} notes={n:<5} imgs={i}')
