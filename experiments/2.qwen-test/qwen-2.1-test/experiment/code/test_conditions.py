#!/usr/bin/env python3
"""Validate hi4d_conditions against the injector contract and eyeball the derived maps."""
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, '/home/shangguanrz/project/pic-edit/experiments/qwen-2.1-test/experiment/code')
import hi4d_conditions as hc   # noqa: E402

PAIR, ACTION, FRAME, CAM = 'pair00', 'hug00', 108, 4
S = 512

batch = hc.build_sample(PAIR, ACTION, FRAME, CAM, resolution=S)
print('=== 契约校验 ===')
problems = hc.validate(batch, resolution=S)
if problems:
    for p in problems:
        print('  [X]', p)
else:
    print('  全部通过')

print()
print('=== 各张量形状/范围 ===')
for k in sorted(batch):
    if k.startswith('_'):
        continue
    v = batch[k]
    if torch.is_tensor(v):
        print('  %-22s %-22s min=%9.4f max=%9.4f' % (k, tuple(v.shape), float(v.min()), float(v.max())))

print()
print('=== 关键数值 ===')
print('  relative_geometry :', np.round(batch['relative_geometry'][0].numpy(), 4).tolist())
print('  smplx_global_a[:12]:', np.round(batch['smplx_global_a'][0][:12].numpy(), 4).tolist())
print('  contact_raster 非零占比 per ch:',
      round(float((batch['contact_raster'][0, 0] > 0).float().mean()), 5),
      round(float((batch['contact_raster'][0, 1] > 0).float().mean()), 5))
kp, conf = batch['_debug']['kps_a']
print('  BODY_25 置信度>0.15 的点数:', int((conf > 0.15).sum()), '/25')
print('  Nose(0) 归一化坐标:', np.round(kp[0], 4).tolist(),
      ' Neck(1):', np.round(kp[1], 4).tolist())
print('  LShoulder(5):', np.round(kp[5], 4).tolist(), ' RShoulder(2):', np.round(kp[2], 4).tolist())
print('  LHip(12):', np.round(kp[12], 4).tolist(), ' LAnkle(14):', np.round(kp[14], 4).tolist())

# ---- 可视化：normal / 热力图 / 部位图 / 掩码 ----
def to_img(t):
    a = t[0].numpy()
    if a.shape[0] == 3:
        return Image.fromarray(((a.transpose(1, 2, 0) * 0.5 + 0.5) * 255).clip(0, 255).astype('uint8'))
    if a.shape[0] == 1:
        return Image.fromarray((a[0] * 255).clip(0, 255).astype('uint8')).convert('RGB')
    return None

panels = []
panels.append(('A normal', to_img(batch['normal_a'])))
panels.append(('B normal', to_img(batch['normal_b'])))
panels.append(('A mask', to_img(batch['human_mask_a'])))
panels.append(('A depth', to_img(batch['depth_a'])))
hm = batch['pose_heatmap_a'][0].numpy()
hm_img = Image.fromarray((np.clip(hm.max(axis=0), 0, 1) * 255).astype('uint8')).convert('RGB')
panels.append(('A heatmap', hm_img))
pm = batch['part_onehot_a'][0].numpy().argmax(axis=0)
pm[(batch['part_onehot_a'][0].numpy().sum(axis=0)) == 0] = 255
pm_img = Image.fromarray((pm / 14.0 * 255).astype('uint8')).convert('RGB')
panels.append(('A parts', pm_img))
ct = batch['contact_raster'][0].numpy()
ct_img = Image.fromarray((np.clip(ct.max(axis=0), 0, 1) * 255).astype('uint8')).convert('RGB')
panels.append(('contact', ct_img))

# 骨架叠加（验证 BODY_25 映射）
sk = Image.fromarray(np.zeros((S, S, 3), dtype='uint8'))
dr = ImageDraw.Draw(sk)
BONES = [(0,1),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7),(1,8),(8,9),(9,10),(10,11),
         (8,12),(12,13),(13,14),(0,15),(15,17),(0,16),(16,18),
         (11,24),(11,22),(22,23),(14,21),(14,19),(19,20)]
for i, j in BONES:
    if conf[i] > 0.15 and conf[j] > 0.15:
        dr.line([tuple(kp[i] * S), tuple(kp[j] * S)], fill=(0, 200, 255), width=3)
for i in range(25):
    if conf[i] > 0.15:
        x, y = kp[i] * S
        dr.ellipse([x-4, y-4, x+4, y+4], fill=(255, 80, 80))
panels.append(('BONE25 overlay', sk))

W = 300
sheets = []
for name, im in panels:
    if im is None:
        continue
    im = im.resize((W, W))
    canvas = Image.new('RGB', (W, W + 22), (20, 20, 20))
    canvas.paste(im, (0, 22))
    ImageDraw.Draw(canvas).text((4, 5), name, fill=(240, 240, 240))
    sheets.append(canvas)

cols = 4
rows = (len(sheets) + cols - 1) // cols
out = Image.new('RGB', (cols * W, rows * (W + 22)), (20, 20, 20))
for i, s in enumerate(sheets):
    out.paste(s, ((i % cols) * W, (i // cols) * (W + 22)))
out.save('/home/shangguanrz/project/pic-edit/experiments/qwen-2.1-test/experiment/code/_condition_check.png')
print()
print('wrote _condition_check.png', out.size)
