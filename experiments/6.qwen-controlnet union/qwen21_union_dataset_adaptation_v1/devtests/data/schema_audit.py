import numpy as np,json
from pathlib import Path
p=Path('/home/shangguanrz/project/pic-edit')
a=np.load(p/'datasets/iPER/iper_sampled_6src64tgt/001_1/keypoints/target/target_f000050.npz')
print('iPER', {k:(str(a[k].shape),str(a[k])[:70]) for k in a.files})
a=json.load(open(p/'datasets/TikTokDataset/TikTok_v3/dwpose_v1/00001/dwpose_json/0004.json'))
print('TikTok', {k:(str(type(v)),str(v)[:80]) for k,v in a.items()})
a=np.load(p/'datasets/Hi4D_pilot_v1/final_assets_v4_2/targets/pair01/hug01/cam4/000048/dwpose_A.npz')
print('Hi4D', {k:(str(a[k].shape),str(a[k])[:70]) for k in a.files})