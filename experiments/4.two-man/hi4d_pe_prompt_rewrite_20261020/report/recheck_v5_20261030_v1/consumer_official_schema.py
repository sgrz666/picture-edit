import json
from pathlib import Path
import numpy as np

root = Path('/home/shangguanrz/project/pic-edit')
base = root / 'datasets/Hi4D_pilot_v1/raw/pair12/highfive12'
for path in (base/'cameras/rgb_cameras.npz', base/'smpl/000082.npz'):
    with np.load(path, allow_pickle=False) as data:
        print(path, {key: {'shape': list(data[key].shape), 'dtype': str(data[key].dtype)} for key in data.files})
        if 'ids' in data.files: print('ids', data['ids'].tolist())
