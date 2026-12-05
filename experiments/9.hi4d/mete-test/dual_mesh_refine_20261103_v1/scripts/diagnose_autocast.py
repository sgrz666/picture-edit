from pathlib import Path
import os
import pickle
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from body import BodyModel
from common import SMPL_IDS

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'
PICKLE = '/data/shangguanrz/models/two-man/benchmark_results/M2_MultiHMR_672/predictions.pkl'
MODEL = '/home/shangguanrz/project/pic-edit/add/tools/multi-hmr/models/smplx/SMPLX_NEUTRAL.npz'
SAMPLE = '809de42848f7edd5'
EXPRESSION = np.array([.26367188, .11773682, -.23522949, .44750977, -.00207901,
                       .1920166, -.07489014, -.00657272, -.20397949, -.078125], np.float32)


def metrics(vertices, joints, human):
    vertices = vertices.detach().cpu().numpy(); joints = joints.detach().cpu().numpy()
    return {'mesh': float(np.abs(vertices - human['v3d']).max()),
            'joints': float(np.abs(joints - human['j3d']).max()),
            'body12': float(np.abs(joints[SMPL_IDS] - human['j3d'][SMPL_IDS]).max())}


def main():
    import torch
    with open(PICKLE, 'rb') as stream:
        entry = pickle.load(stream)[SAMPLE]
    human = entry['predictions'][0]
    body = BodyModel(MODEL)
    params = body.initial_parameters(human)
    params['expression'] = EXPRESSION
    for autocast in (False, True):
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=autocast):
            vertices, joints = body.forward(params)
        print('standard', autocast, metrics(vertices, joints, human))
    sys.path.insert(0, CODE)
    os.chdir(CODE)
    import utils
    utils.SMPLX_DIR = str(Path(CODE) / 'models')
    utils.constants.SMPLX_DIR = str(Path(CODE) / 'models')
    from blocks.smpl_layer import SMPL_Layer
    layer = SMPL_Layer(type='smplx', gender='neutral', num_betas=10, kid=False,
                       person_center='head').cuda().eval()
    pose = torch.as_tensor(human['rotvec'], device='cuda')[None]
    shape = torch.as_tensor(human['shape'], device='cuda')[None]
    expression = torch.as_tensor(EXPRESSION, device='cuda')[None]
    size = 672
    width, height = entry['orig_size']
    scale = size / max(width, height)
    resized_w, resized_h = round(width * scale), round(height * scale)
    offset_x, offset_y = (size - resized_w) / 2., (size - resized_h) / 2.
    k_original = np.asarray(entry['K_orig'], np.float32)
    k_model = k_original.copy()
    k_model[0, 0] *= scale; k_model[1, 1] *= scale
    k_model[0, 2] = k_model[0, 2] * scale + offset_x
    k_model[1, 2] = k_model[1, 2] * scale + offset_y
    k = torch.as_tensor(k_model, device='cuda')[None]
    for autocast in (False, True):
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=autocast):
            initial = layer(pose, shape, None, None, torch.zeros((1, 3), device='cuda'), K=k,
                            expression=expression)
            transl = torch.as_tensor(human['transl_pelvis'], device='cuda') - initial['j3d'][0, 0]
            output = layer(pose, shape, None, None, transl[None], K=k, expression=expression)
        projected_original = (output['j2d'][0].detach().cpu().numpy() - [offset_x, offset_y]) / scale
        print('original_layer', autocast, metrics(output['v3d'][0], output['j3d'][0], human))
        print('original_layer_projection', autocast,
              float(np.abs(projected_original - human['j2d_orig']).max()),
              'body12', float(np.abs(projected_original[SMPL_IDS] - human['j2d_orig'][SMPL_IDS]).max()))


if __name__ == '__main__':
    main()
