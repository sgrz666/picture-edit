from pathlib import Path
import os
import pickle
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from common import SMPL_IDS

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'
PICKLE = '/data/shangguanrz/models/two-man/benchmark_results/M2_MultiHMR_672/predictions.pkl'
SAMPLE = '809de42848f7edd5'


def main():
    import torch
    sys.path.insert(0, CODE)
    os.chdir(CODE)
    import utils
    utils.SMPLX_DIR = str(Path(CODE) / 'models')
    utils.constants.SMPLX_DIR = str(Path(CODE) / 'models')
    from blocks.smpl_layer import SMPL_Layer
    with open(PICKLE, 'rb') as stream:
        entry = pickle.load(stream)[SAMPLE]
    human = entry['predictions'][0]
    layer = SMPL_Layer(type='smplx', gender='neutral', num_betas=10, kid=False,
                       person_center='head').cuda().eval()
    pose = torch.as_tensor(human['rotvec'], device='cuda')[None]
    shape = torch.as_tensor(human['shape'], device='cuda')[None]
    target = torch.as_tensor(human['v3d'], device='cuda')
    k = torch.as_tensor(np.asarray(entry['K_orig'], np.float32), device='cuda')[None]
    expression = torch.zeros((1, 10), device='cuda', requires_grad=True)
    optimizer = torch.optim.Adam([expression], lr=.03)
    transl = None
    for iteration in range(201):
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            if transl is None:
                with torch.no_grad():
                    initial = layer(pose, shape, None, None, torch.zeros((1, 3), device='cuda'),
                                    K=k, expression=expression)
                    transl = torch.as_tensor(human['transl_pelvis'], device='cuda') - initial['j3d'][0, 0]
            output = layer(pose, shape, None, None, transl[None], K=k, expression=expression)
            raw_loss = torch.mean((output['v3d'][0] - target) ** 2)
            loss = raw_loss * 1e6
        loss.backward()
        optimizer.step()
        if iteration % 25 == 0:
            with torch.no_grad():
                mesh_error = float(torch.max(torch.abs(output['v3d'][0] - target)))
                joint_error = float(torch.max(torch.abs(output['j3d'][0] - torch.as_tensor(human['j3d'], device='cuda'))))
                body12_error = float(torch.max(torch.abs(output['j3d'][0, SMPL_IDS] - torch.as_tensor(human['j3d'][SMPL_IDS], device='cuda'))))
            print(iteration, float(raw_loss.detach()), mesh_error, joint_error, body12_error,
                  expression.detach().cpu().numpy().tolist())
    print('final_projection_max', float(torch.max(torch.abs(
        output['j2d'][0] - torch.as_tensor(human['j2d_orig'], device='cuda')))))


if __name__ == '__main__':
    main()
