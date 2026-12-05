from pathlib import Path
import pickle
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from body import BodyModel
from common import SMPL_IDS, project

PICKLE = '/data/shangguanrz/models/two-man/benchmark_results/M2_MultiHMR_672/predictions.pkl'
MODEL = '/home/shangguanrz/project/pic-edit/add/tools/multi-hmr/models/smplx/SMPLX_NEUTRAL.npz'
SAMPLE = '809de42848f7edd5'


def main():
    with open(PICKLE, 'rb') as stream:
        entry = pickle.load(stream)[SAMPLE]
    human = entry['predictions'][0]
    model = BodyModel(MODEL)
    params = model.initial_parameters(human)
    with model.torch.no_grad():
        base_v, base_j = model.forward(params)
        columns = []
        for index in range(10):
            trial = dict(params)
            expression = np.zeros(10, np.float32)
            expression[index] = 1.
            trial['expression'] = expression
            vertices, _ = model.forward(trial)
            columns.append((vertices - base_v).detach().cpu().numpy().reshape(-1))
    base_v = base_v.detach().cpu().numpy()
    base_j = base_j.detach().cpu().numpy()
    matrix = np.stack(columns, axis=1)
    residual = (human['v3d'] - base_v).reshape(-1)
    coefficients, _, _, _ = np.linalg.lstsq(matrix, residual, rcond=None)
    params['expression'] = coefficients.astype(np.float32)
    with model.torch.no_grad():
        vertices, joints = model.forward(params)
    vertices = vertices.detach().cpu().numpy()
    joints = joints.detach().cpu().numpy()
    projected = project(joints, np.asarray(entry['K_orig']))
    print('coefficients', coefficients)
    print('base_mesh_max', float(np.abs(base_v - human['v3d']).max()))
    print('recovered_mesh_max', float(np.abs(vertices - human['v3d']).max()))
    print('recovered_joint_max', float(np.abs(joints - human['j3d']).max()))
    print('recovered_body12_joint_max', float(np.abs(joints[SMPL_IDS] - human['j3d'][SMPL_IDS]).max()))
    print('recovered_projection_max', float(np.abs(projected - human['j2d_orig']).max()))
    print('recovered_body12_projection_max', float(np.abs(projected[SMPL_IDS] - human['j2d_orig'][SMPL_IDS]).max()))


if __name__ == '__main__':
    main()
