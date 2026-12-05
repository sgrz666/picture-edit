from pathlib import Path
import os
import pickle
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from body import BodyModel
from common import SMPL_IDS, project

CODE = '/data/shangguanrz/models/two-man/M2_MultiHMR/code'
CHECKPOINT = '/data/shangguanrz/models/two-man/M2_MultiHMR/checkpoints/multiHMR_672_L.pt'
PICKLE = '/data/shangguanrz/models/two-man/benchmark_results/M2_MultiHMR_672/predictions.pkl'
SAMPLE = '809de42848f7edd5'


def main():
    import torch
    sys.path.insert(0, CODE)
    os.chdir(CODE)
    import utils
    utils.SMPLX_DIR = str(Path(CODE) / 'models')
    utils.MEAN_PARAMS = str(Path(CODE) / 'models/smpl_mean_params.npz')
    from model import Model
    from PIL import Image, ImageOps
    with open(PICKLE, 'rb') as stream:
        saved = pickle.load(stream)[SAMPLE]
    ckpt = torch.load(CHECKPOINT, map_location='cuda', weights_only=False)
    args = ckpt['args']
    kwargs = {key: getattr(args, key) for key in vars(args) if key not in ('model_name', 'device')}
    kwargs.update(type=args.train_return_type, img_size=args.img_size[0])
    model = Model(**kwargs).to('cuda')
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.eval()
    size = args.img_size[0]
    image = saved['image_path']
    width, height = saved['orig_size']
    scale = size / max(width, height)
    resized_w, resized_h = round(width * scale), round(height * scale)
    offset_x, offset_y = (size - resized_w) / 2., (size - resized_h) / 2.
    k_original = np.asarray(saved['K_orig'], np.float32)
    k_model = k_original.copy()
    k_model[0, 0] *= scale; k_model[1, 1] *= scale
    k_model[0, 2] = k_model[0, 2] * scale + offset_x
    k_model[1, 2] = k_model[1, 2] * scale + offset_y
    with Image.open(image) as source:
        resized = ImageOps.contain(source.convert('RGB'), (size, size))
        padded = ImageOps.pad(resized, size=(size, size))
    tensor = torch.from_numpy(utils.normalize_rgb(np.asarray(padded))).unsqueeze(0).cuda()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        humans = model(tensor, is_training=False, nms_kernel_size=1, det_thresh=.25,
                       K=torch.from_numpy(k_model)[None].cuda())
    candidate = saved['predictions'][0]
    human = min(humans, key=lambda item: float(np.abs(item['rotvec'].cpu().numpy() - candidate['rotvec']).max()))
    expression = human['expression'].detach().cpu().numpy()
    print('saved_dtypes', {key: np.asarray(candidate[key]).dtype for key in ('v3d', 'j3d', 'j2d_orig', 'rotvec', 'shape')})
    print('fresh_dtypes', {key: human[key].dtype for key in ('v3d', 'j3d', 'j2d', 'rotvec', 'shape', 'expression')})
    print('expression', expression)
    for key in ('rotvec', 'shape', 'v3d', 'j3d'):
        fresh = human[key].detach().cpu().numpy()
        print('fresh_minus_saved', key, float(np.abs(fresh - candidate[key]).max()))
    body = BodyModel('/home/shangguanrz/project/pic-edit/add/tools/multi-hmr/models/smplx/SMPLX_NEUTRAL.npz')
    params = body.initial_parameters(candidate)
    params['expression'] = expression
    with torch.no_grad():
        vertices, joints = body.forward(params)
    vertices = vertices.detach().cpu().numpy(); joints = joints.detach().cpu().numpy()
    projected = project(joints, k_original)
    print('with_actual_expression_mesh_max', float(np.abs(vertices - candidate['v3d']).max()))
    print('with_actual_expression_joint_max', float(np.abs(joints - candidate['j3d']).max()))
    print('with_actual_expression_body12_joint_max', float(np.abs(joints[SMPL_IDS] - candidate['j3d'][SMPL_IDS]).max()))
    print('with_actual_expression_projection_max', float(np.abs(projected - candidate['j2d_orig']).max()))


if __name__ == '__main__':
    main()
