from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
from common import SMPL_IDS, finite, project

SIZES = {'global_orient': 3, 'body_pose': 63, 'left_hand_pose': 45,
         'right_hand_pose': 45, 'jaw_pose': 3, 'expression': 10,
         'betas': 10, 'transl': 3}


def decode_full53(rotvec, shape):
    rotvec = finite(rotvec, (53, 3)).astype(np.float32)
    shape = finite(shape, (10,)).astype(np.float32)
    return {'global_orient': rotvec[0].copy(),
            'body_pose': rotvec[1:22].reshape(-1).copy(),
            'left_hand_pose': rotvec[22:37].reshape(-1).copy(),
            'right_hand_pose': rotvec[37:52].reshape(-1).copy(),
            'jaw_pose': rotvec[52].copy(), 'betas': shape.copy(),
            'expression': np.zeros(10, np.float32)}


def standard_translation(pelvis_cam, rest_pelvis):
    pelvis_cam = finite(pelvis_cam, (3,))
    rest_pelvis = finite(rest_pelvis, (3,))
    return (pelvis_cam - rest_pelvis).astype(np.float32)


def apply_frozen_delta(initial, delta, trainable_mask):
    initial, delta = np.asarray(initial), np.asarray(delta)
    mask = np.asarray(trainable_mask, bool)
    if initial.shape != delta.shape or initial.shape != mask.shape:
        raise ValueError('Initial, delta and trainable mask shapes must match')
    return initial + delta * mask


def original_model_camera(k_original, original_size, image_size=672):
    k_original = finite(k_original, (3, 3)).astype(np.float32)
    width, height = finite(original_size, (2,))
    if min(width, height, image_size) <= 0:
        raise ValueError('Invalid original or model image size')
    scale = image_size / max(width, height)
    resized_w, resized_h = round(width * scale), round(height * scale)
    offset = np.array([(image_size - resized_w) / 2., (image_size - resized_h) / 2.], np.float32)
    transformed = k_original.copy()
    transformed[0, 0] *= scale; transformed[1, 1] *= scale
    transformed[0, 2] = transformed[0, 2] * scale + offset[0]
    transformed[1, 2] = transformed[1, 2] * scale + offset[1]
    return transformed, float(scale), offset


class BodyModel:
    def __init__(self, model_path, device='cuda:0'):
        import torch
        import smplx
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for refinement')
        self.torch = torch
        self.device = device
        self.layer = smplx.SMPLX(str(model_path), use_pca=False, flat_hand_mean=True,
            use_face_contour=False, num_betas=10, num_expression_coeffs=10).to(device).eval()
        self.faces = np.asarray(self.layer.faces, dtype=np.int32)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError('SMPL-X triangle topology is invalid')

    def tensors(self, params):
        torch = self.torch
        kwargs = {}
        for key, size in SIZES.items():
            value = params[key]
            if torch.is_tensor(value):
                kwargs[key] = value.to(device=self.device, dtype=torch.float32).reshape(1, size)
            else:
                kwargs[key] = torch.as_tensor(np.asarray(value, np.float32).reshape(1, size), device=self.device)
        return kwargs

    def forward(self, params):
        kwargs = self.tensors(params)
        kwargs['leye_pose'] = self.torch.zeros((1, 3), device=self.device)
        kwargs['reye_pose'] = self.torch.zeros((1, 3), device=self.device)
        output = self.layer(**kwargs)
        if output.vertices.shape != (1, 10475, 3) or output.joints.shape[1] != 127:
            raise ValueError('Unexpected SMPL-X output shape')
        if not self.torch.isfinite(output.vertices).all() or not self.torch.isfinite(output.joints).all():
            raise ValueError('SMPL-X produced non-finite geometry')
        return output.vertices[0], output.joints[0]

    def initial_parameters(self, human, expression=None):
        params = decode_full53(human['rotvec'], human['shape'])
        if expression is not None:
            params['expression'] = finite(expression, (10,)).astype(np.float32)
        params['transl'] = np.zeros(3, np.float32)
        tensors = self.tensors(params)
        with self.torch.no_grad():
            _, joints = self.forward(tensors)
        rest_pelvis = joints[0].detach().cpu().numpy()
        params['transl'] = standard_translation(human['transl_pelvis'], rest_pelvis)
        return params

    def verify_initial(self, human, params, k):
        with self.torch.no_grad():
            vertices, joints = self.forward(params)
        vertices = vertices.detach().cpu().numpy()
        joints = joints.detach().cpu().numpy()
        mesh_error = float(np.max(np.abs(vertices - finite(human['v3d'], (10475, 3)))))
        joint_error = float(np.max(np.abs(joints - finite(human['j3d'], (127, 3)))))
        projection_error = float(np.max(np.abs(project(joints, k) - finite(human['j2d_orig'], (127, 2)))))
        if max(mesh_error, joint_error) >= 1e-4 or projection_error >= .25:
            raise ValueError(f'MultiHMR reconstruction mismatch: mesh={mesh_error}, joints={joint_error}, projection={projection_error}')
        return {'mesh_max_error_m': mesh_error, 'joint_max_error_m': joint_error,
                'projection_max_error_px': projection_error,
                'expression_source': 'zeros_because_frozen_pkl_has_no_expression'}


class InputReconstructor:
    """Recover parameters through the original autocast MultiHMR numerical path."""
    def __init__(self, code_root, device='cuda:0', person_center='head'):
        import torch
        code_root = Path(code_root)
        layer_path = code_root / 'blocks/smpl_layer.py'
        if not layer_path.is_file():
            raise FileNotFoundError(layer_path)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for original MultiHMR reconstruction')
        sys.path.insert(0, str(code_root))
        import utils
        utils.SMPLX_DIR = str(code_root / 'models')
        utils.constants.SMPLX_DIR = str(code_root / 'models')
        from blocks.smpl_layer import SMPL_Layer
        self.torch = torch
        self.device = device
        self.layer = SMPL_Layer(type='smplx', gender='neutral', num_betas=10,
                                kid=False, person_center=person_center).to(device).eval()
        self.faces = np.asarray(self.layer.bm_x.faces, dtype=np.int32)

    def reconstruct(self, human, k_original, original_size, image_size=672, steps=0,
                    enforce_gates=True, body12_joint_tolerance_m=1.1e-3,
                    body12_projection_tolerance_px=1.1):
        torch = self.torch
        if steps < 0 or min(body12_joint_tolerance_m, body12_projection_tolerance_px) <= 0:
            raise ValueError('Invalid expression recovery tolerance or iteration count')
        k_model, scale, offset = original_model_camera(k_original, original_size, image_size)
        pose = torch.as_tensor(finite(human['rotvec'], (53, 3)), dtype=torch.float32,
                               device=self.device)[None]
        shape = torch.as_tensor(finite(human['shape'], (10,)), dtype=torch.float32,
                                device=self.device)[None]
        target_vertices = torch.as_tensor(finite(human['v3d'], (10475, 3)), dtype=torch.float32,
                                          device=self.device)
        k = torch.as_tensor(k_model, dtype=torch.float32, device=self.device)[None]
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=True):
            zero = torch.zeros((1, 10), device=self.device)
            initial = self.layer(pose, shape, None, None, torch.zeros((1, 3), device=self.device),
                                 K=k, expression=zero)
            transl = (torch.as_tensor(finite(human['transl_pelvis'], (3,)), dtype=torch.float32,
                                      device=self.device) - initial['j3d'][0, 0])
            base = self.layer(pose, shape, None, None, transl[None], K=k,
                              expression=zero)['v3d'][0].cpu().numpy()
            columns = []
            for index in range(10):
                basis = torch.zeros((1, 10), device=self.device)
                basis[0, index] = 1.
                forward = self.layer(pose, shape, None, None, transl[None], K=k,
                                     expression=basis)['v3d'][0].cpu().numpy()
                columns.append((forward - base).reshape(-1))
            matrix = np.stack(columns, axis=1).astype(np.float64)
            residual = (target_vertices.cpu().numpy() - base).reshape(-1).astype(np.float64)
            regularization = np.eye(10, dtype=np.float64) * .05
            coefficients = np.linalg.lstsq(np.concatenate([matrix, regularization]),
                                           np.concatenate([residual, np.zeros(10)]), rcond=None)[0]
            expression = torch.as_tensor(coefficients, dtype=torch.float32, device=self.device)[None].clone()
        if steps:
            expression.requires_grad_(True)
            optimizer = torch.optim.Adam([expression], lr=.03)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', enabled=True):
                    output = self.layer(pose, shape, None, None, transl[None], K=k, expression=expression)
                    raw_loss = torch.mean((output['v3d'][0] - target_vertices) ** 2)
                    loss = raw_loss * 1e6
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite expression recovery loss')
                loss.backward()
                optimizer.step()
        expression = expression.detach().clone()
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=True):
            output = self.layer(pose, shape, None, None, transl[None], K=k, expression=expression)
        vertices = output['v3d'][0].detach().cpu().numpy()
        joints = output['j3d'][0].detach().cpu().numpy()
        projected = (output['j2d'][0].detach().cpu().numpy() - offset) / scale
        expected_joints = finite(human['j3d'], (127, 3))
        expected_projection = finite(human['j2d_orig'], (127, 2))
        metrics = {
            'mesh_max_error_m': float(np.abs(vertices - human['v3d']).max()),
            'joint_max_error_m': float(np.abs(joints - expected_joints).max()),
            'body12_joint_max_error_m': float(np.abs(joints[SMPL_IDS] - expected_joints[SMPL_IDS]).max()),
            'projection_max_error_px': float(np.abs(projected - expected_projection).max()),
            'body12_projection_max_error_px': float(np.abs(
                projected[SMPL_IDS] - expected_projection[SMPL_IDS]).max()),
            'expression_recovery_steps': int(steps),
            'expression_recovery_method': 'least_squares_expression_with_optional_adam',
            'expression_source': 'recovered_from_frozen_v3d_with_original_multihmr_autocast_layer',
            'input_precision_gate': 'calibrated_body12; full_3d_and_projection_residual_recorded',
            'body12_joint_tolerance_m': float(body12_joint_tolerance_m),
            'body12_projection_tolerance_px': float(body12_projection_tolerance_px),
        }
        if enforce_gates and (metrics['body12_joint_max_error_m'] >= body12_joint_tolerance_m or
                              metrics['body12_projection_max_error_px'] >= body12_projection_tolerance_px):
            raise ValueError(f'Original MultiHMR input reconstruction failed: {metrics}')
        return {'expression': expression.detach().cpu().numpy()[0].astype(np.float32),
                'transl': transl.detach().cpu().numpy().astype(np.float32),
                'vertices': vertices, 'joints': joints, 'j2d_orig': projected,
                'joint_projection_errors': np.abs(projected - expected_projection),
                'joint_3d_errors': np.abs(joints - expected_joints), **metrics}
