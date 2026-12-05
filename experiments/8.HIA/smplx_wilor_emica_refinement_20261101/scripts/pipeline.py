import os
import sys
import time
import inspect
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

# Polyfill for Python 3.12 & NumPy 2.x
if not hasattr(inspect, 'getargspec'):
    inspect.getargspec = inspect.getfullargspec

import numpy as np
for attr, t in [
    ('bool', bool), ('int', int), ('float', float), ('complex', complex),
    ('object', object), ('str', str), ('unicode', str)
]:
    if not hasattr(np, attr):
        setattr(np, attr, t)

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.spatial.transform import Rotation as R
import trimesh
import nvdiffrast.torch as dr

REPO_ROOT = "/home/shangguanrz/project/pic-edit"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

W_CODE = Path("/data/shangguanrz/models/single/wilor/code")
if str(W_CODE) not in sys.path:
    sys.path.insert(0, str(W_CODE))

EMICA_CODE = Path("/data/shangguanrz/models/single/emica/code")
if str(EMICA_CODE) not in sys.path:
    sys.path.insert(0, str(EMICA_CODE))

import smplx
from ultralytics import YOLO
from wilor.configs import get_config
from wilor.models import WiLoR
from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.utils import recursive_to
from inferno.models.ResNet import ResNet, Bottleneck
from src.pose_edit.geometry import smplx137_to_dwpose134, render_poseguide

SMPLX_137_MAPPING = [
    0, 1, 2, 4, 5, 7, 8, 12, 16, 17, 18, 19, 20, 21, 60, 61, 62, 63, 64, 65, 59, 58, 57, 56, 55, 37, 38, 39, 66,
    25, 26, 27, 67, 28, 29, 30, 68, 34, 35, 36, 69, 31, 32, 33, 70, 52, 53, 54, 71, 40, 41, 42, 72, 43, 44, 45,
    73, 49, 50, 51, 74, 46, 47, 48, 75, 22, 15, 56, 57, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
    90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135,
    136, 137, 138, 139, 140, 141, 142, 143
]

class FastResnetEncoder(nn.Module):
    """Custom ResNet encoder that avoids downloading torchvision weights."""
    def __init__(self, outsize: int):
        super().__init__()
        self.encoder = ResNet(Bottleneck, [3, 4, 6, 3])
        self.layers = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, outsize)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        return self.layers(feat)

class UnifiedSMPLXRefiner:
    def __init__(self, device: str = 'cuda:0'):
        self.device = torch.device(device)
        print(f"[Init] Initializing UnifiedSMPLXRefiner on {self.device}...")

        # 1. Load SMPL-X neutral body model
        self.human_model_path = Path("/home/shangguanrz/project/pic-edit/add/tools/SMPLest-X/human_models/human_model_files")
        layer_arg = {
            'create_global_orient': False, 'create_body_pose': False,
            'create_left_hand_pose': False, 'create_right_hand_pose': False,
            'create_jaw_pose': False, 'create_leye_pose': False, 'create_reye_pose': False,
            'create_betas': False, 'create_expression': False, 'create_transl': False
        }
        self.smplx = smplx.create(
            str(self.human_model_path), 'smplx', gender='NEUTRAL',
            use_pca=False, use_face_contour=True, **layer_arg
        ).to(self.device).eval()

        # Load SMPL-X faces and vertex index mappings
        smplx_npz = np.load(self.human_model_path / "smplx/SMPLX_NEUTRAL.npz")
        self.faces = torch.from_numpy(smplx_npz['f'].astype(np.int32)).to(self.device)
        self.flame_smplx_idx = np.load(self.human_model_path / "smplx/SMPL-X__FLAME_vertex_ids.npy")
        import pickle
        with open(self.human_model_path / "smplx/MANO_SMPLX_vertex_ids.pkl", "rb") as f:
            mano_map = pickle.load(f, encoding="latin1")
        self.r_hand_idx = mano_map['right_hand']
        self.l_hand_idx = mano_map['left_hand']

        # 2. Load WiLoR & YOLO Hand Detector
        print("[Init] Loading WiLoR (~0.64B)...")
        wilor_ckpt = W_CODE / "pretrained_models/wilor_final.ckpt"
        wilor_cfg_file = W_CODE / "pretrained_models/model_config.yaml"
        self.wilor_cfg = get_config(str(wilor_cfg_file), update_cachedir=True)
        if ('vit' in self.wilor_cfg.MODEL.BACKBONE.TYPE) and ('BBOX_SHAPE' not in self.wilor_cfg.MODEL):
            self.wilor_cfg.defrost()
            self.wilor_cfg.MODEL.BBOX_SHAPE = [192, 256]
            self.wilor_cfg.freeze()
        if ('PRETRAINED_WEIGHTS' in self.wilor_cfg.MODEL.BACKBONE):
            self.wilor_cfg.defrost()
            self.wilor_cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS')
            self.wilor_cfg.freeze()
        if ('DATA_DIR' in self.wilor_cfg.MANO):
            self.wilor_cfg.defrost()
            self.wilor_cfg.MANO.DATA_DIR = str(W_CODE / 'mano_data')
            self.wilor_cfg.MANO.MODEL_PATH = str(W_CODE / 'mano_data')
            self.wilor_cfg.MANO.MEAN_PARAMS = str(W_CODE / 'mano_data/mano_mean_params.npz')
            self.wilor_cfg.freeze()

        orig_cwd = os.getcwd()
        os.chdir(str(W_CODE))
        self.wilor = WiLoR.load_from_checkpoint(
            str(wilor_ckpt), strict=False, cfg=self.wilor_cfg, init_renderer=False
        ).to(self.device).eval()
        self.hand_detector = YOLO(str(W_CODE / "pretrained_models/detector.pt")).to(self.device)
        os.chdir(orig_cwd)

        # 3. Load EMICA Face Modules (~0.05B)
        print("[Init] Loading EMICA face encoders...")
        emica_ckpt = Path("/data/shangguanrz/models/single/emica/pretrained_models/EMICA-CVT_flame2020_notexture.pt")
        emica_sd = torch.load(emica_ckpt, map_location="cpu")

        self.exp_model = FastResnetEncoder(outsize=100)
        exp_sd = {k.replace("expression_encoder.encoder.", ""): v for k, v in emica_sd.items() if k.startswith("expression_encoder.encoder.")}
        self.exp_model.load_state_dict(exp_sd, strict=True)
        self.exp_model = self.exp_model.to(self.device).eval()

        self.deca_model = FastResnetEncoder(outsize=86)
        deca_sd = {k.replace("deca_encoder.encoder.", ""): v for k, v in emica_sd.items() if k.startswith("deca_encoder.encoder.")}
        self.deca_model.load_state_dict(deca_sd, strict=True)
        self.deca_model = self.deca_model.to(self.device).eval()

        # 4. Initialize nvdiffrast rasterizer context
        self.glctx = dr.RasterizeCudaContext()
        print("[Init] All models and rasterizers initialized successfully!")

    def detect_and_estimate_hands(self, img_bgr: np.ndarray, orig_params: Dict[str, torch.Tensor]) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run YOLO hand detector and WiLoR to estimate 45D left & right hand pose."""
        det_res = self.hand_detector(img_bgr, conf=0.25, verbose=False)[0]
        bboxes = []
        is_right = []
        for det in det_res:
            bbox = det.boxes.data.cpu().squeeze().numpy()
            cls = int(det.boxes.cls.cpu().squeeze().item())
            bboxes.append(bbox[:4].tolist())
            is_right.append(cls)

        if len(bboxes) == 0:
            print("   [WiLoR] No hands detected by YOLO; keeping SMPLest-X hand poses.")
            return None, None

        boxes = np.stack(bboxes)
        right = np.stack(is_right)
        dataset = ViTDetDataset(self.wilor_cfg, img_bgr, boxes, right, rescale_factor=2.0)
        loader = torch.utils.data.DataLoader(dataset, batch_size=len(boxes), shuffle=False)
        batch = next(iter(loader))
        batch = recursive_to(batch, self.device)

        with torch.no_grad():
            out = self.wilor(batch)

        hand_pose_mats = out['pred_mano_params']['hand_pose'].detach().cpu().numpy() # (B, 15, 3, 3)
        l_hand_pose = None
        r_hand_pose = None

        for b in range(len(boxes)):
            side = right[b] # 0 = left, 1 = right
            rot_vecs = R.from_matrix(hand_pose_mats[b]).as_rotvec() # (15, 3)
            if side == 1 and r_hand_pose is None:
                # Right hand: direct Rodrigues angles
                r_hand_pose = torch.from_numpy(rot_vecs.reshape(1, 45).astype(np.float32)).to(self.device)
            elif side == 0 and l_hand_pose is None:
                # Left hand: mirror across X axis: (wx, -wy, -wz)
                rot_vecs[:, 1] = -rot_vecs[:, 1]
                rot_vecs[:, 2] = -rot_vecs[:, 2]
                l_hand_pose = torch.from_numpy(rot_vecs.reshape(1, 45).astype(np.float32)).to(self.device)

        return l_hand_pose, r_hand_pose

    def estimate_face(self, img_bgr: np.ndarray, orig_params: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Crop person's face using projected FLAME mesh vertices and estimate jaw_pose & expression."""
        h, w = img_bgr.shape[:2]
        fx = orig_params['focal_length_xy'][0, 0].item()
        fy = orig_params['focal_length_xy'][0, 1].item()
        cx = orig_params['princpt'][0, 0].item()
        cy = orig_params['princpt'][0, 1].item()
        mesh_cam = orig_params['mesh_cam'][0].cpu().numpy()

        proj_x = fx * (mesh_cam[self.flame_smplx_idx, 0] / mesh_cam[self.flame_smplx_idx, 2]) + cx
        proj_y = fy * (mesh_cam[self.flame_smplx_idx, 1] / mesh_cam[self.flame_smplx_idx, 2]) + cy

        min_x, max_x = proj_x.min(), proj_x.max()
        min_y, max_y = proj_y.min(), proj_y.max()

        pad_x = (max_x - min_x) * 0.25
        pad_y = (max_y - min_y) * 0.25
        x1 = max(0, int(min_x - pad_x))
        y1 = max(0, int(min_y - pad_y))
        x2 = min(w, int(max_x + pad_x))
        y2 = min(h, int(max_y + pad_y))

        crop = img_bgr[y1:y2, x1:x2]
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            print("   [EMICA] Face crop too small; keeping SMPLest-X face pose.")
            return orig_params['jaw_pose'].to(self.device), orig_params['expression'].to(self.device)

        crop_resized = cv2.resize(crop, (224, 224))
        crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_crop = (crop_rgb - mean) / std
        crop_t = torch.from_numpy(norm_crop).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            exp_out = self.exp_model(crop_t) # (1, 100)
            deca_out = self.deca_model(crop_t) # (1, 86)

        jaw_pose = deca_out[:, 53:56] # 3D axis-angle
        expression_10 = exp_out[:, :10] # first 10 expression components

        return jaw_pose, expression_10

    def optimize_unified_smplx(
        self,
        orig_params: Dict[str, torch.Tensor],
        target_lh: Optional[torch.Tensor],
        target_rh: Optional[torch.Tensor],
        target_jaw: torch.Tensor,
        target_expr: torch.Tensor,
        num_iters: int = 35
    ) -> Dict[str, torch.Tensor]:
        """Stage 3 Test-Time Optimization: Fine-tune hand/jaw/expression while enforcing geometric and reprojection prior."""
        curr_lh = (target_lh.clone() if target_lh is not None else orig_params['left_hand_pose'].to(self.device).clone()).detach().requires_grad_(True)
        curr_rh = (target_rh.clone() if target_rh is not None else orig_params['right_hand_pose'].to(self.device).clone()).detach().requires_grad_(True)
        curr_jaw = target_jaw.clone().detach().requires_grad_(True)
        curr_expr = target_expr.clone().detach().requires_grad_(True)
        curr_body = orig_params['body_pose'].to(self.device).clone().detach().requires_grad_(True)
        
        global_orient = orig_params['global_orient'].to(self.device)
        betas = orig_params['betas'].to(self.device)
        transl = orig_params['transl'].to(self.device)
        leye = torch.zeros(1, 3, device=self.device)
        reye = torch.zeros(1, 3, device=self.device)

        fx = orig_params['focal_length_xy'][0, 0].item()
        fy = orig_params['focal_length_xy'][0, 1].item()
        cx = orig_params['princpt'][0, 0].item()
        cy = orig_params['princpt'][0, 1].item()
        orig_proj_2d = orig_params['joint_proj_model'].to(self.device) # [1, 137, 2]

        optimizer = torch.optim.Adam([
            {'params': [curr_lh, curr_rh], 'lr': 0.02},
            {'params': [curr_jaw, curr_expr], 'lr': 0.02},
            {'params': [curr_body], 'lr': 0.005}
        ])

        init_body = orig_params['body_pose'].to(self.device)
        init_lh = curr_lh.clone().detach()
        init_rh = curr_rh.clone().detach()
        init_jaw = curr_jaw.clone().detach()
        init_expr = curr_expr.clone().detach()

        for it in range(num_iters):
            optimizer.zero_grad()
            out = self.smplx(
                global_orient=global_orient,
                body_pose=curr_body,
                left_hand_pose=curr_lh,
                right_hand_pose=curr_rh,
                jaw_pose=curr_jaw,
                leye_pose=leye,
                reye_pose=reye,
                expression=curr_expr,
                betas=betas
            )

            mesh_cam = out.vertices + transl
            joints_cam = out.joints + transl # [1, 144, 3]
            joints_137 = joints_cam[:, SMPLX_137_MAPPING] # [1, 137, 3]

            # 2D Reprojection loss on body trunk joints (0..23) to keep body pose solid
            u = fx * (joints_137[:, :24, 0] / (joints_137[:, :24, 2] + 1e-4)) + cx
            v = fy * (joints_137[:, :24, 1] / (joints_137[:, :24, 2] + 1e-4)) + cy
            proj_trunk = torch.stack([u, v], dim=-1)

            loss_reproj = F.smooth_l1_loss(proj_trunk, orig_proj_2d[:, :24])
            loss_body_prior = F.mse_loss(curr_body, init_body)
            loss_hand_prior = F.mse_loss(curr_lh, init_lh) + F.mse_loss(curr_rh, init_rh)
            loss_face_prior = F.mse_loss(curr_jaw, init_jaw) + 0.1 * F.mse_loss(curr_expr, init_expr)

            total_loss = 0.001 * loss_reproj + 1.0 * loss_body_prior + 0.5 * loss_hand_prior + 0.5 * loss_face_prior
            total_loss.backward()
            optimizer.step()

        # Final forward pass
        with torch.no_grad():
            out = self.smplx(
                global_orient=global_orient,
                body_pose=curr_body,
                left_hand_pose=curr_lh,
                right_hand_pose=curr_rh,
                jaw_pose=curr_jaw,
                leye_pose=leye,
                reye_pose=reye,
                expression=curr_expr,
                betas=betas
            )
            final_mesh_cam = out.vertices + transl
            final_joints_cam = out.joints + transl
            final_joints_137 = final_joints_cam[:, SMPLX_137_MAPPING]
            final_u = fx * (final_joints_137[:, :, 0] / (final_joints_137[:, :, 2] + 1e-4)) + cx
            final_v = fy * (final_joints_137[:, :, 1] / (final_joints_137[:, :, 2] + 1e-4)) + cy
            final_proj_2d = torch.stack([final_u, final_v], dim=-1)

        refined = {
            'global_orient': global_orient.cpu(),
            'body_pose': curr_body.detach().cpu(),
            'left_hand_pose': curr_lh.detach().cpu(),
            'right_hand_pose': curr_rh.detach().cpu(),
            'jaw_pose': curr_jaw.detach().cpu(),
            'expression': curr_expr.detach().cpu(),
            'betas': betas.cpu(),
            'transl': transl.cpu(),
            'mesh_cam': final_mesh_cam.cpu(),
            'joint_proj_model': final_proj_2d.cpu(),
            'focal_length_xy': orig_params['focal_length_xy'].cpu(),
            'princpt': orig_params['princpt'].cpu(),
            'width': orig_params['width'].cpu(),
            'height': orig_params['height'].cpu()
        }
        return refined

    def rasterize_geometry(self, mesh_cam: torch.Tensor, orig_params: Dict[str, torch.Tensor]) -> Tuple[np.ndarray, np.ndarray]:
        """Rasterize Metric Depth & Surface Normal maps using nvdiffrast (properly upright & zero-background)."""
        v = mesh_cam[0].to(self.device)
        w = int(orig_params['width'][0, 0].item())
        h = int(orig_params['height'][0, 0].item())
        fx = orig_params['focal_length_xy'][0, 0].item()
        fy = orig_params['focal_length_xy'][0, 1].item()
        cx = orig_params['princpt'][0, 0].item()
        cy = orig_params['princpt'][0, 1].item()

        # Compute vertex normals via trimesh
        mesh_np = trimesh.Trimesh(vertices=v.cpu().numpy(), faces=self.faces.cpu().numpy(), process=False, validate=False)
        normals_cv = torch.from_numpy(mesh_np.vertex_normals.astype(np.float32)).to(self.device)

        # Camera space to clip space
        x = v[:, 0]
        y = v[:, 1]
        z = v[:, 2]

        valid_z = z[torch.isfinite(z) & (z > 1e-6)]
        zmin = float(valid_z.min().item())
        zmax = float(valid_z.max().item())
        near = max(1e-4, zmin * 0.50)
        far = max(near + 1.0, zmax * 1.50)

        x_clip = ((2.0 * fx / float(w)) * x + (2.0 * cx / float(w) - 1.0) * z)
        y_clip = ((-2.0 * fy / float(h)) * y + (1.0 - 2.0 * cy / float(h)) * z)
        A = (far + near) / (far - near)
        B = (-2.0 * far * near) / (far - near)
        z_clip = A * z + B
        w_clip = z

        clip = torch.stack([x_clip, y_clip, z_clip, w_clip], dim=-1).unsqueeze(0).contiguous()
        rast, _ = dr.rasterize(self.glctx, clip, self.faces, resolution=[h, w], grad_db=False)
        valid = rast[0, ..., 3] > 0

        # Depth: Invert and normalize to [1, 255], zero background
        z_attr = v[:, 2:3].unsqueeze(0).contiguous()
        depth_img, _ = dr.interpolate(z_attr, rast, self.faces)
        depth = depth_img[0, ..., 0]
        valid_depth = depth[valid]
        if len(valid_depth) > 0:
            d_min = valid_depth.min()
            d_max = valid_depth.max()
            depth_norm = torch.where(valid, (d_max - depth) / (d_max - d_min + 1e-8) * 254.0 + 1.0, torch.zeros_like(depth))
        else:
            depth_norm = torch.zeros_like(depth)

        # CRITICAL FIX: Flip vertically because nvdiffrast rasterizes with row 0 at bottom
        depth_norm = torch.flip(depth_norm, dims=[0])
        depth_gray = depth_norm.cpu().numpy().astype(np.uint8)

        # Normal: view space normal, mapped to [0, 255] on valid pixels, EXACTLY 0 on background
        normals_view = torch.stack([normals_cv[:, 0], -normals_cv[:, 1], -normals_cv[:, 2]], dim=-1)
        normals_view = F.normalize(normals_view, dim=-1, eps=1e-8).unsqueeze(0).contiguous()
        normal_img, _ = dr.interpolate(normals_view, rast, self.faces)
        normal = normal_img[0]
        normal = F.normalize(normal, dim=-1, eps=1e-8)
        
        normal_rgb = ((normal * 0.5 + 0.5).clamp(0, 1) * 255.0)
        # CRITICAL FIX: Zero-out background completely!
        normal_rgb[~valid] = 0.0
        # CRITICAL FIX: Flip vertically to match image coordinates!
        normal_rgb = torch.flip(normal_rgb, dims=[0])
        normal_bgr = normal_rgb[..., [2, 1, 0]].cpu().numpy().astype(np.uint8)

        return normal_bgr, depth_gray

    def render_dwpose_skeleton(self, joint_proj_2d: torch.Tensor, w: int, h: int) -> np.ndarray:
        """Convert SMPL-X 137 projected joints to DWPose-134 and render skeleton image."""
        pts_2d = joint_proj_2d[0].cpu().numpy() # [137, 2]
        pts_134 = smplx137_to_dwpose134(pts_2d)
        pil_img = render_poseguide(pts_134, size=(w, h))
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def process_sample(self, img_bgr: np.ndarray, orig_params: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Full refinement pipeline execution for a single sample."""
        t0 = time.time()
        w = int(orig_params['width'][0, 0].item())
        h = int(orig_params['height'][0, 0].item())

        # Step 1: WiLoR Hand Estimation
        t_hand0 = time.time()
        lh_pose, rh_pose = self.detect_and_estimate_hands(img_bgr, orig_params)
        t_hand = (time.time() - t_hand0) * 1000.0

        # Step 2: EMICA Face Estimation
        t_face0 = time.time()
        jaw_pose, expr_10 = self.estimate_face(img_bgr, orig_params)
        t_face = (time.time() - t_face0) * 1000.0

        # Step 3 & 4: Unified SMPL-X Optimization
        t_opt0 = time.time()
        refined_params = self.optimize_unified_smplx(orig_params, lh_pose, rh_pose, jaw_pose, expr_10)
        t_opt = (time.time() - t_opt0) * 1000.0

        # Step 5 & 6: Rasterization and DWPose rendering
        t_rast0 = time.time()
        normal_bgr, depth_gray = self.rasterize_geometry(refined_params['mesh_cam'], orig_params)
        dwpose_bgr = self.render_dwpose_skeleton(refined_params['joint_proj_model'], w, h)
        t_rast = (time.time() - t_rast0) * 1000.0

        total_time = (time.time() - t0) * 1000.0

        return {
            'refined_params': refined_params,
            'renders': {
                'normal': normal_bgr,
                'depth': depth_gray,
                'dwpose': dwpose_bgr
            },
            'timing': {
                'hand_ms': t_hand,
                'face_ms': t_face,
                'opt_ms': t_opt,
                'rast_ms': t_rast,
                'total_ms': total_time
            },
            'detection': {
                'left_hand_detected': lh_pose is not None,
                'right_hand_detected': rh_pose is not None
            }
        }
