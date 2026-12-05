#!/usr/bin/env python3
"""Build DeepGen-V6 style adapter conditions from Hi4D raw assets.

Authoritative input contract (src/pose_control/v6/condition_injector.py::_validate_person
+ IPERPoseDataset docstring):

    normal        [B, 3,  H, W]  in [-1, 1]
    pose_heatmap  [B, 25, H, W]  in [0, 1]              <- OpenPose BODY_25
    part_onehot   [B, 14, H, W]  in {0,1}, per-pixel sum <= 1, all-zero = background
    smplx_global  [B, 26]        float
    human_mask    [B, 1,  H, W]  in [0, 1]
    depth         [B, 1,  H, W]  float
    relative_geometry [B, 11]    float
    contact_raster    [B, 2,  H, W] float
    person_b_valid    [B]        bool
    task_id           [B]        int64 (TaskType; HUG = 2)
    H, W divisible by 8.

Data source per target frame (verified 2026-09-27):
  final_assets_native_v1/<pair>/<action>/cam<k>/geometry/<frame>.npz
      normal_scene [H,W,3] in [-1,1], semantic_A/B binary person masks,
      contact_A/B in [0,1], depth_A/B metric, depth_scene,
      A_occluded_by_B / B_occluded_by_A / front_owner / interperson_overlap, K_runtime
  raw/<pair>/<action>/smpl/<frame>.npz
      betas(2,10) global_orient(2,3) body_pose(2,69) transl(2,3)
      verts(2,6890,3) joints_3d(2,24,3) contact(2,6890)
  raw/<pair>/<action>/cameras/rgb_cameras.npz  ids(8) intrinsics(8,3,3) extrinsics(8,3,4)

Person index mapping (VERIFIED): joints_3d[0] <-> semantic_A, joints_3d[1] <-> semantic_B
  (24/24 projected joints land inside the respective mask).

DOCUMENTED DEVIATIONS (deliberate, not hidden):
  1. pose_heatmap comes from **projected SMPL-24 joints**, not from the bundled DWPose npz.
     Reason: the DWPose 134-keypoint layout in native_interaction_v2 does not follow the
     COCO-17 order that the rest of the repo assumes (xy[14], nominally right_knee, lands at
     face height). SMPL projection with K_runtime + cam extrinsics was visually verified to
     hit the correct anatomy, so it is the more reliable source.
  2. part_onehot is **approximated from the BODY_25 skeleton** by rasterising limb capsules.
     Hi4D ships no body-part segmentation (semantic_A/B are binary person masks).
     iPER's part_512 was rendered from SMPL-X with nvdiffrast; this is a cheap stand-in that
     is pose-consistent and clipped inside the person's visible mask.
  3. smplx_global (26) and relative_geometry (11) layouts are **explicitly defined here**;
     the repo contains no producer script for iPER's v6_conditions.pt to copy.
"""
from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
import torch

HI4D = '/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1'

BODY25_NAMES = [
    'Nose', 'Neck', 'RShoulder', 'RElbow', 'RWrist',
    'LShoulder', 'LElbow', 'LWrist', 'MidHip',
    'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle',
    'REye', 'LEye', 'REar', 'LEar',
    'LBigToe', 'LSmallToe', 'LHeel', 'RBigToe', 'RSmallToe', 'RHeel',
]

# SMPL-24 -> BODY_25。(None) 表示该点 SMPL 不提供，置零置信度。
SMPL24_TO_B25 = [
    15,   # 0  Nose        <- head
    12,   # 1  Neck        <- neck
    17,   # 2  RShoulder   <- R_shoulder
    19,   # 3  RElbow
    21,   # 4  RWrist
    16,   # 5  LShoulder
    18,   # 6  LElbow
    20,   # 7  LWrist
    0,    # 8  MidHip      <- pelvis
    2,    # 9  RHip
    5,    # 10 RKnee
    8,    # 11 RAnkle
    1,    # 12 LHip
    4,    # 13 LKnee
    7,    # 14 LAnkle
    None, None, None, None,          # 15-18 双眼双耳：SMPL 无
    10, 10, 10,                      # 19-21 左脚尖/小趾/脚跟 <- L_foot
    11, 11, 11,                      # 22-24 右脚尖/小趾/脚跟 <- R_foot
]

PART_NAMES = ['head', 'torso',
              'left_upper_arm', 'left_lower_arm', 'left_hand',
              'right_upper_arm', 'right_lower_arm', 'right_hand',
              'left_upper_leg', 'left_lower_leg', 'left_foot',
              'right_upper_leg', 'right_lower_leg', 'right_foot']

LIMB_CAPSULES = [
    (1, 8, 1),
    (5, 6, 2), (6, 7, 3),
    (2, 3, 5), (3, 4, 6),
    (12, 13, 8), (13, 14, 9),
    (9, 10, 11), (10, 11, 12),
]


def _resize(arr: np.ndarray, size: int, interp: int) -> np.ndarray:
    return cv2.resize(arr, (size, size), interpolation=interp)


def project_joints(joints_3d: np.ndarray, K: np.ndarray, E: np.ndarray) -> np.ndarray:
    """(N,3) 世界坐标 -> (N,2) 像素坐标。已实测与 Hi4D cam4 图像对齐。"""
    X = np.concatenate([joints_3d.astype(np.float64),
                        np.ones((joints_3d.shape[0], 1))], axis=1)
    xc = X @ E.T
    z = np.clip(xc[:, 2:3], 1e-6, None)
    uv = (xc[:, :2] / z) @ K[:2, :2].T + K[:2, 2]
    return uv


def body25_from_smpl(joints_3d: np.ndarray, K: np.ndarray, E: np.ndarray,
                     width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """SMPL-24 -> BODY_25（归一化坐标 + 置信度）。"""
    uv = project_joints(joints_3d, K, E)
    kp = np.zeros((25, 2), dtype=np.float32)
    conf = np.zeros((25,), dtype=np.float32)
    for b, s in enumerate(SMPL24_TO_B25):
        if s is None:
            continue
        kp[b] = uv[s]
        conf[b] = 1.0
    kp[:, 0] /= max(width, 1)
    kp[:, 1] /= max(height, 1)
    return kp, conf


def heatmaps(kp: np.ndarray, conf: np.ndarray, size: int, sigma: float = 4.0) -> np.ndarray:
    out = np.zeros((25, size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for i in range(25):
        if conf[i] <= 0:
            continue
        cx, cy = kp[i, 0] * size, kp[i, 1] * size
        if not (0 <= cx < size and 0 <= cy < size):
            continue
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
        m = float(blob.max())
        if m > 0:
            blob /= m
        out[i] = blob
    return out


def _draw_capsule(canvas, p0, p1, label, radius):
    a = (int(round(p0[0])), int(round(p0[1])))
    b = (int(round(p1[0])), int(round(p1[1])))
    cv2.line(canvas, a, b, int(label), thickness=max(2, 2 * radius), lineType=cv2.LINE_AA)
    cv2.circle(canvas, a, radius, int(label), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, b, radius, int(label), -1, lineType=cv2.LINE_AA)


def capsule_part_map(kp, conf, size, visible_mask):
    """用 BODY_25 画肢体胶囊 -> [size,size] 标签图（0=背景，1..14 对应 PART_NAMES）。"""
    pts = kp * size
    ok = conf > 0.1
    if ok[2] and ok[5]:
        span = float(np.linalg.norm(pts[2] - pts[5]))
    else:
        span = size * 0.25
    span = max(span, size * 0.10)
    arm_r = max(2, int(span * 0.15))
    leg_r = max(2, int(span * 0.19))
    canvas = np.zeros((size, size), dtype=np.uint8)
    for j0, j1, part in LIMB_CAPSULES:
        if not (ok[j0] and ok[j1]):
            continue
        _draw_capsule(canvas, pts[j0], pts[j1], part + 1,
                      leg_r if part >= 8 else arm_r)
    for wrist, part in ((7, 4), (4, 7)):
        if ok[wrist]:
            cv2.circle(canvas, (int(pts[wrist][0]), int(pts[wrist][1])),
                       max(2, int(arm_r * 1.3)), part + 1, -1, lineType=cv2.LINE_AA)
    if ok[0]:
        cv2.circle(canvas, (int(pts[0][0]), int(pts[0][1])),
                   max(3, int(span * 0.40)), 1, -1, lineType=cv2.LINE_AA)
    for ankle, toe, part in ((14, 19, 10), (11, 22, 13)):
        if ok[ankle]:
            end = pts[toe] if ok[toe] else pts[ankle] + np.array([0.0, span * 0.28], np.float32)
            _draw_capsule(canvas, pts[ankle], end, part + 1, max(2, int(leg_r * 0.85)))
    canvas[visible_mask <= 0.5] = 0
    return canvas


def part_onehot(label_map: np.ndarray) -> np.ndarray:
    oh = np.zeros((14,) + label_map.shape, dtype=np.float32)
    for i in range(14):
        oh[i] = (label_map == (i + 1)).astype(np.float32)
    s = oh.sum(axis=0, keepdims=True)
    return oh / np.maximum(s, 1.0)


def _normalize_depth(depth, mask):
    out = np.zeros_like(depth, dtype=np.float32)
    sel = (mask > 0.5) & (depth > 0)
    if sel.any():
        lo, hi = float(depth[sel].min()), float(depth[sel].max())
        out[sel] = (depth[sel] - lo) / (hi - lo) if hi > lo else 1.0
    return out


def smplx_global(smpl: dict, person: int) -> np.ndarray:
    """26 维全局向量（布局为显式定义，见模块 docstring）。"""
    betas = np.asarray(smpl['betas'][person], np.float32).reshape(-1)[:10]
    go = np.asarray(smpl['global_orient'][person], np.float32).reshape(-1)[:3]
    tr = np.asarray(smpl['transl'][person], np.float32).reshape(-1)[:3]
    joints = np.asarray(smpl['joints_3d'][person], np.float32)
    rel = joints - joints[0][None]
    bp = np.asarray(smpl['body_pose'][person], np.float32).reshape(-1)[:3]
    v = np.zeros(26, dtype=np.float32)
    v[0:10] = betas
    v[10:13] = go
    v[13:16] = tr
    v[16:19] = rel[20]     # 左手腕
    v[19:22] = rel[7]      # 左脚踝
    v[22:25] = rel[16]     # 左肩
    v[25] = float(np.linalg.norm(bp))
    return v


def relative_geometry(smpl: dict) -> np.ndarray:
    """11 维跨人相对几何（布局为显式定义）。"""
    ja = np.asarray(smpl['joints_3d'][0], np.float32)
    jb = np.asarray(smpl['joints_3d'][1], np.float32)
    ga = np.asarray(smpl['global_orient'][0], np.float32).reshape(-1)[:3]
    gb = np.asarray(smpl['global_orient'][1], np.float32).reshape(-1)[:3]
    ba = np.asarray(smpl['betas'][0], np.float32).reshape(-1)[:10]
    bb = np.asarray(smpl['betas'][1], np.float32).reshape(-1)[:10]
    d = jb[0] - ja[0]
    ha = float(ja[:, 1].max() - ja[:, 1].min())
    hb = float(jb[:, 1].max() - jb[:, 1].min())
    ct = np.asarray(smpl['contact'], np.float32)
    n_contact = float((ct.sum(axis=1) > 0).sum())
    v = np.zeros(11, dtype=np.float32)
    v[0:3] = d
    v[3:6] = gb - ga
    v[6] = float(np.linalg.norm(d[:2]))
    na, nb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
    v[7] = float(np.dot(ga, gb) / (na * nb)) if na > 1e-6 and nb > 1e-6 else 1.0
    v[8] = float(hb / ha) if ha > 1e-6 else 1.0
    v[9] = float(np.linalg.norm(ba - bb) / np.sqrt(10.0))
    v[10] = n_contact / 2.0
    return v


def camera_for(cams: dict, cam_id: int) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(cams['ids'])
    idx = int(np.where(ids == cam_id)[0][0])
    return cams['intrinsics'][idx].astype(np.float64), cams['extrinsics'][idx].astype(np.float64)


def build_sample(pair: str, action: str, frame: int, cam: int,
                 resolution: int = 512) -> dict[str, Any]:
    geom_path = os.path.join(HI4D, 'final_assets_native_v1', pair, action,
                             f'cam{cam}', 'geometry', f'{frame:06d}.npz')
    if not os.path.isfile(geom_path):
        raise FileNotFoundError(geom_path)
    G = np.load(geom_path, allow_pickle=True)
    H = int(G['height']); W = int(G['width'])
    S = resolution

    smpl = np.load(os.path.join(HI4D, 'raw', pair, action, 'smpl', f'{frame:06d}.npz'),
                   allow_pickle=True)
    cams = np.load(os.path.join(HI4D, 'raw', pair, action, 'cameras', 'rgb_cameras.npz'),
                   allow_pickle=True)
    K = G['K_runtime'].astype(np.float64)
    _, E = camera_for(cams, cam)

    out: dict[str, Any] = {}
    debug: dict[str, Any] = {'geom_path': geom_path, 'K': K.tolist()}
    for tag, person, occ_key in (('a', 0, 'A_occluded_by_B'), ('b', 1, 'B_occluded_by_A')):
        full = (_resize(G[f'semantic_{tag.upper()}'].astype(np.float32), S, cv2.INTER_NEAREST) > 0.5)
        occ = _resize(G[occ_key].astype(np.float32), S, cv2.INTER_NEAREST) > 0.5
        visible = (full & ~occ).astype(np.float32)
        if visible.sum() < 64:                      # 兜底：若被完全遮挡则用全掩码
            visible = full.astype(np.float32)

        normal = np.clip(_resize(G['normal_scene'].astype(np.float32), S, cv2.INTER_LINEAR),
                         -1.0, 1.0) * visible[..., None]
        depth = _resize(G[f'depth_{tag.upper()}'].astype(np.float32), S, cv2.INTER_LINEAR)
        kp, conf = body25_from_smpl(np.asarray(smpl['joints_3d'][person]),
                                    K, E, W, H)
        label_map = capsule_part_map(kp, conf, S, visible)

        out[f'normal_{tag}'] = torch.from_numpy(normal.transpose(2, 0, 1)[None].copy())
        out[f'pose_heatmap_{tag}'] = torch.from_numpy(heatmaps(kp, conf, S)[None])
        out[f'part_onehot_{tag}'] = torch.from_numpy(part_onehot(label_map)[None])
        out[f'human_mask_{tag}'] = torch.from_numpy(full.astype(np.float32)[None, None])
        out[f'depth_{tag}'] = torch.from_numpy(_normalize_depth(depth, full)[None, None])
        out[f'smplx_global_{tag}'] = torch.from_numpy(smplx_global(smpl, person)[None])
        debug[f'visible_{tag}'] = visible
        debug[f'label_map_{tag}'] = label_map
        debug[f'kps_{tag}'] = (kp, conf)

    contact = np.stack([
        _resize(G['contact_A'].astype(np.float32), S, cv2.INTER_LINEAR),
        _resize(G['contact_B'].astype(np.float32), S, cv2.INTER_LINEAR),
    ], axis=0)
    out['contact_raster'] = torch.from_numpy(contact[None])
    out['relative_geometry'] = torch.from_numpy(relative_geometry(smpl)[None])
    out['person_b_valid'] = torch.ones(1, dtype=torch.bool)
    out['task_id'] = torch.tensor([2], dtype=torch.long)        # TaskType.HUG
    out['_debug'] = debug
    return out


def validate(batch: dict[str, Any], resolution: int = 512) -> list[str]:
    problems: list[str] = []
    B, S = 1, resolution
    spec = {'normal': (B, 3, S, S), 'pose_heatmap': (B, 25, S, S),
            'part_onehot': (B, 14, S, S), 'human_mask': (B, 1, S, S),
            'depth': (B, 1, S, S), 'smplx_global': (B, 26)}
    for tag in ('a', 'b'):
        for name, shape in spec.items():
            v = batch.get(f'{name}_{tag}')
            if v is None:
                problems.append(f'{name}_{tag} 缺失')
            elif tuple(v.shape) != shape:
                problems.append(f'{name}_{tag} 形状 {tuple(v.shape)} != {shape}')
        for key, lo, hi in ((f'normal_{tag}', -1.0001, 1.0001),
                            (f'pose_heatmap_{tag}', -1e-5, 1.00001),
                            (f'part_onehot_{tag}', -1e-5, 1.00001),
                            (f'human_mask_{tag}', -1e-5, 1.00001)):
            v = batch.get(key)
            if v is not None and (float(v.min()) < lo or float(v.max()) > hi):
                problems.append(f'{key} 越界 [{float(v.min()):.4f},{float(v.max()):.4f}]')
        p = batch.get(f'part_onehot_{tag}')
        if p is not None:
            if float(p.sum(dim=1).max()) > 1.00001:
                problems.append(f'part_onehot_{tag} 每像素和 >1')
            if not torch.allclose(p, p.round(), atol=1e-5):
                problems.append(f'part_onehot_{tag} 非二值')
    for key, shape in (('contact_raster', (B, 2, S, S)), ('relative_geometry', (B, 11))):
        v = batch.get(key)
        if v is None:
            problems.append(f'{key} 缺失')
        elif tuple(v.shape) != shape:
            problems.append(f'{key} 形状 {tuple(v.shape)} != {shape}')
    if batch.get('task_id') is None or batch['task_id'].dtype != torch.long:
        problems.append('task_id 缺失或 dtype 非 int64')
    if not torch.isfinite(batch['relative_geometry']).all():
        problems.append('relative_geometry 含非有限值')
    for tag in ('a', 'b'):
        if not torch.isfinite(batch[f'smplx_global_{tag}']).all():
            problems.append(f'smplx_global_{tag} 含非有限值')
    return problems
