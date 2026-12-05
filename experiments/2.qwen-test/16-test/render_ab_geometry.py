#!/usr/bin/env python3
"""Render V6 adapter geometry conditions from SMPLest-X fitted parameters.

Input : <SMPLest-X>/demo/<name>_params.pt   (SMPL-X, mesh_cam already in CAMERA space)
Output: conditions_ab/<name>/{normal,part,pose_heatmap,human_mask,depth,smplx_global} + preview

Reuses the project's conventions exactly:
  - SIZE = 512, letterbox (aspect preserved), normal in [-1,1], part labels 1..14 with 0=background
  - part classes follow src/pose_control/v6/conditions.py::PART_NAMES
  - part-per-vertex follows src/data/hi4d_qwen21_dataset.py::SMPL_TO_V6, EXTENDED from the
    24-joint SMPL layout to SMPL-X's 55 joints (jaw/eyes -> head, 2x15 hand joints -> hands).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SIZE = 512
SMPLEST = Path('/home/shangguanrz/project/pic-edit/add/tools/SMPLest-X')
SMPLX_MODEL = SMPLEST / 'human_models/human_model_files'   # smplx.create 会自己拼 smplx/SMPLX_NEUTRAL.npz

# 24-joint SMPL -> V6 part index (verbatim from the project)
SMPL_TO_V6_24 = [1, 8, 11, 1, 9, 12, 1, 10, 13, 1, 10, 13,
                 0, 1, 1, 0, 2, 5, 3, 6, 4, 7, 4, 7]

# SMPL-X has 55 joints: 0..21 = SMPL body, 22 jaw, 23/24 eyes, 25..39 left hand, 40..54 right hand
SMPLX_TO_V6 = (SMPL_TO_V6_24[:22] + [0, 0, 0] + [4] * 15 + [7] * 15)
assert len(SMPLX_TO_V6) == 55, len(SMPLX_TO_V6)

# SMPL-X joint index -> OpenPose BODY_25 slot
SMPLX_TO_B25 = {
    0: 15,    # Nose          <- head
    1: 12,    # Neck          <- neck
    2: 17,    # RShoulder
    3: 19,    # RElbow
    4: 21,    # RWrist
    5: 16,    # LShoulder
    6: 18,    # LElbow
    7: 20,    # LWrist
    8: 0,     # MidHip        <- pelvis
    9: 2,     # RHip
    10: 5,    # RKnee
    11: 8,    # RAnkle
    12: 1,    # LHip
    13: 4,    # LKnee
    14: 7,    # LAnkle
    15: 24,   # REye          <- right_eye_smplhf
    16: 23,   # LEye          <- left_eye_smplhf
    19: 10,   # LBigToe       <- L_foot
    20: 10,   # LSmallToe
    21: 10,   # LHeel
    22: 11,   # RBigToe       <- R_foot
    23: 11,   # RSmallToe
    24: 11,   # RHeel
}
BODY25_FROM_PROJ = {b: s for s, b in SMPLX_TO_B25.items()}


def letterbox_hw(width: int, height: int) -> tuple[int, int, int, int]:
    scale = min(SIZE / width, SIZE / height)
    out_w, out_h = round(width * scale), round(height * scale)
    return out_w, out_h, (SIZE - out_w) // 2, (SIZE - out_h) // 2


def heatmaps(kp: np.ndarray, conf: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """[25,SIZE,SIZE] 高斯热力图；sigma 与项目 _heatmaps 一致（5.0）。"""
    out = np.zeros((25, SIZE, SIZE), dtype=np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    for i in range(25):
        if conf[i] <= 0:
            continue
        cx, cy = kp[i, 0], kp[i, 1]
        if not (0 <= cx < SIZE and 0 <= cy < SIZE):
            continue
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        out[i] = blob
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True, help='pA 或 pB')
    ap.add_argument('--out', default='/home/shangguanrz/project/pic-edit/experiments/16-test/conditions_ab')
    ap.add_argument('--reframe-to', default=None,
                    help='把本网格重新框到目标机位（如 pA）：保持姿态，只缩放+平移，'
                         '使成像包围盒与目标机位里的人物一致')
    args = ap.parse_args()

    import nvdiffrast.torch as dr
    import smplx

    dev = torch.device('cuda')
    out_dir = Path(args.out) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    params = torch.load(SMPLEST / 'demo' / f'{args.name}_params.pt',
                        map_location='cpu', weights_only=False)
    assert params['mesh_cam'].shape[0] == 1, f"expected 1 frame, got {params['mesh_cam'].shape[0]}"
    verts = params['mesh_cam'][0].numpy().astype(np.float32)          # (V,3) 相机坐标
    W = int(params['width'][0, 0].item())
    H = int(params['height'][0, 0].item())
    # mesh_cam 与「bbox 派生」的相机一致（见 SMPLest-X main/inference.py 的 render_mesh 调用）。
    # 导出的 focal_length/princpt 是 --retarget_cam 之后的版本，配 mesh_cam 会错位。
    if 'render_focal' in params:
        # 首选：SMPLest-X 渲染演示帧时实际使用的相机（与 mesh_cam 严格配套）
        fx = float(params['render_focal'][0, 0].item())
        fy = float(params['render_focal'][0, 1].item())
        cx0, cy0 = (float(v) for v in params['render_princpt'][0])
        print(f'[{args.name}] 使用 render_* 相机（SMPLest-X 内部导出）', flush=True)
    elif 'focal_length_xy_raw' in params:
        cam_src = 'raw'
        fx = float(params['focal_length_xy_raw'][0, 0].item())
        fy = float(params['focal_length_xy_raw'][0, 1].item())
        cx0, cy0 = (float(v) for v in params['princpt_raw'][0])
        print(f'[{args.name}] 使用 raw(bbox 派生) 相机', flush=True)
    else:
        fx = float(params['focal_length_xy'][0, 0].item())
        fy = float(params['focal_length_xy'][0, 1].item())
        cx0, cy0 = (float(v) for v in params['princpt'][0])
    jproj = params['joint_proj_model'][0].numpy().astype(np.float32)  # (137,2) 原图像素坐标
    betas = params['betas'][0].numpy().astype(np.float32)
    go = params['global_orient'][0].numpy().astype(np.float32)
    transl = params['transl'][0].numpy().astype(np.float32)
    print(f'[{args.name}] image {W}x{H} focal=({fx:.1f},{fy:.1f}) princpt=({cx0:.1f},{cy0:.1f}) '
          f'verts={verts.shape}', flush=True)

    # ---- SMPL-X 模型：只取 faces 与 lbs_weights ----
    model = smplx.create(str(SMPLX_MODEL), model_type='smplx', gender='neutral',
                         use_pca=False, batch_size=1)
    faces = torch.as_tensor(np.asarray(model.faces, dtype=np.int32), device=dev)
    parts_per_vertex = np.asarray(SMPLX_TO_V6)[
        np.asarray(model.lbs_weights.detach().cpu()).argmax(axis=1)]
    print(f'[{args.name}] faces={tuple(faces.shape)} 部位分布={np.bincount(parts_per_vertex, minlength=14).tolist()}',
          flush=True)

    # ---- 可选：把网格重框到目标机位（方案②）----
    if args.reframe_to:
        import json as _json
        ref = _json.loads((Path(args.out) / 'camera.json').read_text())[args.reframe_to]
        ref_params = torch.load(SMPLEST / 'demo' / f'{args.reframe_to}_params.pt',
                                map_location='cpu', weights_only=False)
        rf = ref['focal_xy']; rc = ref['princpt']
        RW, RH = ref['size']
        # 目标机位里「本人」的网格
        ref_verts = ref_params['mesh_cam'][0].numpy().astype(np.float32)
        ru = ref_verts[:, 0] / ref_verts[:, 2] * rf[0] + rc[0]
        rv = ref_verts[:, 1] / ref_verts[:, 2] * rf[1] + rc[1]
        r_h = float(rv.max() - rv.min())
        r_cx, r_cy = float((ru.min() + ru.max()) / 2), float((rv.min() + rv.max()) / 2)
        r_z = float(ref_verts[:, 2].mean())
        # 当前网格在【自身】机位下的成像
        su = verts[:, 0] / verts[:, 2] * fx + cx0
        sv = verts[:, 1] / verts[:, 2] * fy + cy0
        s_h = float(sv.max() - sv.min())
        s_z = float(verts[:, 2].mean())
        h3d = s_h * s_z / fy                      # 由成像高度反推三维身高
        k = r_h * r_z / (rf[1] * h3d)             # 统一缩放：放到目标深度后成像高度一致
        m = k * verts.mean(axis=0)                # 缩放后的网格中心
        t = np.array([(r_cx - rc[0]) * r_z / rf[0] - m[0],
                      (r_cy - rc[1]) * r_z / rf[1] - m[1],
                      r_z - m[2]], dtype=np.float32)
        verts = (k * verts + t).astype(np.float32)
        W, H = RW, RH
        fx, fy = float(rf[0]), float(rf[1])
        cx0, cy0 = float(rc[0]), float(rc[1])
        print(f'[{args.name}] 重框到 {args.reframe_to}: 缩放 k={k:.4f}  平移={np.round(t,2).tolist()}'
              f'  -> 目标机位 {RW}x{RH} focal={fx:.0f} princpt=({cx0:.0f},{cy0:.0f})', flush=True)

    # ---- 光栅化（verts 已在相机坐标，无需外参）----
    out_w, out_h, off_x, off_y = letterbox_hw(W, H)
    K = np.array([[fx, 0, cx0], [0, fy, cy0], [0, 0, 1]], dtype=np.float32)
    proj = verts @ K.T
    xy_raw = proj[:, :2] / proj[:, 2:3]
    xy = xy_raw * min(SIZE / W, SIZE / H)
    xy[:, 0] += off_x
    xy[:, 1] += off_y
    depth = verts[:, 2]
    ndc_x = xy[:, 0] * (2 / SIZE) - 1
    # nvdiffrast 的 NDC y=+1 对应图像第 0 行（顶部）；若用 1 - y*(2/SIZE) 会上下镜像。
    # 项目代码里 _orient_parts_to_semantic 的「vertical flip」修正处理的就是同一件事。
    ndc_y = xy[:, 1] * (2 / SIZE) - 1
    # 注意：项目的 (0.1, 20) 常数是为 Hi4D 的 ~3m 相机写死的；SMPLest-X 的
    # mesh_cam 深度约 40，直接套用会让 z 超出 [-1,1] 导致全部被裁掉。
    d_lo, d_hi = float(depth.min()) - 0.5, float(depth.max()) + 0.5
    z_ndc = 2 * (depth - d_lo) / max(d_hi - d_lo, 1e-6) - 1
    clip = np.stack([ndc_x * depth, ndc_y * depth, z_ndc * depth, depth], axis=1)
    print(f'[{args.name}] depth [{depth.min():.2f},{depth.max():.2f}] z_ndc [{z_ndc.min():.3f},{z_ndc.max():.3f}]',
          flush=True)
    ctx = dr.RasterizeCudaContext(device=dev)
    rast, _ = dr.rasterize(ctx, torch.from_numpy(clip).to(dev, torch.float32)[None],
                           faces, resolution=(SIZE, SIZE))
    inside = rast[0, :, :, 3] > 0
    mask = inside.cpu().numpy().astype(np.float32)
    print(f'[{args.name}] letterbox {out_w}x{out_h} offset=({off_x},{off_y}) 轮廓像素={int(mask.sum())}',
          flush=True)

    # ---- 部位图 ----
    labels = F.one_hot(torch.as_tensor(parts_per_vertex, device=dev), 14).float()[None]
    interp, _ = dr.interpolate(labels, rast, faces)
    part = interp[0].argmax(-1).cpu().numpy().astype(np.uint8) + 1
    part[~inside.cpu().numpy()] = 0

    # ---- 法线 ----
    v = torch.from_numpy(verts).to(dev)
    f = faces.long()
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=1)
    vn = torch.zeros_like(v)
    for k in range(3):
        vn.index_add_(0, f[:, k], fn)
    vn = F.normalize(vn, dim=1)
    # 投影到相机空间时朝向相机（+z 看向外）
    vn = torch.where((vn * v).sum(1, keepdim=True) > 0, -vn, vn)
    nrm, _ = dr.interpolate(vn[None], rast, faces)
    normal = nrm[0].permute(2, 0, 1).cpu().numpy()
    normal = np.nan_to_num(normal, nan=0.0)
    normal *= mask[None]

    # ---- 深度（归一化到 [0,1] 后 /10，与项目一致）----
    # 顶点深度插值（比读 z-buffer 更稳且与项目口径一致）
    dz, _ = dr.interpolate(torch.from_numpy(depth).to(dev)[None, :, None].float(), rast, faces)
    depth_map = dz[0, :, :, 0].cpu().numpy()      # (1,H,W,1) -> 必须四维索引
    depth_map = np.where(inside.cpu().numpy(), depth_map, 0.0)
    depth_norm = np.zeros_like(depth_map)
    sel = depth_map > 0
    if sel.any():
        lo, hi = float(depth_map[sel].min()), float(depth_map[sel].max())
        depth_norm[sel] = (depth_map[sel] - lo) / (hi - lo) if hi > lo else 1.0

    # ---- BODY_25 热力图：由网格经 J_regressor 求关节后再投影 ----
    # (params['joint_proj_model'] 不是像素坐标，范围只有 2.6~9.3，不可直接用)
    Jr = model.J_regressor
    if hasattr(Jr, 'to_dense'):          # torch sparse 或 dense tensor
        Jr = Jr.to_dense()
    elif hasattr(Jr, 'todense'):         # scipy sparse
        Jr = np.asarray(Jr.todense())
    if hasattr(Jr, 'detach'):
        Jr = Jr.detach()
    Jreg = torch.as_tensor(np.asarray(Jr), dtype=torch.float32, device=dev)
    joints = (Jreg @ torch.from_numpy(verts).to(dev)).cpu().numpy()        # (55,3) 相机坐标
    jp = joints @ K.T
    jxy = jp[:, :2] / jp[:, 2:3]
    scale = min(SIZE / W, SIZE / H)
    kp = np.zeros((25, 2), dtype=np.float32)
    cf = np.zeros((25,), dtype=np.float32)
    for b in range(25):
        src = BODY25_FROM_PROJ.get(b)
        if src is None or src >= len(jxy):
            continue
        kp[b, 0] = jxy[src, 0] * scale + off_x
        kp[b, 1] = jxy[src, 1] * scale + off_y
        cf[b] = 1.0
    for b in (17, 18):      # SMPL-X 无双耳
        cf[b] = 0.0
    print(f'[{args.name}] 关节投影 x[{kp[:,0].min():.0f},{kp[:,0].max():.0f}] '
          f'y[{kp[:,1].min():.0f},{kp[:,1].max():.0f}]', flush=True)
    print(f'[{args.name}] BODY_25 有效点 {int((cf > 0).sum())}/25', flush=True)

    # ---- 26 维全局向量 ----
    g26 = np.zeros(26, dtype=np.float32)
    g26[0:10] = betas
    g26[10:13] = go
    g26[13:16] = transl
    g26[16:19] = joints[21] - joints[0]        # 左手腕相对根关节
    g26[19:22] = joints[7] - joints[0]         # 左脚踝相对根关节
    g26[22] = float(np.linalg.norm(betas))
    g26[23] = float(np.linalg.norm(go))
    g26[24] = float(verts[:, 1].max() - verts[:, 1].min())   # 身高（相机 y 跨度）
    g26[25] = float(joints[:, 2].mean())                     # 平均深度

    np.savez_compressed(
        out_dir / 'conditions.npz',
        normal=normal.astype(np.float32),
        part=part.astype(np.uint8),
        pose_heatmap=heatmaps(kp, cf).astype(np.float32),
        human_mask=mask.astype(np.float32),
        depth=depth_norm.astype(np.float32),
        smplx_global=g26,
        kp=kp, conf=cf,
        mesh_cam=verts, faces=np.asarray(model.faces, dtype=np.int32),
    )
    (out_dir / 'meta.json').write_text(json.dumps({
        'name': args.name, 'image_size': [W, H], 'letterbox': [out_w, out_h, off_x, off_y],
        'focal_xy': [fx, fy], 'princpt': [cx0, cy0],
        'silhouette_pixels': int(mask.sum()),
        'body25_valid': int((cf > 0).sum()),
        'part_histogram': np.bincount(part.ravel(), minlength=15).tolist(),
    }, indent=2))

    # ---- 预览 ----
    def to_rgb(arr):
        if arr.ndim == 2:
            return np.repeat((arr * 255).clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
        return ((arr.transpose(1, 2, 0) * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)

    PART_COLORS = [(232, 92, 92), (240, 166, 72), (245, 222, 96), (176, 220, 90),
                   (98, 200, 140), (86, 196, 202), (96, 152, 228), (140, 118, 220),
                   (204, 104, 200), (232, 110, 156), (150, 112, 84), (120, 160, 110),
                   (110, 130, 190), (190, 160, 120)]
    pv = np.full((SIZE, SIZE, 3), 236, np.uint8)
    for i, c in enumerate(PART_COLORS):
        pv[part == i + 1] = c
    panels = [('normal', to_rgb(normal)), ('human_mask', to_rgb(mask)),
              ('depth', to_rgb(depth_norm)), ('parts', pv),
              ('heatmap(max)', to_rgb(heatmaps(kp, cf).max(0)))]
    strip = np.concatenate([np.concatenate([p, np.full((SIZE, 6, 3), 255, np.uint8)], axis=1)
                            for _, p in panels], axis=1)
    cv2.imwrite(str(out_dir / 'preview.png'), strip[:, :, ::-1])
    print(f'[{args.name}] wrote {out_dir}/conditions.npz + preview.png', flush=True)


if __name__ == '__main__':
    main()
