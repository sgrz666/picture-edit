#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
render_showcase_strips.py
-------------------------
Visual showcase renderer for HIA Dataset v2 (Full Scale).
Picks 3 large-motion training pairs from pairs_train.jsonl, extracts 3D geometry
via SMPLest-X, renders Depth, Surface Normal (nvdiffrast), and 3D DWPose (134 pts),
and composes horizontal side-by-side multimodal comparison strips.

Output location:
  /data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/showcase/
"""

import os
import sys
import json
import shutil
from pathlib import Path
from typing import Dict, Any, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path("/home/shangguanrz/project/pic-edit")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pose_edit.geometry import smplx137_to_dwpose134, render_poseguide
import nvdiffrast.torch as dr

SHOWCASE_DIR = Path("/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/showcase")
SMPLX_PATH = Path("/home/shangguanrz/project/pic-edit/add/tools/SMPLest-X/human_models/human_model_files/smplx/SMPLX_NEUTRAL.npz")
BASE_IMG_DIR = Path("/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/dense_pool/images")

# The 3 chosen large-motion pairs from pairs_train.jsonl
SHOWCASE_PAIRS = [
    {
        "pair_id": "pair1",
        "clip_id": "010634",
        "source_frame_id": "010634_000278",
        "target_frame_id": "010634_000129",
        "body_distance": 1.129,
        "time_gap_sec": 4.97,
        "frame_gap": 149,
        "selection_reason": ["body", "hand_a", "hand_b"],
        "description": "Large full-body pose transformation with dual-hand interaction & dynamic posture change",
        "source_params_path": "/tmp/check_3pairs_smplx/estimator/workflow_150f29d2fd874177/demo/output_frames/workflow_150f29d2fd874177/workflow_150f29d2fd874177_params.pt",
        "target_params_path": "/tmp/check_3pairs_smplx/estimator/workflow_02906071b7384c96/demo/output_frames/workflow_02906071b7384c96/workflow_02906071b7384c96_params.pt",
    },
    {
        "pair_id": "pair2",
        "clip_id": "004536",
        "source_frame_id": "004536_000170",
        "target_frame_id": "004536_000140",
        "body_distance": 1.016,
        "time_gap_sec": 1.00,
        "frame_gap": 30,
        "selection_reason": ["body", "hand_a", "face"],
        "description": "Rapid 1-second burst turning motion (body dist > 1.0) with sharp head & arm repositioning",
        "source_params_path": "/tmp/check_3pairs_smplx/estimator/workflow_7f184da117414883/demo/output_frames/workflow_7f184da117414883/workflow_7f184da117414883_params.pt",
        "target_params_path": "/tmp/check_3pairs_smplx/estimator/workflow_0ba55896b64e41ed/demo/output_frames/workflow_0ba55896b64e41ed/workflow_0ba55896b64e41ed_params.pt",
    },
    {
        "pair_id": "pair3",
        "clip_id": "009786",
        "source_frame_id": "009786_000142",
        "target_frame_id": "009786_000043",
        "body_distance": 0.908,
        "time_gap_sec": 3.30,
        "frame_gap": 99,
        "selection_reason": ["body", "hand_a", "hand_b", "face"],
        "description": "Comprehensive motion spanning body, dual hands, and face with high multi-part dynamic range",
        "source_params_path": "/tmp/check_3pairs_smplx/estimator/workflow_26a04bae9a5347b9/demo/output_frames/workflow_26a04bae9a5347b9/workflow_26a04bae9a5347b9_params.pt",
        "target_params_path": "/tmp/check_3pairs_smplx/estimator/workflow_1f30a3552c0c4fd9/demo/output_frames/workflow_1f30a3552c0c4fd9/workflow_1f30a3552c0c4fd9_params.pt",
    },
]


def get_font(size: int, bold: bool = True):
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf" if bold else "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    ]
    for p in font_candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_dwpose_image(params: Dict[str, Any], width: int, height: int) -> Image.Image:
    focal = params["focal_length_xy"][0].numpy()
    princpt = params["princpt"][0].numpy()
    crop_pts = params["joint_proj_model"][0].numpy()
    crop_w, crop_h = focal * np.array([192 / 5000, 256 / 5000])
    orig_proj = np.stack([
        princpt[0] - crop_w / 2 + crop_pts[:, 0] / 12 * crop_w,
        princpt[1] - crop_h / 2 + crop_pts[:, 1] / 16 * crop_h
    ], axis=1)
    dw134 = smplx137_to_dwpose134(orig_proj)
    return render_poseguide(dw134, (width, height))


def render_depth_and_normal_images(
    params: Dict[str, Any],
    faces_cuda: torch.Tensor,
    faces_np: np.ndarray,
    glctx: dr.RasterizeCudaContext,
    device: torch.device,
    width: int,
    height: int,
) -> Tuple[Image.Image, Image.Image]:
    verts_np = params["mesh_cam"][0].numpy()
    verts = torch.from_numpy(verts_np).to(device=device, dtype=torch.float32).contiguous()
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]

    focal = params["focal_length_xy"][0].numpy()
    princpt = params["princpt"][0].numpy()
    fx, fy = float(focal[0]), float(focal[1])
    cx, cy = float(princpt[0]), float(princpt[1])

    zmin, zmax = float(z.min().item()), float(z.max().item())
    near = max(1e-4, zmin * 0.5)
    far = max(near + 1.0, zmax * 1.5)

    x_clip = (2.0 * fx / width) * x + (2.0 * cx / width - 1.0) * z
    y_clip = (-2.0 * fy / height) * y + (1.0 - 2.0 * cy / height) * z
    A = (far + near) / (far - near)
    B = -2.0 * far * near / (far - near)
    z_clip = A * z + B
    w_clip = z

    clip = torch.stack([x_clip, y_clip, z_clip, w_clip], dim=-1).unsqueeze(0).contiguous()

    # nvdiffrast rasterize
    rast, _ = dr.rasterize(glctx, clip, faces_cuda, resolution=[height, width])
    valid_mask = (rast[0, :, :, 3] > 0)

    # 1. Depth Map
    depth_interp, _ = dr.interpolate(z.view(1, -1, 1).contiguous(), rast, faces_cuda)
    depth_val = depth_interp[0, :, :, 0]
    if valid_mask.any():
        near_val = float(depth_val[valid_mask].min().item())
        far_val = float(depth_val[valid_mask].max().item())
        norm_depth = torch.clamp((far_val - depth_val) / (far_val - near_val + 1e-8) * 255.0, 0, 255)
        depth_t = torch.where(valid_mask, norm_depth, torch.zeros_like(norm_depth)).byte()
    else:
        depth_t = torch.zeros((height, width), dtype=torch.uint8, device=device)

    # Flip along H to align with PIL/OpenCV image coordinate system
    depth_t = torch.flip(depth_t, dims=[0])
    depth_rgb = torch.stack([depth_t, depth_t, depth_t], dim=-1).cpu().numpy()
    depth_img = Image.fromarray(depth_rgb)

    # 2. Surface Normal Map
    v0 = verts[faces_np[:, 0]]
    v1 = verts[faces_np[:, 1]]
    v2 = verts[faces_np[:, 2]]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
    face_normals = torch.nn.functional.normalize(face_normals, dim=-1)
    vertex_normals = torch.zeros_like(verts)
    for k in range(3):
        vertex_normals.index_add_(0, faces_cuda[:, k], face_normals)
    vertex_normals = torch.nn.functional.normalize(vertex_normals, dim=-1)

    normal_interp, _ = dr.interpolate(vertex_normals.unsqueeze(0).contiguous(), rast, faces_cuda)
    normal_val = torch.nn.functional.normalize(normal_interp[0], dim=-1)
    normal_rgb = ((normal_val + 1.0) * 0.5 * 255.0).clamp(0, 255).byte()
    normal_rgb[~valid_mask] = 0
    # Flip along H to align with image coordinate system
    normal_rgb = torch.flip(normal_rgb, dims=[0])
    normal_np = normal_rgb.cpu().numpy()
    normal_img = Image.fromarray(normal_np)

    return depth_img, normal_img


def build_horizontal_strip(
    pair_info: Dict[str, Any],
    modalities_src: Dict[str, Image.Image],
    modalities_tgt: Dict[str, Image.Image],
) -> Image.Image:
    """
    Builds a single horizontal strip containing 8 panels:
      [Source RGB | Source 3D DWPose | Source Depth | Source Normal]
      || (Divider) ||
      [Target RGB | Target 3D DWPose | Target Depth | Target Normal]
    """
    panel_w = 360
    panel_h = 640
    gap = 4
    group_gap = 18
    pad_x = 16
    pad_top = 114
    pad_bottom = 40

    # Total width calculation:
    # Source group: 4 panels + 3 gaps = 4*360 + 3*4 = 1440 + 12 = 1452
    # Target group: 4 panels + 3 gaps = 1452
    # Separator: group_gap = 18
    # Outer pads: pad_x * 2 = 32
    group_w = 4 * panel_w + 3 * gap
    total_w = pad_x + group_w + group_gap + group_w + pad_x
    total_h = pad_top + panel_h + pad_bottom

    # Background canvas
    canvas = Image.new("RGB", (total_w, total_h), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)

    # Fonts
    font_title = get_font(22, bold=True)
    font_group = get_font(18, bold=True)
    font_col = get_font(14, bold=True)
    font_footer = get_font(13, bold=False)

    # 1. Top banner background
    draw.rectangle([(0, 0), (total_w, 42)], fill=(15, 17, 22))
    pair_num = pair_info["pair_id"].upper()
    title_text = (
        f"{pair_num}: Clip {pair_info['clip_id']}  |  "
        f"Body Motion Distance: {pair_info['body_distance']:.3f}  |  "
        f"Time Gap: {pair_info['time_gap_sec']:.2f}s (Δ={pair_info['frame_gap']} frames)  |  "
        f"Reasons: {', '.join(pair_info['selection_reason'])}"
    )
    draw.text((pad_x, 10), title_text, fill=(240, 243, 248), font=font_title)

    # 2. Group Headers (Source vs Target)
    src_x0 = pad_x
    src_x1 = pad_x + group_w
    tgt_x0 = src_x1 + group_gap
    tgt_x1 = tgt_x0 + group_w

    # Source group header bar
    draw.rectangle([(src_x0, 48), (src_x1, 78)], fill=(32, 45, 62))
    draw.text((src_x0 + 12, 53), f"SOURCE FRAME: {pair_info['source_frame_id']} (Reference Input)", fill=(130, 195, 255), font=font_group)

    # Target group header bar
    draw.rectangle([(tgt_x0, 48), (tgt_x1, 78)], fill=(56, 38, 48))
    draw.text((tgt_x0 + 12, 53), f"TARGET FRAME: {pair_info['target_frame_id']} (Target Ground Truth & Conditions)", fill=(255, 160, 180), font=font_group)

    # Vertical group separator line
    sep_x = src_x1 + group_gap // 2
    draw.line([(sep_x, 48), (sep_x, pad_top + panel_h + 8)], fill=(70, 78, 92), width=2)

    # 3. Column Sub-headers & Panel placement
    col_labels_src = [
        ("Source RGB", "RGB Native"),
        ("Source 3D DWPose", "SMPL-X 134 Pts"),
        ("Source Depth", "Metric Camera-Z"),
        ("Source Normal", "Surface Vector"),
    ]
    col_labels_tgt = [
        ("Target RGB", "RGB Ground Truth"),
        ("Target 3D DWPose", "SMPL-X 134 Pts"),
        ("Target Depth", "Metric Camera-Z"),
        ("Target Normal", "Surface Vector"),
    ]

    modalities_order = ["rgb", "dwpose", "depth", "normal"]

    # Place Source panels
    for i, m_key in enumerate(modalities_order):
        px = src_x0 + i * (panel_w + gap)
        py = pad_top
        # Column title
        lbl_main, lbl_sub = col_labels_src[i]
        draw.text((px + 6, 84), lbl_main, fill=(220, 228, 238), font=font_col)
        draw.text((px + 6, 99), lbl_sub, fill=(140, 155, 175), font=get_font(11, bold=False))

        # Panel image
        p_img = modalities_src[m_key].resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(p_img, (px, py))
        # Thin border
        draw.rectangle([(px, py), (px + panel_w - 1, py + panel_h - 1)], outline=(60, 68, 80), width=1)

    # Place Target panels
    for i, m_key in enumerate(modalities_order):
        px = tgt_x0 + i * (panel_w + gap)
        py = pad_top
        # Column title
        lbl_main, lbl_sub = col_labels_tgt[i]
        draw.text((px + 6, 84), lbl_main, fill=(238, 220, 228), font=font_col)
        draw.text((px + 6, 99), lbl_sub, fill=(175, 140, 155), font=get_font(11, bold=False))

        # Panel image
        p_img = modalities_tgt[m_key].resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(p_img, (px, py))
        # Thin border
        draw.rectangle([(px, py), (px + panel_w - 1, py + panel_h - 1)], outline=(60, 68, 80), width=1)

    # 4. Footer Note
    footer_text = (
        f"Feature Notes: {pair_info['description']}  |  "
        "Render Pipeline: SMPLest-X 3D Estimator -> nvdiffrast Camera-space Rasterization (Exact Depth & Normal Alignment)"
    )
    draw.text((pad_x, total_h - 26), footer_text, fill=(150, 160, 175), font=font_footer)

    return canvas


def main():
    print("=" * 70)
    print("HIA Dataset v2 Showcase: Large-Motion Multimodal Strip Renderer")
    print("=" * 70)

    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"CUDA Device: {device}")
    glctx = dr.RasterizeCudaContext(device=device)

    # Load SMPL-X template faces
    assert SMPLX_PATH.exists(), f"SMPL-X template missing: {SMPLX_PATH}"
    model_data = np.load(str(SMPLX_PATH), allow_pickle=True)
    faces_np = model_data["f"].astype(np.int32)
    faces_cuda = torch.from_numpy(faces_np).to(device=device, dtype=torch.int32).contiguous()
    print(f"Loaded SMPL-X Faces: {faces_cuda.shape}")

    rendered_strips = []
    metadata_records = []

    for idx, pair in enumerate(SHOWCASE_PAIRS):
        pair_id = pair["pair_id"]
        clip_id = pair["clip_id"]
        s_id = pair["source_frame_id"]
        t_id = pair["target_frame_id"]

        print(f"\nProcessing [{pair_id.upper()}] Clip {clip_id} ({s_id} -> {t_id})...")
        pair_out_dir = SHOWCASE_DIR / "pairs" / f"{pair_id}_{clip_id}"
        pair_out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Source Modalities
        s_img_path = BASE_IMG_DIR / clip_id / f"{s_id}.png"
        assert s_img_path.exists(), f"Missing source image: {s_img_path}"
        s_rgb = Image.open(s_img_path).convert("RGB")
        sw, sh = s_rgb.size

        s_params = torch.load(pair["source_params_path"], map_location="cpu", weights_only=False)
        shutil.copy2(pair["source_params_path"], pair_out_dir / "source_params.pt")

        print(f"  Rendering Source modalities (resolution {sw}x{sh})...")
        s_dwpose = render_dwpose_image(s_params, sw, sh)
        s_depth, s_normal = render_depth_and_normal_images(s_params, faces_cuda, faces_np, glctx, device, sw, sh)

        # Save individual source modalities
        s_rgb.save(pair_out_dir / "source_rgb.png")
        s_dwpose.save(pair_out_dir / "source_3ddwpose.png")
        s_depth.save(pair_out_dir / "source_depth.png")
        s_normal.save(pair_out_dir / "source_normal.png")

        # 2. Target Modalities
        t_img_path = BASE_IMG_DIR / clip_id / f"{t_id}.png"
        assert t_img_path.exists(), f"Missing target image: {t_img_path}"
        t_rgb = Image.open(t_img_path).convert("RGB")
        tw, th = t_rgb.size

        t_params = torch.load(pair["target_params_path"], map_location="cpu", weights_only=False)
        shutil.copy2(pair["target_params_path"], pair_out_dir / "target_params.pt")

        print(f"  Rendering Target modalities (resolution {tw}x{th})...")
        t_dwpose = render_dwpose_image(t_params, tw, th)
        t_depth, t_normal = render_depth_and_normal_images(t_params, faces_cuda, faces_np, glctx, device, tw, th)

        # Save individual target modalities
        t_rgb.save(pair_out_dir / "target_rgb.png")
        t_dwpose.save(pair_out_dir / "target_3ddwpose.png")
        t_depth.save(pair_out_dir / "target_depth.png")
        t_normal.save(pair_out_dir / "target_normal.png")

        # 3. Build Horizontal Strip for this pair
        print("  Composing horizontal multimodal strip...")
        modalities_src = {"rgb": s_rgb, "dwpose": s_dwpose, "depth": s_depth, "normal": s_normal}
        modalities_tgt = {"rgb": t_rgb, "dwpose": t_dwpose, "depth": t_depth, "normal": t_normal}

        strip = build_horizontal_strip(pair, modalities_src, modalities_tgt)
        strip_path = pair_out_dir / f"{pair_id}_horizontal_strip.png"
        strip.save(strip_path)
        # Also save to main showcase dir for easy access
        strip.save(SHOWCASE_DIR / f"{pair_id}_horizontal_strip.png")
        rendered_strips.append(strip)
        print(f"  -> Saved single strip: {strip_path} (size: {strip.size})")

        metadata_records.append({
            "pair_info": pair,
            "source_dimensions": [sw, sh],
            "target_dimensions": [tw, th],
            "strip_path": str(strip_path),
            "pair_dir": str(pair_out_dir),
        })

    # 4. Build Master Composite Image (Stacking all 3 pairs vertically)
    print("\nBuilding Master Composite Showcase Image...")
    sw, sh = rendered_strips[0].size
    master_pad_top = 80
    master_gap = 20
    master_pad_bottom = 24
    master_w = sw
    master_h = master_pad_top + len(rendered_strips) * sh + (len(rendered_strips) - 1) * master_gap + master_pad_bottom

    master_canvas = Image.new("RGB", (master_w, master_h), (12, 14, 18))
    m_draw = ImageDraw.Draw(master_canvas)

    # Master Title Banner
    m_draw.rectangle([(0, 0), (master_w, master_pad_top - 6)], fill=(18, 22, 28))
    font_master_title = get_font(28, bold=True)
    font_master_sub = get_font(15, bold=False)

    m_draw.text(
        (24, 14),
        "HIA Dataset v2 (Full Scale) — Large-Motion Training Pairs & Multimodal Control Showcase",
        fill=(255, 255, 255),
        font=font_master_title,
    )
    m_draw.text(
        (24, 50),
        "Dense Quality-Gated Pool | SMPLest-X 3D Mesh & Camera Fitting | nvdiffrast Screen-Space Depth & Normal Rasterization | 134-pt Whole-Body Pose",
        fill=(160, 180, 205),
        font=font_master_sub,
    )

    for idx, strip in enumerate(rendered_strips):
        sy = master_pad_top + idx * (sh + master_gap)
        master_canvas.paste(strip, (0, sy))

    master_path = SHOWCASE_DIR / "hia_training_showcase_3pairs_large_motion.png"
    master_canvas.save(master_path, quality=95)
    print(f"-> Successfully saved master showcase: {master_path} (size: {master_canvas.size})")

    # 5. Save metadata json
    meta_path = SHOWCASE_DIR / "hia_training_showcase_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2, ensure_ascii=False)
    print(f"-> Saved metadata: {meta_path}")

    print("\nAll done! Showcase generated successfully.")


if __name__ == "__main__":
    main()
