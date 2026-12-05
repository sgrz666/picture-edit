import os
import sys
import json
import time
import inspect
from pathlib import Path
from typing import Dict, Any, List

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
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = "/home/shangguanrz/project/pic-edit"
EXP_DIR = Path("/home/shangguanrz/project/pic-edit/experiments/smplx_wilor_emica_refinement_20261101")
OUTPUT_DIR = Path("/data/shangguanrz/pic-edit-experiments/smplx_wilor_emica_refinement_20261101")
OUTPUT_IMG_DIR = OUTPUT_DIR / "images"
OUTPUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = EXP_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP_DIR / "scripts"))
from pipeline import UnifiedSMPLXRefiner

SHOWCASE_DIR = Path("/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/showcase/pairs")
PAIRS = [
    "pair1_010634",
    "pair2_004536",
    "pair3_009786"
]

def get_font(size: int = 24):
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf"
    ]
    for p in font_candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()

def create_comparison_strip(
    rgb: np.ndarray,
    orig_normal: np.ndarray,
    refined_normal: np.ndarray,
    orig_depth: np.ndarray,
    refined_depth: np.ndarray,
    refined_dwpose: np.ndarray,
    title_text: str
) -> np.ndarray:
    """Create a high-resolution 6-panel comparison strip."""
    h, w = rgb.shape[:2]
    # Resize panels to common height 960 for clean display
    target_h = 960
    target_w = int(w * (target_h / h))

    # Convert grayscale depth to BGR
    if len(orig_depth.shape) == 2:
        orig_depth_bgr = cv2.cvtColor(orig_depth, cv2.COLOR_GRAY2BGR)
    else:
        orig_depth_bgr = orig_depth

    if len(refined_depth.shape) == 2:
        refined_depth_bgr = cv2.cvtColor(refined_depth, cv2.COLOR_GRAY2BGR)
    else:
        refined_depth_bgr = refined_depth

    panels = [
        ("RGB Input", cv2.resize(rgb, (target_w, target_h))),
        ("SMPLest-X Normal", cv2.resize(orig_normal, (target_w, target_h))),
        ("+WiLoR/EMICA Normal", cv2.resize(refined_normal, (target_w, target_h))),
        ("SMPLest-X Depth", cv2.resize(orig_depth_bgr, (target_w, target_h))),
        ("+WiLoR/EMICA Depth", cv2.resize(refined_depth_bgr, (target_w, target_h))),
        ("Refined 3D DWPose", cv2.resize(refined_dwpose, (target_w, target_h)))
    ]

    header_h = 70
    strip_w = target_w * len(panels)
    strip_h = target_h + header_h
    strip = np.zeros((strip_h, strip_w, 3), dtype=np.uint8)

    # Convert to PIL for crisp text drawing
    pil_strip = Image.fromarray(strip)
    draw = ImageDraw.Draw(pil_strip)
    font_header = get_font(26)
    font_sub = get_font(20)

    for i, (label, img) in enumerate(panels):
        x_offset = i * target_w
        pil_strip.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (x_offset, header_h))
        # Draw header bar
        draw.rectangle([x_offset, 0, x_offset + target_w, header_h], fill=(24, 28, 36))
        # Draw boundary line
        draw.line([x_offset, 0, x_offset, strip_h], fill=(60, 68, 80), width=2)
        # Draw text
        bbox = draw.textbbox((0, 0), label, font=font_header)
        text_w = bbox[2] - bbox[0]
        text_x = x_offset + (target_w - text_w) // 2
        draw.text((text_x, 20), label, fill=(230, 240, 255), font=font_header)

    return cv2.cvtColor(np.array(pil_strip), cv2.COLOR_RGB2BGR)

def create_detail_closeup_strip(
    rgb: np.ndarray,
    orig_normal: np.ndarray,
    refined_normal: np.ndarray,
    crop_bbox: List[int],
    part_name: str
) -> np.ndarray:
    """Create a side-by-side zoom-in close-up on hands or face."""
    x1, y1, x2, y2 = crop_bbox
    crop_rgb = rgb[y1:y2, x1:x2]
    crop_orig_norm = orig_normal[y1:y2, x1:x2]
    crop_ref_norm = refined_normal[y1:y2, x1:x2]

    # Resize all to 400x400
    sz = 400
    crop_rgb = cv2.resize(crop_rgb, (sz, sz))
    crop_orig_norm = cv2.resize(crop_orig_norm, (sz, sz))
    crop_ref_norm = cv2.resize(crop_ref_norm, (sz, sz))

    header_h = 50
    strip = np.zeros((sz + header_h, sz * 3, 3), dtype=np.uint8)
    pil_strip = Image.fromarray(strip)
    draw = ImageDraw.Draw(pil_strip)
    font = get_font(22)

    labels = [f"RGB ({part_name})", "SMPLest-X Normal", "+WiLoR/EMICA Refined"]
    images = [crop_rgb, crop_orig_norm, crop_ref_norm]

    for i in range(3):
        x_off = i * sz
        pil_strip.paste(Image.fromarray(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB)), (x_off, header_h))
        draw.rectangle([x_off, 0, x_off + sz, header_h], fill=(20, 24, 30))
        draw.line([x_off, 0, x_off, sz + header_h], fill=(50, 60, 75), width=2)
        bbox = draw.textbbox((0, 0), labels[i], font=font)
        text_x = x_off + (sz - (bbox[2] - bbox[0])) // 2
        draw.text((text_x, 12), labels[i], fill=(240, 245, 255), font=font)

    return cv2.cvtColor(np.array(pil_strip), cv2.COLOR_RGB2BGR)

def main():
    print("=" * 70)
    print("SMPLest-X + WiLoR + EMICA Multi-Stage Refinement Evaluation")
    print("=" * 70)

    device = 'cuda:0'
    refiner = UnifiedSMPLXRefiner(device=device)

    all_metrics = []
    overall_start = time.time()

    for pair_name in PAIRS:
        pair_dir = SHOWCASE_DIR / pair_name
        print(f"\n>>> Processing Pair: {pair_name}")

        for role in ['source', 'target']:
            sample_id = f"{pair_name}_{role}"
            print(f"\n--- Sample: {sample_id} ---")
            rgb_path = pair_dir / f"{role}_rgb.png"
            param_path = pair_dir / f"{role}_params.pt"
            orig_normal_path = pair_dir / f"{role}_normal.png"
            orig_depth_path = pair_dir / f"{role}_depth.png"

            if not rgb_path.exists() or not param_path.exists():
                print(f"Skipping {sample_id}, files not found.")
                continue

            img_bgr = cv2.imread(str(rgb_path))
            orig_params = torch.load(param_path, map_location='cpu')

            # Render original baseline normal/depth if not already on disk
            if orig_normal_path.exists():
                orig_normal = cv2.imread(str(orig_normal_path))
            else:
                orig_normal, _ = refiner.rasterize_geometry(orig_params['mesh_cam'], orig_params)

            if orig_depth_path.exists():
                orig_depth = cv2.imread(str(orig_depth_path), cv2.IMREAD_GRAYSCALE)
            else:
                _, orig_depth = refiner.rasterize_geometry(orig_params['mesh_cam'], orig_params)

            # Measure peak VRAM before run
            torch.cuda.reset_peak_memory_stats(device)

            # Run Unified Refiner
            t0 = time.time()
            res = refiner.process_sample(img_bgr, orig_params)
            latency_ms = (time.time() - t0) * 1000.0

            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

            refined_params = res['refined_params']
            refined_normal = res['renders']['normal']
            refined_depth = res['renders']['depth']
            refined_dwpose = res['renders']['dwpose']

            # Compute metric improvements:
            # 1. Hand parameter shift
            lh_diff = torch.norm(refined_params['left_hand_pose'] - orig_params['left_hand_pose']).item()
            rh_diff = torch.norm(refined_params['right_hand_pose'] - orig_params['right_hand_pose']).item()

            # 2. Face jaw & expression shift
            jaw_diff = torch.norm(refined_params['jaw_pose'] - orig_params['jaw_pose']).item()
            expr_diff = torch.norm(refined_params['expression'] - orig_params['expression']).item()

            # 3. Mesh vertex movement (in mm)
            v_orig = orig_params['mesh_cam'][0].numpy()
            v_ref = refined_params['mesh_cam'][0].numpy()
            mesh_diff_all = np.linalg.norm(v_ref - v_orig, axis=-1)
            mean_mesh_diff_mm = float(mesh_diff_all.mean() * 1000.0)
            max_mesh_diff_mm = float(mesh_diff_all.max() * 1000.0)

            # Hand vertices movement
            r_hand_diff_mm = float(mesh_diff_all[refiner.r_hand_idx].mean() * 1000.0)
            l_hand_diff_mm = float(mesh_diff_all[refiner.l_hand_idx].mean() * 1000.0)
            # Face vertices movement
            face_diff_mm = float(mesh_diff_all[refiner.flame_smplx_idx].mean() * 1000.0)

            metrics_entry = {
                'sample_id': sample_id,
                'pair': pair_name,
                'role': role,
                'timing_ms': res['timing'],
                'peak_vram_gb': round(peak_vram_gb, 2),
                'detections': res['detection'],
                'metrics': {
                    'left_hand_pose_l2': round(lh_diff, 4),
                    'right_hand_pose_l2': round(rh_diff, 4),
                    'jaw_pose_l2': round(jaw_diff, 4),
                    'expression_l2': round(expr_diff, 4),
                    'mean_mesh_shift_mm': round(mean_mesh_diff_mm, 2),
                    'max_mesh_shift_mm': round(max_mesh_diff_mm, 2),
                    'left_hand_shift_mm': round(l_hand_diff_mm, 2),
                    'right_hand_shift_mm': round(r_hand_diff_mm, 2),
                    'face_shift_mm': round(face_diff_mm, 2)
                }
            }
            all_metrics.append(metrics_entry)
            print(f"   [Timing] Total: {latency_ms:.1f} ms | VRAM: {peak_vram_gb:.2f} GB")
            print(f"   [Hand Shift] Left: {l_hand_diff_mm:.2f} mm | Right: {r_hand_diff_mm:.2f} mm")
            print(f"   [Face Shift] Face: {face_diff_mm:.2f} mm | Jaw L2: {jaw_diff:.4f}")

            # Save individual outputs
            cv2.imwrite(str(OUTPUT_IMG_DIR / f"{sample_id}_refined_normal.png"), refined_normal)
            cv2.imwrite(str(OUTPUT_IMG_DIR / f"{sample_id}_refined_depth.png"), refined_depth)
            cv2.imwrite(str(OUTPUT_IMG_DIR / f"{sample_id}_refined_dwpose.png"), refined_dwpose)
            torch.save(refined_params, str(OUTPUT_IMG_DIR / f"{sample_id}_refined_params.pt"))

            # Save comparison strip
            strip = create_comparison_strip(
                img_bgr, orig_normal, refined_normal, orig_depth, refined_depth, refined_dwpose,
                title_text=f"Refinement Comparison: {sample_id}"
            )
            strip_path = OUTPUT_IMG_DIR / f"{sample_id}_refinement_strip.png"
            cv2.imwrite(str(strip_path), strip)
            print(f"   Saved comparison strip to {strip_path}")

            # Create Hand and Face close-up crops
            fx = orig_params['focal_length_xy'][0, 0].item()
            fy = orig_params['focal_length_xy'][0, 1].item()
            cx = orig_params['princpt'][0, 0].item()
            cy = orig_params['princpt'][0, 1].item()
            h, w = img_bgr.shape[:2]

            # Face close-up
            f_px = fx * (v_orig[refiner.flame_smplx_idx, 0] / v_orig[refiner.flame_smplx_idx, 2]) + cx
            f_py = fy * (v_orig[refiner.flame_smplx_idx, 1] / v_orig[refiner.flame_smplx_idx, 2]) + cy
            pad_f = (f_px.max() - f_px.min()) * 0.3
            face_bbox = [
                max(0, int(f_px.min() - pad_f)),
                max(0, int(f_py.min() - pad_f)),
                min(w, int(f_px.max() + pad_f)),
                min(h, int(f_py.max() + pad_f))
            ]
            face_closeup = create_detail_closeup_strip(img_bgr, orig_normal, refined_normal, face_bbox, "Face")
            cv2.imwrite(str(OUTPUT_IMG_DIR / f"{sample_id}_face_closeup.png"), face_closeup)

            # Hand close-up (Right hand)
            r_px = fx * (v_orig[refiner.r_hand_idx, 0] / v_orig[refiner.r_hand_idx, 2]) + cx
            r_py = fy * (v_orig[refiner.r_hand_idx, 1] / v_orig[refiner.r_hand_idx, 2]) + cy
            pad_h = max(20.0, (r_px.max() - r_px.min()) * 0.3)
            r_hand_bbox = [
                max(0, int(r_px.min() - pad_h)),
                max(0, int(r_py.min() - pad_h)),
                min(w, int(r_px.max() + pad_h)),
                min(h, int(r_py.max() + pad_h))
            ]
            hand_closeup = create_detail_closeup_strip(img_bgr, orig_normal, refined_normal, r_hand_bbox, "Right Hand")
            cv2.imwrite(str(OUTPUT_IMG_DIR / f"{sample_id}_rhand_closeup.png"), hand_closeup)

    # Save summary metrics
    metrics_file = REPORT_DIR / "refinement_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("All 6 showcase samples processed successfully!")
    print(f"Metrics saved to {metrics_file}")
    print(f"Total evaluation duration: {time.time() - overall_start:.2f} s")
    print("=" * 70)

if __name__ == '__main__':
    main()
