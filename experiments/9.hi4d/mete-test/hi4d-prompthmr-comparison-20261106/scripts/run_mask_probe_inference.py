#!/usr/bin/env python3
"""
Step 2 of Mask Probe:
Run PromptHMR inference on the 4 probe frames across 3 arms:
  - interaction (baseline: interaction=True, masks=None)
  - interaction_mask (interaction=True, masks=SAM)
  - box_mask (interaction=False, masks=SAM)
Also pulls box_only from more48-v1 for reference.
Computes vertex displacement and inter-person minimum distance (penetration proxy).
"""
import os
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/hi4d-prompthmr-comparison-20261106/scripts")
import contracts
from run_prompthmr import load_model, BODY12_OPENPOSE

CONFIG_PATH = "/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/hi4d-prompthmr-comparison-20261106/data/config.json"
PROBE_DIR = Path("/data/shangguanrz/pic-edit-experiments/mete-test/hi4d-prompthmr-comparison-20261106/mask-probe-v1")
MASKS_DIR = PROBE_DIR / "sam_masks"
RECORDS_JSON = "/tmp/all_6_records.json" if os.path.exists("/tmp/all_6_records.json") else "/tmp/probe_records.json"
MORE48_DIR = Path("/data/shangguanrz/pic-edit-experiments/mete-test/hi4d-prompthmr-comparison-20261106/more48-v1")


def numpy(value):
    return value.detach().float().cpu().numpy()


def run_single(model, record, interaction, masks, config, arm_dest):
    from prompt_hmr.models.inference import prepare_batch
    image = np.asarray(Image.open(record['image']).convert('RGB'))
    
    # inputs
    inputs = [{
        'image_cv': image,
        'boxes': torch.tensor(record['boxes'], dtype=torch.float32),
        'cam_int': torch.tensor(record['K'], dtype=torch.float32)[None],
        'text': None,
        'masks': masks
    }]
    
    batch = prepare_batch(inputs, img_size=config['image_size'], interaction=interaction)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast('cuda'):
        output = model(batch, use_mean_hands=config['use_mean_hands'])[0]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    
    arrays = {key: numpy(output[key]) for key in
              ['pose', 'betas', 'transl', 'rotmat', 'vertices', 'body_joints', 'body_joints2d', 'cam_int']}
    
    scale = float(batch[0]['image_scale'])
    offset = np.asarray(batch[0]['image_offset'], float)
    returned_xy = contracts.model_to_original(arrays['body_joints2d'], scale, offset)
    direct_xy = contracts.project(arrays['body_joints'], record['K'])
    model_xy = contracts.project(arrays['body_joints'], arrays['cam_int'][0])
    xy = contracts.model_to_original(model_xy, scale, offset)
    
    left_hand = numpy(model.smplx.hands_mean[:, :15]).repeat(2, axis=0)
    right_hand = numpy(model.smplx.hands_mean[:, 15:]).repeat(2, axis=0)
    
    arrays.update(
        faces=np.asarray(model.smplx.faces, dtype=np.int32),
        original_K=np.asarray(record['K']),
        boxes=np.asarray(record['boxes']),
        image_scale=np.asarray(scale),
        image_offset=offset,
        left_hand_rotmat=left_hand,
        right_hand_rotmat=right_hand,
        body_joints2d_original=direct_xy,
        body_joints2d_original_model_output=returned_xy,
        body12_xy_original=direct_xy[:, BODY12_OPENPOSE],
        body12_xyz=arrays['body_joints'][:, BODY12_OPENPOSE]
    )
    
    arm_dest.mkdir(parents=True, exist_ok=True)
    npz_path = arm_dest / 'geometry.npz'
    with npz_path.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
        
    result = {
        'id': record['id'],
        'status': 'ok',
        'interaction': interaction,
        'has_mask': masks is not None,
        'elapsed_sec': elapsed,
        'vertices_shape': list(arrays['vertices'].shape)
    }
    with (arm_dest / 'result.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    return arrays


def compute_interperson_min_dist(verts):
    # verts: (2, 10475, 3)
    p0 = verts[0]
    p1 = verts[1]
    # Sample 1000 vertices for fast robust distance checking
    idx = np.linspace(0, len(p0) - 1, 1000, dtype=int)
    dists = np.linalg.norm(p0[idx, None, :] - p1[None, idx, :], axis=-1)
    min_dist_mm = float(dists.min()) * 1000
    mean_top10_dist_mm = float(np.partition(dists.flatten(), 10)[:10].mean()) * 1000
    return min_dist_mm, mean_top10_dist_mm


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(RECORDS_JSON, "r", encoding="utf-8") as f:
        records = json.load(f)

    print("Loading PromptHMR model...")
    model, metadata = load_model(config)
    print("PromptHMR model loaded successfully.")

    arms = [
        ("interaction", True, False),       # Arm 1: interaction baseline
        ("interaction_mask", True, True),   # Arm 2: interaction + SAM mask
        ("box_mask", False, True),          # Arm 3: box + SAM mask
    ]

    probe_metrics = []

    for r in records:
        fid = r["id"]
        cat = r["category"]
        print(f"\n================ Running Frame {fid} ({cat}) ================")
        
        # Load SAM masks
        masks_npz = np.load(MASKS_DIR / f"{fid}_masks.npz")
        sam_masks_np = masks_npz["masks"] # (2, H, W) bool
        sam_masks_tensor = torch.tensor(sam_masks_np, dtype=torch.bool)
        
        arm_outputs = {}
        for arm_name, inter_flag, mask_flag in arms:
            dest = PROBE_DIR / arm_name / fid
            if (dest / "geometry.npz").is_file():
                print(f"  --> Loading existing geometry for arm: {arm_name} ({fid})...")
                arm_outputs[arm_name] = dict(np.load(dest / "geometry.npz"))
            else:
                m_input = sam_masks_tensor if mask_flag else None
                print(f"  --> Running arm: {arm_name} (interaction={inter_flag}, mask={mask_flag})...")
                out_arrays = run_single(model, r, inter_flag, m_input, config, dest)
                arm_outputs[arm_name] = out_arrays
            
        # Also load box-only from more48-v1 for full 4-arm comparison
        box_only_path = MORE48_DIR / "box-only" / fid / "geometry.npz"
        v_box = np.load(box_only_path)["vertices"]
        v_int = arm_outputs["interaction"]["vertices"]
        v_int_mask = arm_outputs["interaction_mask"]["vertices"]
        v_box_mask = arm_outputs["box_mask"]["vertices"]
        
        # 1. Displacement: interaction vs interaction_mask (the core question: does mask change interaction?)
        d_int_vs_intmask = float(np.linalg.norm(v_int_mask - v_int, axis=-1).mean()) * 1000
        d_p0_int_vs_intmask = float(np.linalg.norm(v_int_mask[0] - v_int[0], axis=-1).mean()) * 1000
        d_p1_int_vs_intmask = float(np.linalg.norm(v_int_mask[1] - v_int[1], axis=-1).mean()) * 1000
        
        # 2. Displacement: box_only vs box_mask (does mask help box-only?)
        d_box_vs_boxmask = float(np.linalg.norm(v_box_mask - v_box, axis=-1).mean()) * 1000
        
        # 3. Displacement: box_only vs interaction (baseline interaction gain)
        d_box_vs_int = float(np.linalg.norm(v_int - v_box, axis=-1).mean()) * 1000
        
        # 4. Displacement: box_only vs interaction_mask (total combined shift)
        d_box_vs_intmask = float(np.linalg.norm(v_int_mask - v_box, axis=-1).mean()) * 1000

        # 5. Inter-person contact distance & penetration proxy
        min_d_box, top10_box = compute_interperson_min_dist(v_box)
        min_d_int, top10_int = compute_interperson_min_dist(v_int)
        min_d_intmask, top10_intmask = compute_interperson_min_dist(v_int_mask)
        min_d_boxmask, top10_boxmask = compute_interperson_min_dist(v_box_mask)

        print(f"  [Displacements (mm)]")
        print(f"    Interaction Shift (box -> int)          : {d_box_vs_int:.2f} mm")
        print(f"    Mask Shift on Interaction (int -> int+mask): {d_int_vs_intmask:.2f} mm (p0: {d_p0_int_vs_intmask:.2f}, p1: {d_p1_int_vs_intmask:.2f})")
        print(f"    Mask Shift on Box-Only (box -> box+mask): {d_box_vs_boxmask:.2f} mm")
        print(f"    Total Shift (box -> int+mask)           : {d_box_vs_intmask:.2f} mm")
        print(f"  [Inter-person Min Distance (mm)]")
        print(f"    box-only        : min={min_d_box:.2f} mm, top10_mean={top10_box:.2f} mm")
        print(f"    interaction     : min={min_d_int:.2f} mm, top10_mean={top10_int:.2f} mm")
        print(f"    interaction+mask: min={min_d_intmask:.2f} mm, top10_mean={top10_intmask:.2f} mm")
        print(f"    box+mask        : min={min_d_boxmask:.2f} mm, top10_mean={top10_boxmask:.2f} mm")
        
        probe_metrics.append({
            "id": fid,
            "category": cat,
            "displacement_box_to_int_mm": d_box_vs_int,
            "displacement_int_to_intmask_mm": d_int_vs_intmask,
            "displacement_p0_int_to_intmask_mm": d_p0_int_vs_intmask,
            "displacement_p1_int_to_intmask_mm": d_p1_int_vs_intmask,
            "displacement_box_to_boxmask_mm": d_box_vs_boxmask,
            "displacement_box_to_intmask_mm": d_box_vs_intmask,
            "interperson_min_dist_mm": {
                "box_only": min_d_box,
                "interaction": min_d_int,
                "interaction_mask": min_d_intmask,
                "box_mask": min_d_boxmask
            },
            "interperson_top10_mean_dist_mm": {
                "box_only": top10_box,
                "interaction": top10_int,
                "interaction_mask": top10_intmask,
                "box_mask": top10_boxmask
            }
        })

    report_path = PROBE_DIR / "mask_probe_metrics.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(probe_metrics, f, indent=2)
    print(f"\nAll 4 frames evaluated! Metrics saved to: {report_path}")


if __name__ == "__main__":
    main()
