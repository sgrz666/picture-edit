#!/usr/bin/env python3
"""
Step 1 of Mask Probe:
Generate and visually audit SAM (Segment Anything Model) masks for 4 selected extreme/typical frames.
Uses the official SAM ViT-H checkpoint from PromptHMR.
"""
import os
import sys
import json
import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Add PromptHMR to sys.path
sys.path.insert(0, "/data/shangguanrz/models/two-man/M1_PromptHMR/PromptHMR")
from segment_anything import sam_model_registry, SamPredictor

SAM_CKPT = "/data/shangguanrz/models/two-man/M1_PromptHMR/PromptHMR/data/pretrain/sam_vit_h_4b8939.pth"
OUT_DIR = Path("/data/shangguanrz/pic-edit-experiments/mete-test/hi4d-prompthmr-comparison-20261106/mask-probe-v1")
MASKS_DIR = OUT_DIR / "sam_masks"
RECORDS_JSON = "/tmp/all_6_records.json" if os.path.exists("/tmp/all_6_records.json") else "/tmp/probe_records.json"


def draw_box(draw, box, color, label=""):
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    if label:
        draw.text((x1 + 4, y1 + 4), label, fill=color)


def create_mask_overlay(image_rgb, p0_mask, p1_mask, boxes):
    H, W, _ = image_rgb.shape
    # Panel 1: Original with boxes
    p1_img = Image.fromarray(image_rgb.copy())
    draw1 = ImageDraw.Draw(p1_img)
    draw_box(draw1, boxes[0], "lime", "Person 0")
    draw_box(draw1, boxes[1], "orange", "Person 1")

    # Panel 2: P0 Mask overlay (Cyan: 0, 200, 255)
    overlay2 = image_rgb.copy().astype(np.float32)
    m0 = p0_mask > 0
    overlay2[m0] = overlay2[m0] * 0.4 + np.array([0, 200, 255], dtype=np.float32) * 0.6
    p2_img = Image.fromarray(np.clip(overlay2, 0, 255).astype(np.uint8))
    draw2 = ImageDraw.Draw(p2_img)
    draw_box(draw2, boxes[0], "lime", "P0 Box + SAM Mask")

    # Panel 3: P1 Mask overlay (Magenta: 255, 40, 150)
    overlay3 = image_rgb.copy().astype(np.float32)
    m1 = p1_mask > 0
    overlay3[m1] = overlay3[m1] * 0.4 + np.array([255, 40, 150], dtype=np.float32) * 0.6
    p3_img = Image.fromarray(np.clip(overlay3, 0, 255).astype(np.uint8))
    draw3 = ImageDraw.Draw(p3_img)
    draw_box(draw3, boxes[1], "orange", "P1 Box + SAM Mask")

    # Panel 4: Combined multi-class overlay
    # P0 only: Cyan, P1 only: Magenta, Overlap: Bright Yellow (255, 255, 0)
    overlay4 = image_rgb.copy().astype(np.float32)
    inter = m0 & m1
    p0_only = m0 & (~inter)
    p1_only = m1 & (~inter)

    overlay4[p0_only] = overlay4[p0_only] * 0.45 + np.array([0, 180, 255], dtype=np.float32) * 0.55
    overlay4[p1_only] = overlay4[p1_only] * 0.45 + np.array([255, 50, 150], dtype=np.float32) * 0.55
    overlay4[inter] = overlay4[inter] * 0.2 + np.array([255, 255, 0], dtype=np.float32) * 0.8
    p4_img = Image.fromarray(np.clip(overlay4, 0, 255).astype(np.uint8))
    draw4 = ImageDraw.Draw(p4_img)
    draw4.text((10, 10), "Cyan=P0, Magenta=P1, Yellow=Overlap", fill="yellow")

    # Assemble 4 panels side by side
    total_w = W * 4
    strip = Image.new("RGB", (total_w, H))
    strip.paste(p1_img, (0, 0))
    strip.paste(p2_img, (W, 0))
    strip.paste(p3_img, (W * 2, 0))
    strip.paste(p4_img, (W * 3, 0))
    return strip


def main():
    MASKS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RECORDS_JSON, "r", encoding="utf-8") as f:
        records = json.load(f)

    print(f"Loading SAM model from {SAM_CKPT}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    print("SAM initialized successfully.")

    audit_summary = []
    strips = []

    for r in records:
        fid = r["id"]
        cat = r["category"]
        img_path = r["image"]
        boxes = np.array(r["boxes"], dtype=np.float32)

        npz_dest = MASKS_DIR / f"{fid}_masks.npz"
        strip_dest = MASKS_DIR / f"{fid}_sam_overlay.png"

        if npz_dest.is_file() and strip_dest.is_file():
            print(f"Skipping already computed SAM mask for {fid} ({cat})")
            continue

        print(f"\nProcessing frame {fid} ({cat}) from {img_path}...")
        img_pil = Image.open(img_path).convert("RGB")
        img_np = np.array(img_pil)
        H, W, _ = img_np.shape

        # Run SAM
        predictor.set_image(img_np, image_format="RGB")
        bb_tensor = torch.tensor(boxes[:, :4], dtype=torch.float32, device=device)
        transformed_boxes = predictor.transform.apply_boxes_torch(bb_tensor, (H, W))

        with torch.inference_mode(), torch.amp.autocast("cuda"):
            masks, scores, logits = predictor.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=False,
            )

        masks_np = masks.squeeze(1).cpu().numpy().astype(bool) # shape (2, H, W)
        scores_np = scores.cpu().numpy().flatten().tolist()

        m0 = masks_np[0]
        m1 = masks_np[1]
        area_0 = int(m0.sum())
        area_1 = int(m1.sum())
        inter_area = int((m0 & m1).sum())
        union_area = int((m0 | m1).sum())
        iou = float(inter_area / union_area) if union_area > 0 else 0.0

        print(f"  P0 mask area: {area_0} px ({area_0 / (H*W) * 100:.2f}%), score={scores_np[0]:.4f}")
        print(f"  P1 mask area: {area_1} px ({area_1 / (H*W) * 100:.2f}%), score={scores_np[1]:.4f}")
        print(f"  Overlap conflict area: {inter_area} px ({inter_area / (H*W) * 100:.2f}%), Overlap/Union IoU: {iou:.4f}")

        # Save masks.npz
        npz_dest = MASKS_DIR / f"{fid}_masks.npz"
        np.savez_compressed(npz_dest, masks=masks_np, scores=scores_np, boxes=boxes)

        # Generate overlay strip
        strip = create_mask_overlay(img_np, m0, m1, boxes)
        strip_dest = MASKS_DIR / f"{fid}_sam_overlay.png"
        strip.save(strip_dest, optimize=True)
        strips.append((fid, cat, strip))

        audit_summary.append({
            "id": fid,
            "category": cat,
            "image": img_path,
            "image_size": [W, H],
            "sam_scores": scores_np,
            "p0_area_px": area_0,
            "p1_area_px": area_1,
            "overlap_area_px": inter_area,
            "overlap_to_union_ratio": iou,
            "masks_npz": str(npz_dest),
            "overlay_png": str(strip_dest),
        })

    # Create summary collage
    if strips:
        sw, sh = strips[0][2].size
        collage = Image.new("RGB", (sw, sh * len(strips)))
        for idx, (fid, cat, s) in enumerate(strips):
            collage.paste(s, (0, idx * sh))
        collage_dest = MASKS_DIR / "summary_sam_masks_4frames.png"
        collage.save(collage_dest, optimize=True)
        print(f"\nSaved 4-frame SAM collage to: {collage_dest}")

    # Save audit json
    audit_json_path = MASKS_DIR / "sam_audit.json"
    with open(audit_json_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2, ensure_ascii=False)
    print(f"Saved audit summary to: {audit_json_path}")


if __name__ == "__main__":
    main()
