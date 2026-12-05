#!/usr/bin/env python3
"""
Step 3 of Mask Probe:
Render 6-column comparative visualization strips:
  Col 1: RGB Image + Detection Boxes
  Col 2: SAM Mask Overlay (P0 Cyan, P1 Magenta, Overlap Yellow)
  Col 3: Box-Only Mesh (Interaction=False, Mask=None)
  Col 4: Interaction Mesh (Interaction=True, Mask=None)
  Col 5: Interaction + Mask Mesh (Interaction=True, Mask=SAM)
  Col 6: Interaction + Mask Surface Normal Map
"""
import os
import sys
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROBE_DIR = Path("/data/shangguanrz/pic-edit-experiments/mete-test/hi4d-prompthmr-comparison-20261106/mask-probe-v1")
MORE48_DIR = Path("/data/shangguanrz/pic-edit-experiments/mete-test/hi4d-prompthmr-comparison-20261106/more48-v1")
FIGS_DIR = PROBE_DIR / "figures"
MASKS_DIR = PROBE_DIR / "sam_masks"
RECORDS_JSON = "/tmp/probe_records.json"
METRICS_JSON = PROBE_DIR / "mask_probe_metrics.json"

# Person colors: Person 0 = Blue RGB(22, 156, 255), Person 1 = Orange RGB(255, 135, 37)
COLORS = np.array([
    [22, 156, 255],
    [255, 135, 37],
], dtype=np.uint8)


def get_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def rasterize(vertices, faces, K, width, height):
    depth = np.full((height, width), np.inf, dtype=np.float64)
    ns_image = np.zeros((height, width, 3), dtype=np.float32)
    owners = np.full((height, width), -1, dtype=np.int8)

    for person, verts in enumerate(vertices):
        triangles = verts[faces]
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = np.zeros_like(verts)
        for j in range(3):
            np.add.at(normals, faces[:, j], cross)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

        uv = verts @ K.T
        uv = uv[:, :2] / uv[:, 2:]

        for face in faces:
            xy = uv[face]
            z = verts[face, 2]
            if z.min() <= 0:
                continue

            low = np.maximum(np.floor(xy.min(0)).astype(int), [0, 0])
            high = np.minimum(np.ceil(xy.max(0)).astype(int), [width - 1, height - 1])
            if (low > high).any():
                continue

            x0, y0 = xy[0]
            x1, y1 = xy[1]
            x2, y2 = xy[2]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-10:
                continue

            xx, yy = np.meshgrid(
                np.arange(low[0], high[0] + 1) + 0.5,
                np.arange(low[1], high[1] + 1) + 0.5,
            )
            a = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / den
            b = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / den
            c = 1.0 - a - b

            dz = 1.0 / np.maximum(a / z[0] + b / z[1] + c / z[2], 1e-12)
            region = np.s_[low[1]:high[1] + 1, low[0]:high[0] + 1]
            visible = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6) & (dz < depth[region])
            if not visible.any():
                continue

            n = np.stack([a / z[0], b / z[1], c / z[2]], -1) @ normals[face]
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)

            depth[region][visible] = dz[visible]
            ns_image[region][visible] = n[visible]
            owners[region][visible] = person

    return ns_image, owners


def build_strip_6col(views, column_headers, cw=376, ch=512, header_height=96):
    total_width = cw * len(views)
    total_height = ch + header_height
    result = Image.new("RGB", (total_width, total_height), "#f6f8fb")
    draw = ImageDraw.Draw(result)

    f_title = get_font(19, bold=True)
    f_subtitle = get_font(14, bold=False)
    f_detail = get_font(14, bold=False)

    for col, (view, (title, subtitle, detail)) in enumerate(zip(views, column_headers)):
        x = col * cw
        draw.text((x + 10, 10), title, font=f_title, fill="#172333")
        draw.text((x + 10, 36), subtitle, font=f_subtitle, fill="#4b5563")
        detail_color = "#1d4ed8" if col >= 4 else "#374151"
        draw.text((x + 10, 64), detail, font=f_detail, fill=detail_color)
        result.paste(view, (x, header_height))

    for col in range(1, len(views)):
        x = col * cw
        draw.line([(x, 6), (x, header_height - 6)], fill="#e2e8f0", width=1)

    return result


def main():
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RECORDS_JSON, "r", encoding="utf-8") as f:
        records = json.load(f)

    with open(METRICS_JSON, "r", encoding="utf-8") as f:
        metrics_list = json.load(f)
    metrics_by_id = {m["id"]: m for m in metrics_list}

    cw, ch = 376, 512
    all_strips = []

    for r in records:
        fid = r["id"]
        cat = r["category"]
        img_path = r["image"]
        boxes = np.array(r["boxes"], dtype=np.float32)
        metric = metrics_by_id[fid]

        print(f"\nRendering comparison strip for {fid} ({cat})...")
        orig_img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = orig_img.size

        # Col 1: RGB + Boxes
        col1_img = orig_img.copy()
        draw1 = ImageDraw.Draw(col1_img)
        draw1.rectangle(boxes[0].tolist(), outline="lime", width=4)
        draw1.text((boxes[0][0] + 6, boxes[0][1] + 6), "P0 Box", fill="lime", font=get_font(20, True))
        draw1.rectangle(boxes[1].tolist(), outline="orange", width=4)
        draw1.text((boxes[1][0] + 6, boxes[1][1] + 6), "P1 Box", fill="orange", font=get_font(20, True))
        col1_thumb = col1_img.resize((cw, ch), Image.Resampling.BILINEAR)

        # Col 2: SAM Mask Overlay
        masks_data = np.load(MASKS_DIR / f"{fid}_masks.npz")
        m0 = masks_data["masks"][0]
        m1 = masks_data["masks"][1]
        col2_arr = np.array(orig_img).astype(np.float32)
        inter = m0 & m1
        p0_only = m0 & (~inter)
        p1_only = m1 & (~inter)
        col2_arr[p0_only] = col2_arr[p0_only] * 0.45 + np.array([0, 180, 255], dtype=np.float32) * 0.55
        col2_arr[p1_only] = col2_arr[p1_only] * 0.45 + np.array([255, 50, 150], dtype=np.float32) * 0.55
        col2_arr[inter] = col2_arr[inter] * 0.2 + np.array([255, 255, 0], dtype=np.float32) * 0.8
        col2_img = Image.fromarray(np.clip(col2_arr, 0, 255).astype(np.uint8))
        col2_thumb = col2_img.resize((cw, ch), Image.Resampling.BILINEAR)

        # Helper to render mesh overlay
        def render_mesh_view(geo_path):
            geo = np.load(geo_path)
            verts = geo["vertices"].astype(np.float64)
            faces = geo["faces"]
            k = np.asarray(geo["original_K"]).copy()
            vk = k.copy()
            vk[0] *= cw / orig_w
            vk[1] *= ch / orig_h
            ns_img, owners = rasterize(verts, faces, vk, cw, ch)
            rgb_arr = np.asarray(orig_img.resize((cw, ch), Image.Resampling.BILINEAR)).copy()
            valid = owners >= 0
            cols = COLORS[np.maximum(owners, 0)]
            rgb_arr[valid] = (0.45 * rgb_arr[valid] + 0.55 * cols[valid]).astype(np.uint8)
            
            # Normal map
            encoded = np.clip((ns_img * np.array([1.0, -1.0, -1.0]) + 1.0) * 127.5, 0, 255).astype(np.uint8)
            encoded[~valid] = 0
            return Image.fromarray(rgb_arr), Image.fromarray(encoded)

        # Col 3: Box-Only
        col3_thumb, _ = render_mesh_view(MORE48_DIR / "box-only" / fid / "geometry.npz")

        # Col 4: Interaction (No mask)
        col4_thumb, _ = render_mesh_view(PROBE_DIR / "interaction" / fid / "geometry.npz")

        # Col 5 & 6: Interaction + Mask (Mesh & Normal)
        col5_thumb, col6_thumb = render_mesh_view(PROBE_DIR / "interaction_mask" / fid / "geometry.npz")

        views = [col1_thumb, col2_thumb, col3_thumb, col4_thumb, col5_thumb, col6_thumb]
        headers = [
            ("1. RGB + Boxes", "MultiHMR Auto Boxes", f"{cat.upper()} | {fid[:8]}"),
            ("2. SAM ViT-H Mask", "Prompted by Boxes", f"Overlap IoU: {masks_data['scores'].mean():.2f}"),
            ("3. Box-Only", "No Inter, No Mask", f"MinDist: {metric['interperson_min_dist_mm']['box_only']:.1f}mm"),
            ("4. Interaction", "Inter=True, No Mask", f"Shift: {metric['displacement_box_to_int_mm']:.1f}mm"),
            ("5. Inter + Mask", "Inter=True, Mask=SAM", f"MaskShift: {metric['displacement_int_to_intmask_mm']:.1f}mm"),
            ("6. Inter+Mask Normal", "SMPL-X Surface", f"MinDist: {metric['interperson_min_dist_mm']['interaction_mask']:.1f}mm"),
        ]

        strip = build_strip_6col(views, headers, cw, ch)
        strip_path = FIGS_DIR / f"{fid}_{cat}_mask_comparison.png"
        strip.save(strip_path, optimize=True)
        print(f"  Saved strip: {strip_path}")
        all_strips.append(strip)

    # Master collage
    if all_strips:
        total_w = all_strips[0].width
        total_h = sum(s.height for s in all_strips)
        master = Image.new("RGB", (total_w, total_h))
        y = 0
        for s in all_strips:
            master.paste(s, (0, y))
            y += s.height
        master_path = FIGS_DIR / "summary_mask_probe_4frames.png"
        master.save(master_path, optimize=True)
        print(f"\nSaved master collage to: {master_path}")


if __name__ == "__main__":
    main()
