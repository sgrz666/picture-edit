#!/usr/bin/env python3
"""Stage 1: Kandinsky-ImageSR-2.0 (x2_c0) face SR + same-box & magnified paste-back preparation.

Runs in kandinsky-sr env:
  CUDA_VISIBLE_DEVICES=0 /home/shangguanrz/miniconda3/envs/kandinsky-sr/bin/python \
      sr_stage1_kandinsky.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, "/home/shangguanrz/project/pic-edit")
from src.data.canvas_contract import CanvasSpec, native_pad  # noqa: E402

HR_EXP_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen高分辨率姿态编辑与人脸身份保持-20261221"
)
DEFAULT_OUT_ROOT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/原生Qwen人脸Kandinsky超分三图与局部放大贴回先导实验-20261221"
)
DEFAULT_MODEL = "/data/shangguanrz/models/Kandinsky-ImageSR-2.0"

PILOT6_IDS = [
    "pair_1122_6aa38162",  # 红帽子、小脸 (Src 123px / Tgt 79px)
    "pair_293_6846b316",   # 黑发齐刘海、中小脸 (Src 109px / Tgt 106px)
    "pair_349_6aec48bf",   # 双手遮挡、中小脸 (Src 99px / Tgt 80px)
    "pair_518_6acccb62",   # 大脸闭眼 (Src 283px / Tgt 296px)
    "pair_847_690c877b",   # 极小脸 #1 (Src 66px / Tgt 65px)
    "pair_079_6aaf5958",   # 极小脸 #2 (Src 82px / Tgt 83px)
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_canvas(original_hw: tuple[int, int], mode: str) -> CanvasSpec:
    h, w = int(original_hw[0]), int(original_hw[1])
    if mode == "native":
        return native_pad((h, w), pad_multiple=32, center=False)
    long_side = int(mode)
    if long_side != 512 and max(h, w) <= long_side:
        return native_pad((h, w), pad_multiple=32, center=False)
    scale = min(1.0, long_side / max(h, w))
    resized = (max(1, round(h * scale)), max(1, round(w * scale)))
    canvas = (((resized[0] + 31) // 32) * 32, ((resized[1] + 31) // 32) * 32)
    offset = ((canvas[1] - resized[1]) // 2, (canvas[0] - resized[0]) // 2)
    return CanvasSpec((h, w), resized, canvas, offset, policy="aspect_preserving")


def expand_box_square(xyxy: list[float], width: int, height: int, pad: float = 0.25) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    nx1 = max(0, int(math.floor(cx - 0.5 * side)))
    ny1 = max(0, int(math.floor(cy - 0.5 * side)))
    nx2 = min(width, int(math.ceil(cx + 0.5 * side)))
    ny2 = min(height, int(math.ceil(cy + 0.5 * side)))
    if nx2 <= nx1 or ny2 <= ny1:
        raise ValueError(f"Invalid crop box {[nx1, ny1, nx2, ny2]} for {width}x{height}")
    return [nx1, ny1, nx2, ny2]


def make_sr_ref_canvas(sr_face: Image.Image, min_side: int = 256, max_side: int = 512, fill=(128, 128, 128)) -> Image.Image:
    """Keep full Kandinsky SR pixels on a 32-multiple square canvas (capped at max_side, min at min_side)."""
    w, h = sr_face.size
    longest = max(w, h)
    if longest <= min_side:
        target = min_side
    elif longest >= max_side:
        target = max_side
    else:
        target = ((longest + 31) // 32) * 32
        target = min(max_side, max(min_side, target))
    if longest > target:
        scale = target / float(longest)
        nw = max(1, min(target, int(round(w * scale))))
        nh = max(1, min(target, int(round(h * scale))))
        img_use = sr_face.resize((nw, nh), Image.Resampling.LANCZOS)
    else:
        # Preserve native SR pixels without downscaling (or gently fit if close to min_side)
        scale = target / float(longest)
        if scale <= 1.25:
            nw = max(1, min(target, int(round(w * scale))))
            nh = max(1, min(target, int(round(h * scale))))
            img_use = sr_face.resize((nw, nh), Image.Resampling.LANCZOS)
        else:
            img_use = sr_face.copy()
            nw, nh = img_use.size
    canvas = Image.new("RGB", (target, target), fill)
    ox = (target - nw) // 2
    oy = (target - nh) // 2
    canvas.paste(img_use, (ox, oy))
    return canvas


def cosine_alpha(cw: int, ch: int, x1: int, y1: int, x2: int, y2: int, W: int, H: int, feather_frac: float) -> np.ndarray:
    fx = max(2, int(round(cw * feather_frac)))
    fy = max(2, int(round(ch * feather_frac)))
    ax = np.ones(cw, dtype=np.float32)
    if x1 > 0 and fx * 2 < cw:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fx, dtype=np.float32)))
        ax[:fx] = np.minimum(ax[:fx], ramp)
    if x2 < W and fx * 2 < cw:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fx, dtype=np.float32)))
        ax[-fx:] = np.minimum(ax[-fx:], ramp[::-1])

    ay = np.ones(ch, dtype=np.float32)
    if y1 > 0 and fy * 2 < ch:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fy, dtype=np.float32)))
        ay[:fy] = np.minimum(ay[:fy], ramp)
    if y2 < H and fy * 2 < ch:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fy, dtype=np.float32)))
        ay[-fy:] = np.minimum(ay[-fy:], ramp[::-1])
    return (ay[:, None] * ax[None, :])[..., None]


def paste_feathered_box(base_img: Image.Image, patch_img: Image.Image, box_xyxy: list[int], feather_frac: float = 0.14) -> Image.Image:
    W, H = base_img.size
    x1, y1, x2, y2 = box_xyxy
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(W, x2), min(H, y2)
    if x2c <= x1c or y2c <= y1c:
        raise ValueError(f"Empty clipped box {[x1c, y1c, x2c, y2c]}")
    full_w, full_h = x2 - x1, y2 - y1
    patch_res = patch_img.resize((full_w, full_h), Image.Resampling.LANCZOS)
    patch_crop = patch_res.crop((x1c - x1, y1c - y1, x2c - x1, y2c - y1))
    patch_np = np.asarray(patch_crop, dtype=np.float32)
    base_np = np.asarray(base_img, dtype=np.float32).copy()
    alpha = cosine_alpha(x2c - x1c, y2c - y1c, x1c, y1c, x2c, y2c, W, H, feather_frac)
    roi = base_np[y1c:y2c, x1c:x2c]
    base_np[y1c:y2c, x1c:x2c] = alpha * patch_np + (1.0 - alpha) * roi
    return Image.fromarray(np.clip(np.round(base_np), 0, 255).astype(np.uint8), mode="RGB")


def map_box_to_canvas(box_xyxy: list[float], canvas: CanvasSpec) -> list[float]:
    sx, sy = canvas.scale_xy
    ox, oy = canvas.offset_xy
    return [
        box_xyxy[0] * sx + ox,
        box_xyxy[1] * sy + oy,
        box_xyxy[2] * sx + ox,
        box_xyxy[3] * sy + oy,
    ]


def compute_magnified_box(box_xyxy: list[float], zoom: float, W: int, H: int) -> tuple[list[int], list[float]]:
    """Expand a box around its center by `zoom`, keeping the full zoomed patch inside [0, W] x [0, H] via shift."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    nw = min(float(W), (x2 - x1) * zoom)
    nh = min(float(H), (y2 - y1) * zoom)
    nx1 = cx - 0.5 * nw
    ny1 = cy - 0.5 * nh
    # Shift inside bounds without shrinking
    if nx1 < 0.0:
        nx1 = 0.0
    if ny1 < 0.0:
        ny1 = 0.0
    if nx1 + nw > W:
        nx1 = max(0.0, W - nw)
    if ny1 + nh > H:
        ny1 = max(0.0, H - nh)
    ix1, iy1 = int(round(nx1)), int(round(ny1))
    ix2, iy2 = min(W, ix1 + int(round(nw))), min(H, iy1 + int(round(nh)))
    actual_cx = 0.5 * (ix1 + ix2)
    actual_cy = 0.5 * (iy1 + iy2)
    return [ix1, iy1, ix2, iy2], [actual_cx, actual_cy]


def build_magnified_pose_canvas(
    pose_canvas_img: Image.Image,
    tgt_face_box_on_canvas: list[float],
    zoom: float,
    pad: float = 0.30,
) -> tuple[Image.Image, dict]:
    """Magnify the target head/face skeleton patch by `zoom` around target face center.

    Clears the old un-enlarged face interior first so no duplicate ghost face keypoints remain,
    then pastes the `zoom`-magnified target head patch cleanly on black background.
    """
    W, H = pose_canvas_img.size
    crop_box = expand_box_square(tgt_face_box_on_canvas, W, H, pad=pad)
    orig_patch = pose_canvas_img.crop(tuple(crop_box))
    mag_box, mag_center = compute_magnified_box(crop_box, zoom, W, H)

    pose_np = np.asarray(pose_canvas_img, dtype=np.uint8).copy()
    # Black out old un-enlarged crop interior so duplicate unscaled face keypoints don't bleed through
    pose_np[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]] = 0

    mw, mh = mag_box[2] - mag_box[0], mag_box[3] - mag_box[1]
    patch_zoomed = np.asarray(orig_patch.resize((mw, mh), Image.Resampling.LANCZOS), dtype=np.uint8)
    # Composite onto skeleton: inside zoomed patch, replace black background cleanly; preserve bright non-black body lines near edge?
    # Actually inside the magnified head box, the zoomed head skeleton owns the region cleanly:
    pose_np[mag_box[1]:mag_box[3], mag_box[0]:mag_box[2]] = np.maximum(
        patch_zoomed,
        (pose_np[mag_box[1]:mag_box[3], mag_box[0]:mag_box[2]] * 0),
    )

    # Exact affine mapping from original 1024-canvas coords -> magnified 1024-canvas coords inside crop_box
    cw = max(1.0, float(crop_box[2] - crop_box[0]))
    ch = max(1.0, float(crop_box[3] - crop_box[1]))
    sx = mw / cw
    sy = mh / ch
    tx = mag_box[0] - crop_box[0] * sx
    ty = mag_box[1] - crop_box[1] * sy

    fx1, fy1, fx2, fy2 = tgt_face_box_on_canvas
    mag_face_box = [fx1 * sx + tx, fy1 * sy + ty, fx2 * sx + tx, fy2 * sy + ty]

    info = {
        "orig_head_crop_box_1024": crop_box,
        "mag_head_box_1024": mag_box,
        "mag_center_1024": mag_center,
        "orig_face_box_1024": [round(v, 2) for v in tgt_face_box_on_canvas],
        "mag_face_box_1024": [round(v, 2) for v in mag_face_box],
        "affine_sx_sy_tx_ty": [sx, sy, tx, ty],
        "requested_zoom": zoom,
        "effective_zoom_x": round(sx, 4),
        "effective_zoom_y": round(sy, 4),
    }
    return Image.fromarray(pose_np, mode="RGB"), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--upscale-factor", type=int, default=2)
    ap.add_argument("--creativity", type=int, default=0)
    ap.add_argument("--pad", type=float, default=0.25)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    samples_json = json.loads((HR_EXP_ROOT / "data/samples.json").read_text(encoding="utf8"))
    by_id = {s["pair_id"]: s for s in samples_json["val_16"]}
    specs = [by_id[pid] for pid in PILOT6_IDS]

    out_sr = args.out_root / "output/sr_inputs"
    out_sr.mkdir(parents=True, exist_ok=True)
    (args.out_root / "data").mkdir(parents=True, exist_ok=True)
    (args.out_root / "data/pilot6_samples.json").write_text(
        json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf8"
    )

    from kandinsky_image_sr import KandinskyImageSRPipeline

    t0 = time.monotonic()
    pipe = KandinskyImageSRPipeline.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    load_sec = round(time.monotonic() - t0, 2)
    print(f"[Kandinsky-ImageSR-2.0] Loaded in {load_sec}s (x{args.upscale_factor}_c{args.creativity})", flush=True)

    manifest = {
        "experiment": "原生Qwen人脸Kandinsky超分三图与局部放大贴回先导实验-20261221",
        "model": args.model,
        "upscale_factor": args.upscale_factor,
        "creativity": args.creativity,
        "pad": args.pad,
        "pilot6_ids": PILOT6_IDS,
        "kandinsky_load_sec": load_sec,
        "pairs": {},
    }

    for sp in specs:
        pid = sp["pair_id"]
        pdir = out_sr / pid
        pdir.mkdir(parents=True, exist_ok=True)
        meta_p = pdir / "meta.json"
        if meta_p.is_file() and not args.force:
            manifest["pairs"][pid] = json.loads(meta_p.read_text(encoding="utf8"))
            print(f"[SKIP] {pid} already prepared", flush=True)
            continue

        orig_src = Image.open(sp["source_rgb"]["path"]).convert("RGB")
        orig_skel = Image.open(sp["raw_skeleton"]["path"]).convert("RGB")
        W, H = orig_src.size
        crop_box_native = expand_box_square(sp["source_bbox_xyxy"], W, H, pad=args.pad)
        orig_crop = orig_src.crop(tuple(crop_box_native))
        orig_crop_p = pdir / "orig_face_crop.png"
        orig_crop.save(orig_crop_p)

        t1 = time.monotonic()
        with torch.inference_mode():
            sr_face = pipe(
                orig_crop,
                upscale_factor=args.upscale_factor,
                creativity=args.creativity,
            ).images[0].convert("RGB")
        torch.cuda.synchronize()
        sr_sec = round(time.monotonic() - t1, 3)

        sr_face_p = pdir / "sr_face_x2_c0.png"
        sr_face.save(sr_face_p)

        # 3-ref high-res face reference (32-multiple square, preserves full SR pixels up to 512x512)
        sr_ref = make_sr_ref_canvas(sr_face, min_side=256, max_side=512)
        sr_ref_p = pdir / "sr_face_ref.png"
        sr_ref.save(sr_ref_p)

        # Native same-box paste-back (for direct Source vs SR paste-back comparison & K3)
        pb_native = paste_feathered_box(orig_src, sr_face, crop_box_native, feather_frac=0.14)
        pb_native_p = pdir / "source_sr_pasteback_native.png"
        pb_native.save(pb_native_p)

        # Build 1024 canvases for K3 & K4
        src_can1024 = build_canvas((H, W), "1024")
        tgt_hw = tuple(sp["target_rgb"]["hw"])
        pose_can1024 = build_canvas(tgt_hw, "1024")

        src_1024_orig = src_can1024.image(orig_src, fill=(128, 128, 128))
        src_1024_orig_p = pdir / "source_1024_orig.png"
        src_1024_orig.save(src_1024_orig_p)

        src_1024_samebox = src_can1024.image(pb_native, fill=(128, 128, 128))
        src_1024_samebox_p = pdir / "source_1024_sr_samebox.png"
        src_1024_samebox.save(src_1024_samebox_p)

        # Determine zoom factor for K4 (in-place magnified SR paste-back on 1024 canvas)
        src_face_box_1024 = map_box_to_canvas(sp["source_bbox_xyxy"], src_can1024)
        src_crop_box_1024 = map_box_to_canvas(crop_box_native, src_can1024)
        tgt_face_box_1024 = map_box_to_canvas(sp["target_bbox_xyxy"], pose_can1024)
        src_fw_1024 = src_face_box_1024[2] - src_face_box_1024[0]
        tgt_fw_1024 = tgt_face_box_1024[2] - tgt_face_box_1024[0]
        zoom = 2.0 if max(src_fw_1024, tgt_fw_1024) < 140.0 else 1.4

        # Paste SR face magnified by `zoom` onto 1024 Source canvas
        cW, cH = src_1024_orig.size
        src_mag_box, src_mag_center = compute_magnified_box(src_crop_box_1024, zoom, cW, cH)
        src_1024_mag = paste_feathered_box(src_1024_orig, sr_face, src_mag_box, feather_frac=0.14)
        src_1024_mag_p = pdir / "source_1024_sr_magnified.png"
        src_1024_mag.save(src_1024_mag_p)

        # Build matching magnified 1024 Target Pose skeleton
        pose_1024_orig = pose_can1024.image(orig_skel, fill=(0, 0, 0))
        pose_1024_orig_p = pdir / "pose_1024_orig.png"
        pose_1024_orig.save(pose_1024_orig_p)

        pose_1024_mag, pose_mag_info = build_magnified_pose_canvas(
            pose_1024_orig, tgt_face_box_1024, zoom=zoom, pad=args.pad
        )
        pose_1024_mag_p = pdir / "pose_1024_magnified.png"
        pose_1024_mag.save(pose_1024_mag_p)

        # Compute effective magnified source face box on 1024 canvas
        scw = max(1.0, src_crop_box_1024[2] - src_crop_box_1024[0])
        sch = max(1.0, src_crop_box_1024[3] - src_crop_box_1024[1])
        smw = src_mag_box[2] - src_mag_box[0]
        smh = src_mag_box[3] - src_mag_box[1]
        ssx, ssy = smw / scw, smh / sch
        stx = src_mag_box[0] - src_crop_box_1024[0] * ssx
        sty = src_mag_box[1] - src_crop_box_1024[1] * ssy
        src_mag_face_box = [
            src_face_box_1024[0] * ssx + stx,
            src_face_box_1024[1] * ssy + sty,
            src_face_box_1024[2] * ssx + stx,
            src_face_box_1024[3] * ssy + sty,
        ]

        rec = {
            "pair_id": pid,
            "tags": sp["tags"],
            "source_orig_wh": [W, H],
            "target_orig_wh": [tgt_hw[1], tgt_hw[0]],
            "crop_box_native": crop_box_native,
            "orig_crop_wh": [orig_crop.width, orig_crop.height],
            "sr_face_wh": [sr_face.width, sr_face.height],
            "sr_ref_wh": [sr_ref.width, sr_ref.height],
            "sr_sec": sr_sec,
            "zoom_factor": zoom,
            "src_1024_canvas": src_can1024.metadata(),
            "pose_1024_canvas": pose_can1024.metadata(),
            "src_face_box_1024": [round(v, 2) for v in src_face_box_1024],
            "src_crop_box_1024": [round(v, 2) for v in src_crop_box_1024],
            "src_mag_crop_box_1024": src_mag_box,
            "src_mag_face_box_1024": [round(v, 2) for v in src_mag_face_box],
            "pose_mag_info": pose_mag_info,
            "files": {
                "orig_face_crop": {"path": str(orig_crop_p), "sha256": sha256_file(orig_crop_p)},
                "sr_face_x2_c0": {"path": str(sr_face_p), "sha256": sha256_file(sr_face_p)},
                "sr_face_ref": {"path": str(sr_ref_p), "sha256": sha256_file(sr_ref_p)},
                "source_sr_pasteback_native": {"path": str(pb_native_p), "sha256": sha256_file(pb_native_p)},
                "source_1024_orig": {"path": str(src_1024_orig_p), "sha256": sha256_file(src_1024_orig_p)},
                "source_1024_sr_samebox": {"path": str(src_1024_samebox_p), "sha256": sha256_file(src_1024_samebox_p)},
                "source_1024_sr_magnified": {"path": str(src_1024_mag_p), "sha256": sha256_file(src_1024_mag_p)},
                "pose_1024_orig": {"path": str(pose_1024_orig_p), "sha256": sha256_file(pose_1024_orig_p)},
                "pose_1024_magnified": {"path": str(pose_1024_mag_p), "sha256": sha256_file(pose_1024_mag_p)},
            },
        }
        meta_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf8")
        manifest["pairs"][pid] = rec
        print(
            f"[SR] {pid} crop={orig_crop.width}x{orig_crop.height} -> sr={sr_face.width}x{sr_face.height} "
            f"ref={sr_ref.width}x{sr_ref.height} zoom={zoom}x (1024 faceW {src_fw_1024:.1f}->{src_mag_face_box[2]-src_mag_face_box[0]:.1f}px) "
            f"t={sr_sec:.2f}s",
            flush=True,
        )

    manifest["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    (args.out_root / "data/sr_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(f"[STAGE 1 DONE] peak_vram={manifest['peak_vram_gib']} GiB", flush=True)


if __name__ == "__main__":
    main()
