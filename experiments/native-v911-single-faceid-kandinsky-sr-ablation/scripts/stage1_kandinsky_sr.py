#!/usr/bin/env python3
"""Stage 1: Kandinsky-ImageSR-2.0 (x2_c0) face cropping & SR for all unique test_64 sources.

Produces per unique source frame:
  - orig_face_crop.png       : expanded (pad=0.25) face crop from original high-res source RGB
  - sr_face_x2_c0.png        : Kandinsky-ImageSR-2.0 (upscale_factor=2, creativity=0) output
  - sr_face_ref256.png       : aspect-preserving 256x256 face reference image for Track A (3-ref)
  - source_sr_pasteback.png  : full-res source image with feathered SR face pasted back for Track B (2-ref)
  - meta.json                : crop bbox, sizes, SHAs, elapsed time

Run in kandinsky-sr env:
  CUDA_VISIBLE_DEVICES=0 /home/shangguanrz/miniconda3/envs/kandinsky-sr/bin/python \
      stage1_kandinsky_sr.py --shard-id 0 --num-shards 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


DEFAULT_TEST_JSONL = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/data/test_64.jsonl"
)
DEFAULT_OUT_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-kandinsky-sr-ablation-20261208"
)
DEFAULT_MODEL = "/data/shangguanrz/models/Kandinsky-ImageSR-2.0"


def remap_path(path_str: str) -> str:
    return path_str.replace("/xiaohongshu(single)/", "/xiaohongshu(single-rl)/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expand_box(xyxy: list[float], width: int, height: int, pad: float = 0.25) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    nx1 = max(0, int(math.floor(cx - 0.5 * side)))
    ny1 = max(0, int(math.floor(cy - 0.5 * side)))
    nx2 = min(width, int(math.ceil(cx + 0.5 * side)))
    ny2 = min(height, int(math.ceil(cy + 0.5 * side)))
    if nx2 <= nx1 or ny2 <= ny1:
        raise ValueError(f"Invalid expanded crop box: {[nx1, ny1, nx2, ny2]} for {width}x{height}")
    return [nx1, ny1, nx2, ny2]


def make_square_letterbox(img: Image.Image, target_size: int = 256, fill=(128, 128, 128)) -> Image.Image:
    w, h = img.size
    scale = target_size / float(max(w, h))
    nw = max(1, min(target_size, int(round(w * scale))))
    nh = max(1, min(target_size, int(round(h * scale))))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_size, target_size), fill)
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


def paste_back_feathered(
    orig_img: Image.Image,
    sr_face: Image.Image,
    box: list[int],
    feather_frac: float = 0.12,
) -> Image.Image:
    x1, y1, x2, y2 = box
    cw, ch = x2 - x1, y2 - y1
    W, H = orig_img.size
    sr_resized = np.asarray(sr_face.resize((cw, ch), Image.Resampling.LANCZOS), dtype=np.float32)
    base = np.asarray(orig_img, dtype=np.float32).copy()

    # Smooth cosine feather on interior borders (skip feathering on sides flush with image edge)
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

    alpha = (ay[:, None] * ax[None, :])[..., None]
    roi = base[y1:y2, x1:x2]
    base[y1:y2, x1:x2] = alpha * sr_resized + (1.0 - alpha) * roi
    return Image.fromarray(np.clip(np.round(base), 0, 255).astype(np.uint8), mode="RGB")


def collect_unique_sources(test_jsonl: Path) -> list[dict]:
    rows = [json.loads(line) for line in test_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    unique: dict[str, dict] = {}
    for row in rows:
        cond = json.loads(Path(row["qwen_condition"]["path"]).read_text(encoding="utf-8"))
        src_path = remap_path(cond["images"][0]["file"]["path"])
        fid_path = row["faceid_cache"]["path"]
        frame_id = Path(fid_path).stem
        if frame_id in unique:
            unique[frame_id]["pair_ids"].append(row["pair_id"])
            continue
        fid = torch.load(fid_path, map_location="cpu", weights_only=True)
        bx = fid["box"]
        if torch.is_tensor(bx):
            bx = bx.tolist()
        unique[frame_id] = {
            "frame_id": frame_id,
            "source_rgb": src_path,
            "orig_faceid_pt": fid_path,
            "detected_box_xyxy": [float(v) for v in bx],
            "pair_ids": [row["pair_id"]],
        }
    return [unique[k] for k in sorted(unique.keys())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-jsonl", type=Path, default=DEFAULT_TEST_JSONL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--upscale-factor", type=int, default=2)
    ap.add_argument("--creativity", type=int, default=0)
    ap.add_argument("--pad", type=float, default=0.25)
    ap.add_argument("--ref-size", type=int, default=256)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()

    frames_dir = args.out_dir / "sr_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    sources = collect_unique_sources(args.test_jsonl)

    if args.merge_only:
        records = {}
        missing = []
        for s in sources:
            mp = frames_dir / s["frame_id"] / "meta.json"
            if not mp.is_file():
                missing.append(s["frame_id"])
            else:
                records[s["frame_id"]] = json.loads(mp.read_text(encoding="utf-8"))
        if missing:
            raise RuntimeError(f"Missing {len(missing)} SR frames: {missing[:5]}")
        manifest = {
            "model": args.model,
            "upscale_factor": args.upscale_factor,
            "creativity": args.creativity,
            "pad": args.pad,
            "ref_size": args.ref_size,
            "total_unique_frames": len(records),
            "frames": records,
        }
        (args.out_dir / "sr_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[stage1 MERGED] {len(records)} frames -> {args.out_dir / 'sr_manifest.json'}", flush=True)
        return

    mine = [s for i, s in enumerate(sources) if i % args.num_shards == args.shard_id]
    print(
        f"[stage1 shard {args.shard_id}/{args.num_shards}] {len(mine)}/{len(sources)} unique frames | "
        f"x{args.upscale_factor}_c{args.creativity}",
        flush=True,
    )

    from kandinsky_image_sr import KandinskyImageSRPipeline

    t0 = time.time()
    pipe = KandinskyImageSRPipeline.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    print(f"[stage1 shard {args.shard_id}] Kandinsky loaded in {time.time() - t0:.1f}s", flush=True)

    done_count = 0
    total_sr_sec = 0.0
    for s in mine:
        fid = s["frame_id"]
        fdir = frames_dir / fid
        meta_path = fdir / "meta.json"
        if meta_path.is_file():
            done_count += 1
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        src_p = Path(s["source_rgb"])
        with Image.open(src_p) as im:
            orig_img = im.convert("RGB")
        w, h = orig_img.size
        crop_box = expand_box(s["detected_box_xyxy"], w, h, pad=args.pad)
        orig_crop = orig_img.crop(tuple(crop_box))
        orig_crop_p = fdir / "orig_face_crop.png"
        orig_crop.save(orig_crop_p)

        t1 = time.time()
        with torch.inference_mode():
            sr_face = pipe(
                orig_crop,
                upscale_factor=args.upscale_factor,
                creativity=args.creativity,
            ).images[0].convert("RGB")
        dt = time.time() - t1
        total_sr_sec += dt

        sr_face_p = fdir / "sr_face_x2_c0.png"
        sr_face.save(sr_face_p)

        ref256 = make_square_letterbox(sr_face, target_size=args.ref_size)
        ref256_p = fdir / "sr_face_ref256.png"
        ref256.save(ref256_p)

        pasteback = paste_back_feathered(orig_img, sr_face, crop_box)
        pasteback_p = fdir / "source_sr_pasteback.png"
        pasteback.save(pasteback_p)

        rec = {
            **s,
            "source_size": [w, h],
            "crop_box_xyxy": crop_box,
            "orig_crop_size": [orig_crop.width, orig_crop.height],
            "sr_face_size": [sr_face.width, sr_face.height],
            "ref256_size": [ref256.width, ref256.height],
            "elapsed_sec": round(dt, 3),
            "files": {
                "orig_face_crop": {"path": str(orig_crop_p), "sha256": sha256_file(orig_crop_p)},
                "sr_face_x2_c0": {"path": str(sr_face_p), "sha256": sha256_file(sr_face_p)},
                "sr_face_ref256": {"path": str(ref256_p), "sha256": sha256_file(ref256_p)},
                "source_sr_pasteback": {"path": str(pasteback_p), "sha256": sha256_file(pasteback_p)},
            },
        }
        tmp = fdir / "meta.json.tmp"
        tmp.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(meta_path)
        done_count += 1
        print(
            f"[shard {args.shard_id}] {done_count}/{len(mine)} {fid} "
            f"crop={orig_crop.width}x{orig_crop.height} -> sr={sr_face.width}x{sr_face.height} ({dt:.2f}s)",
            flush=True,
        )

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(
        f"[stage1 shard {args.shard_id} DONE] frames={done_count} sr_sec={total_sr_sec:.1f}s peak_vram={peak_gib:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
