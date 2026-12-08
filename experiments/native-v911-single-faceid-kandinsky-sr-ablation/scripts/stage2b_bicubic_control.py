#!/usr/bin/env python3
"""Stage 2b: Track A Bicubic-256 Control (exact same 3-ref setup as Track A, without Kandinsky SR).

Isolates how much of Track A's +0.037 to +0.043 gain comes from:
  (1) Adding a dedicated 256x256 face close-up reference (<image2>, 256 VAE tokens), vs
  (2) Kandinsky-ImageSR-2.0 (x2_c0) generative super-resolution itself.

Generates 2 arms on all 64 test_64 pairs (identical seed=42, steps=20, prompt, checkpoint):
  - trackA_bicubic_off          : 3-ref [Source A, Bicubic 256x256 Orig Face, Target Pose], FaceID OFF
  - trackA_bicubic_adapter_orig : 3-ref [Source A, Bicubic 256x256 Orig Face, Target Pose], FaceID ON (step_07000)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run.eval_v911_single_faceid_test import sample_with_cached_pair
from scripts.train.train_qwen21_native_full_v911_faceid_10k import (
    load_v911_sample_nodetail,
    remap_path,
)
from src.data.canvas_contract import CanvasSpec
from src.pose_control.qwen21_full.native_dual_runtime import DualControlOptions
from src.pose_control.qwen21_full.native_full_data import identity_from_reference_v4
from src.pose_control.qwen21_full.native_v5.conditioning import primary_source
from src.pose_control.qwen21_full.native_v5.contracts import NativeControlOptionsV5
from src.pose_control.qwen21_full.native_v91.contracts import ControlConfigV91
from src.pose_control.qwen21_full.native_v91.integration import install_native_full_v91
from src.pose_control.qwen21_full.native_v91.runtime import NativeFullRuntimeV91

# Reuse exact encode_custom_pair and TRACK_A_PROMPT from stage2_generate_ablation
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from stage2_generate_ablation import (
    DEFAULT_CKPT,
    DEFAULT_MODEL,
    DEFAULT_OUT_DIR,
    DEFAULT_TEST_JSONL,
    TRACK_A_PROMPT,
    encode_custom_pair,
)


def make_square_letterbox_bicubic(img: Image.Image, target_size: int = 256, fill=(128, 128, 128)) -> Image.Image:
    w, h = img.size
    scale = target_size / float(max(w, h))
    nw = max(1, min(target_size, int(round(w * scale))))
    nh = max(1, min(target_size, int(round(h * scale))))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (target_size, target_size), fill)
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


def ensure_bicubic_refs(out_dir: Path, sr_manifest: dict, ref_size: int = 256) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for fid, rec in sr_manifest["frames"].items():
        orig_crop_p = Path(rec["files"]["orig_face_crop"]["path"])
        bic_p = orig_crop_p.parent / f"orig_face_ref{ref_size}_bicubic.png"
        if not bic_p.is_file():
            with Image.open(orig_crop_p) as im:
                bic = make_square_letterbox_bicubic(im.convert("RGB"), target_size=ref_size)
            tmp = bic_p.with_suffix(f".{os.getpid()}.tmp.png")
            bic.save(tmp)
            tmp.replace(bic_p)
        paths[fid] = bic_p
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-jsonl", type=Path, default=DEFAULT_TEST_JSONL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--faceid-strength", type=float, default=1.0)
    ap.add_argument("--poselink-strength", type=float, default=1.0)
    ap.add_argument("--contact-hand-strength", type=float, default=0.25)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    sr_manifest = json.loads((args.out_dir / "sr_manifest.json").read_text(encoding="utf-8"))
    bic_paths = ensure_bicubic_refs(args.out_dir, sr_manifest, ref_size=256)
    test_rows = [json.loads(l) for l in args.test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    dir_off = args.out_dir / "images_trackA_bicubic_off"
    dir_on = args.out_dir / "images_trackA_bicubic_adapter_orig"
    dir_off.mkdir(parents=True, exist_ok=True)
    dir_on.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    ctrl_cfg = ControlConfigV91.v91_default()
    trained_rt = NativeFullRuntimeV91.from_checkpoint(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    ).set_control_config(ctrl_cfg).eval()

    from diffusers import QwenImage21Pipeline

    device = torch.device("cuda:0")
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.text_encoder.to(device).eval()
    pipe.transformer.to(device).eval()
    pipe.vae.to(device).eval()

    trained_rt.to(device)
    install_native_full_v91(pipe.transformer, trained_rt)

    options = NativeControlOptionsV5(
        face=False, hand=False, detail=False, interaction=False,
        body_strength=1.0, interaction_strength=0.0, detail_strength=0.0,
        face_strength=0.0, hand_strength=0.0,
        face_identity_gain=0.0, face_texture_gain=0.0, face_geometry_gain=0.0,
        hand_geometry_gain=0.0, hand_texture_gain=0.0,
    )
    base_options = DualControlOptions(
        depth_mode="full_geometry", detail=True, interaction=False, raster=False,
        part_contact=False, identity=True, depth_strength=1.0, relation_strength=1.0,
        interaction_strength=1.0, identity_strength=1.0,
    )

    idxs = [i for i in range(len(test_rows)) if i % args.num_shards == args.shard_id]
    print(
        f"[stage2b bicubic s{args.shard_id}/{args.num_shards}] pairs={len(idxs)} "
        f"load_sec={time.monotonic() - t0:.1f}s vram={torch.cuda.memory_allocated()/1024**3:.1f}GiB",
        flush=True,
    )

    def run_one(item_mod: dict, prep, strength: float, out_p: Path) -> float:
        if out_p.is_file():
            return 0.0
        ti = time.monotonic()
        img, _, _ = sample_with_cached_pair(
            pipe,
            trained_rt,
            item_mod,
            options=options,
            base_options=base_options,
            seed=args.seed,
            steps=args.steps,
            poselink_strength=args.poselink_strength,
            hand_strength=args.contact_hand_strength,
            faceid_strength=strength,
            prepared=prep,
        )
        tmp = out_p.with_suffix(".tmp.png")
        img.save(tmp)
        tmp.replace(out_p)
        return time.monotonic() - ti

    for k, idx in enumerate(idxs, start=1):
        row = test_rows[idx]
        pid = row["pair_id"]
        out_off = dir_off / f"{pid}.png"
        out_on = dir_on / f"{pid}.png"
        if out_off.is_file() and out_on.is_file():
            continue

        frame_id = Path(row["faceid_cache"]["path"]).stem
        item = load_v911_sample_nodetail(row, trained_rt.faceid_config)
        cond_spec = json.loads(Path(row["qwen_condition"]["path"]).read_text(encoding="utf-8"))
        src_entry = cond_spec["images"][0]
        pose_entry = cond_spec["images"][1]
        src_canvas = CanvasSpec.from_record(src_entry["canvas"])
        tgt_canvas = CanvasSpec.from_record(pose_entry["canvas"])
        src_canvas_id = src_entry["canvas_id"]
        tgt_canvas_id = cond_spec["target_canvas_id"]
        th, tw = tuple(int(x) for x in item["pair"]["target_token_hw"])

        with Image.open(remap_path(src_entry["file"]["path"])) as im_s:
            src_pil = src_canvas.image(im_s.convert("RGB"), fill=(128, 128, 128))
        with Image.open(bic_paths[frame_id]) as im_f:
            face_pil = im_f.convert("RGB")
        with Image.open(remap_path(pose_entry["file"]["path"])) as im_p:
            pose_pil = im_p.convert("RGB")
            if pose_entry["space"] == "original":
                pose_pil = tgt_canvas.image(pose_pil, fill=0)

        pair_bic = encode_custom_pair(
            pipe,
            profile="single_3ref_face",
            prompt_text=TRACK_A_PROMPT,
            images=[src_pil, face_pil, pose_pil],
            reference_roles=["source", "source_face", "target_pose"],
            reference_canvas_ids=[src_canvas_id, f"bicubic_face_{face_pil.width}x{face_pil.height}", tgt_canvas_id],
            target_canvas_id=tgt_canvas_id,
            target_token_hw=(th, tw),
        )
        pair_dev = {kk: (vv.to(device) if torch.is_tensor(vv) else vv) for kk, vv in pair_bic.items()}
        sl = primary_source(pair_dev)
        prep = trained_rt.encode(
            item["batch"],
            target_token_hw=(th, tw),
            identity=identity_from_reference_v4(item["batch"], sl, pair_dev["source_token_hw"]),
            source_latent=sl,
            options=options,
            base_options=base_options,
        )
        item_bic = {**item, "pair": pair_bic}
        t_off = round(run_one(item_bic, prep, 0.0, out_off), 2)
        t_on = round(run_one(item_bic, prep, args.faceid_strength, out_on), 2)
        del pair_bic, pair_dev, prep, sl

        if k % 4 == 0 or k == len(idxs) or k == 1:
            print(
                f"[stage2b s{args.shard_id} {k:02d}/{len(idxs)}] {pid} off={t_off}s on={t_on}s "
                f"elapsed={(time.monotonic()-t0)/60:.2f}m peak_vram={torch.cuda.max_memory_allocated()/1024**3:.1f}GiB",
                flush=True,
            )
        if k % 8 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print(
        f"[stage2b bicubic s{args.shard_id} DONE] elapsed={(time.monotonic()-t0)/60:.2f}m "
        f"peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
