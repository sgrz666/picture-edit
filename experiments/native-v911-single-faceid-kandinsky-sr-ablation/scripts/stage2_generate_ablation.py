#!/usr/bin/env python3
"""Stage 2: Generate all 6 Kandinsky-ImageSR-2.0 (x2_c0) ablation arms on test_64.

Track A (3-ref: [Source A (<image1>), SR Face 256x256 (<image2>), Target Pose (<image3>)]):
  - trackA_sr_off          : 3-ref, FaceID OFF (strength=0.0)
  - trackA_sr_adapter_orig : 3-ref, FaceID ON (step_07000) using original source face GlintR100
  - trackA_sr_adapter_sr   : 3-ref, FaceID ON (step_07000) using Kandinsky SR face GlintR100

Track B (2-ref: [SR-PasteBack Source A (<image1>), Target Pose (<image2>)]):
  - trackB_sr_off          : 2-ref paste-back, FaceID OFF (strength=0.0)
  - trackB_sr_adapter_orig : 2-ref paste-back, FaceID ON (step_07000) using original source face GlintR100
  - trackB_sr_adapter_sr   : 2-ref paste-back, FaceID ON (step_07000) using Kandinsky SR face GlintR100

Supports 2-GPU sharding via --shard-id / --num-shards and --tracks A,B.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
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
from src.pose_control.native_faceid.contracts import FaceIDCondition, SourceFaceFeatures
from src.pose_control.qwen21_full.native_dual_runtime import DualControlOptions
from src.pose_control.qwen21_full.native_full_data import identity_from_reference_v4
from src.pose_control.qwen21_full.native_v5.conditioning import primary_source, validate_pair as validate_v5_pair
from src.pose_control.qwen21_full.native_v5.contracts import NativeControlOptionsV5
from src.pose_control.qwen21_full.native_v6.conditioning import validate_pair as validate_v6_pair
from src.pose_control.qwen21_full.native_v91.contracts import ControlConfigV91
from src.pose_control.qwen21_full.native_v91.integration import install_native_full_v91
from src.pose_control.qwen21_full.native_v91.runtime import NativeFullRuntimeV91
from src.pose_edit.common import sha256_file

DEFAULT_TEST_JSONL = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/data/test_64.jsonl"
)
DEFAULT_OUT_DIR = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-kandinsky-sr-ablation-20261208"
)
DEFAULT_CKPT = Path(
    "/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-10k/checkpoints/step_07000.pt"
)
DEFAULT_MODEL = Path("/data/shangguanrz/pic-edit-models/Qwen-Image-2.1")

TRACK_A_PROMPT = (
    "Change the person's pose to match <image3>. "
    "Preserve the identity, clothing and background in <image1>, "
    "and preserve the exact facial identity and fine facial features of the person shown in the close-up face <image2>."
)


@torch.no_grad()
def encode_custom_pair(
    pipe,
    *,
    profile: str,
    prompt_text: str,
    images: list[Image.Image],
    reference_roles: list[str],
    reference_canvas_ids: list[str],
    target_canvas_id: str,
    target_token_hw: tuple[int, int],
) -> dict:
    device = next(pipe.text_encoder.parameters()).device
    embeds, mask, image_mask = pipe.encode_prompt(prompt_text, image=images, device=device)
    if mask is None:
        mask = torch.ones(embeds.shape[:2], device=device, dtype=torch.bool)
    vae_device = next(pipe.vae.parameters()).device

    def encode_img(im: Image.Image) -> torch.Tensor:
        val = pipe.image_processor.preprocess(im.convert("RGBA"), width=im.width, height=im.height)
        val = val.unsqueeze(2).to(device=vae_device, dtype=pipe.vae.dtype)
        lat = pipe._encode_vae_image(val, torch.Generator(device=vae_device).manual_seed(0))
        return lat.flatten(3).squeeze(2).transpose(1, 2).cpu().contiguous()

    refs = [encode_img(im) for im in images]
    th, tw = target_token_hw
    grids = [(im.height // 16, im.width // 16) for im in images]
    pair = {
        "qwen_condition_profile": profile,
        "reference_latents": torch.cat(refs, dim=1),
        "reference_token_hws": grids,
        "reference_roles": list(reference_roles),
        "reference_canvas_ids": list(reference_canvas_ids),
        "target_canvas_id": target_canvas_id,
        "source_latent": refs[0],
        "source_token_hw": tuple(grids[0]),
        "target_token_hw": (th, tw),
        "prompt_embeds": embeds.cpu().contiguous(),
        "prompt_mask": mask.cpu().bool(),
        "img_mask": torch.cat(
            (image_mask.cpu().bool(), torch.ones(1, th * tw // 4, dtype=torch.bool)), dim=1
        ),
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
    }
    validate_v5_pair(pair)
    validate_v6_pair(pair)
    return pair


def build_sr_faceid_condition(orig_fid_cond: FaceIDCondition, sr_fid_pt: Path, pair_id: str) -> FaceIDCondition:
    sr_raw = torch.load(sr_fid_pt, map_location="cpu", weights_only=True)
    routing = orig_fid_cond.routing
    orig_feats = orig_fid_cond.features
    g_t = torch.zeros_like(orig_feats.global_id)
    l_t = torch.zeros_like(orig_feats.local_features)
    v_t = torch.zeros_like(orig_feats.valid)
    q_t = torch.zeros_like(orig_feats.quality)
    g_t[0, 0] = sr_raw["global_id"].float()
    l_t[0, 0] = sr_raw["local_features"].float()
    v_t[0, 0] = bool(sr_raw["valid"])
    q_t[0, 0] = float(sr_raw["quality"])
    p_count = routing.person_weights.shape[1]
    src_sha = str(sr_raw["rgb_sha256"])
    shas = (src_sha,) + (None,) * (p_count - 1)
    feats = SourceFaceFeatures(
        global_id=g_t,
        local_features=l_t,
        valid=v_t,
        quality=q_t,
        person_ids=routing.person_ids,
        source_sha256s=(shas,),
        metadata=({"pair_id": pair_id, "cache_schema": sr_raw.get("schema", "native_faceid_feature_cache_v2"), "sr": True},),
    ).validate()
    return FaceIDCondition(features=feats, routing=routing).validate()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-jsonl", type=Path, default=DEFAULT_TEST_JSONL)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tracks", type=str, default="A,B")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--faceid-strength", type=float, default=1.0)
    ap.add_argument("--poselink-strength", type=float, default=1.0)
    ap.add_argument("--contact-hand-strength", type=float, default=0.25)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tracks = {t.strip().upper() for t in args.tracks.split(",") if t.strip()}
    sr_manifest = json.loads((args.out_dir / "sr_manifest.json").read_text(encoding="utf-8"))
    sr_fid_summary = json.loads((args.out_dir / "sr_faceid_summary.json").read_text(encoding="utf-8"))
    test_rows = [json.loads(l) for l in args.test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    arm_dirs = {}
    if "A" in tracks:
        for name in ("trackA_sr_off", "trackA_sr_adapter_orig", "trackA_sr_adapter_sr"):
            d = args.out_dir / f"images_{name}"
            d.mkdir(parents=True, exist_ok=True)
            arm_dirs[name] = d
    if "B" in tracks:
        for name in ("trackB_sr_off", "trackB_sr_adapter_orig", "trackB_sr_adapter_sr"):
            d = args.out_dir / f"images_{name}"
            d.mkdir(parents=True, exist_ok=True)
            arm_dirs[name] = d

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
    if args.limit > 0:
        idxs = idxs[: args.limit]

    print(
        f"[stage2 shard {args.shard_id}/{args.num_shards}] pairs={len(idxs)} tracks={sorted(tracks)} "
        f"ckpt={args.checkpoint.name} load_sec={time.monotonic() - t0:.1f}s "
        f"vram={torch.cuda.memory_allocated() / 1024**3:.1f}GiB",
        flush=True,
    )

    def run_arm(arm_name: str, item_mod: dict, prep, strength: float, out_p: Path) -> float:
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
        frame_id = Path(row["faceid_cache"]["path"]).stem
        sr_rec = sr_manifest["frames"][frame_id]
        sr_fid_pt = Path(sr_fid_summary["per_frame"][frame_id]["pt_path"])

        # Fast check if all requested arms for this pair already exist
        if all((d / f"{pid}.png").is_file() for d in arm_dirs.values()):
            continue

        item = load_v911_sample_nodetail(row, trained_rt.faceid_config)
        cond_spec = json.loads(Path(row["qwen_condition"]["path"]).read_text(encoding="utf-8"))
        src_entry = cond_spec["images"][0]
        pose_entry = cond_spec["images"][1]
        src_canvas = CanvasSpec.from_record(src_entry["canvas"])
        tgt_canvas = CanvasSpec.from_record(pose_entry["canvas"])
        src_canvas_id = src_entry["canvas_id"]
        tgt_canvas_id = cond_spec["target_canvas_id"]
        th, tw = tuple(int(x) for x in item["pair"]["target_token_hw"])

        with Image.open(remap_path(pose_entry["file"]["path"])) as im_p:
            pose_pil = im_p.convert("RGB")
            if pose_entry["space"] == "original":
                pose_pil = tgt_canvas.image(pose_pil, fill=0)

        fid_cond_orig = item["faceid_condition"]
        fid_cond_sr = build_sr_faceid_condition(fid_cond_orig, sr_fid_pt, pid)
        timings = {}

        # --- Track A: 3-ref [Source A, SR Face 256x256, Target Pose] ---
        if "A" in tracks:
            need_A = any(
                not (arm_dirs[a] / f"{pid}.png").is_file()
                for a in ("trackA_sr_off", "trackA_sr_adapter_orig", "trackA_sr_adapter_sr")
            )
            if need_A:
                with Image.open(remap_path(src_entry["file"]["path"])) as im_s:
                    src_pil = src_canvas.image(im_s.convert("RGB"), fill=(128, 128, 128))
                with Image.open(sr_rec["files"]["sr_face_ref256"]["path"]) as im_f:
                    face_pil = im_f.convert("RGB")

                pair_A = encode_custom_pair(
                    pipe,
                    profile="single_3ref_face",
                    prompt_text=TRACK_A_PROMPT,
                    images=[src_pil, face_pil, pose_pil],
                    reference_roles=["source", "source_face", "target_pose"],
                    reference_canvas_ids=[src_canvas_id, f"sr_face_{face_pil.width}x{face_pil.height}", tgt_canvas_id],
                    target_canvas_id=tgt_canvas_id,
                    target_token_hw=(th, tw),
                )
                pair_A_dev = {kk: (vv.to(device) if torch.is_tensor(vv) else vv) for kk, vv in pair_A.items()}
                sl_A = primary_source(pair_A_dev)
                prep_A = trained_rt.encode(
                    item["batch"],
                    target_token_hw=(th, tw),
                    identity=identity_from_reference_v4(item["batch"], sl_A, pair_A_dev["source_token_hw"]),
                    source_latent=sl_A,
                    options=options,
                    base_options=base_options,
                )
                item_A_orig = {**item, "pair": pair_A, "faceid_condition": fid_cond_orig}
                item_A_sr = {**item, "pair": pair_A, "faceid_condition": fid_cond_sr}
                timings["A2"] = round(run_arm("trackA_sr_off", item_A_orig, prep_A, 0.0, arm_dirs["trackA_sr_off"] / f"{pid}.png"), 2)
                timings["A3"] = round(run_arm("trackA_sr_adapter_orig", item_A_orig, prep_A, args.faceid_strength, arm_dirs["trackA_sr_adapter_orig"] / f"{pid}.png"), 2)
                timings["A4"] = round(run_arm("trackA_sr_adapter_sr", item_A_sr, prep_A, args.faceid_strength, arm_dirs["trackA_sr_adapter_sr"] / f"{pid}.png"), 2)
                del pair_A, pair_A_dev, prep_A, sl_A

        # --- Track B: 2-ref [SR-PasteBack Source A, Target Pose] ---
        if "B" in tracks:
            need_B = any(
                not (arm_dirs[a] / f"{pid}.png").is_file()
                for a in ("trackB_sr_off", "trackB_sr_adapter_orig", "trackB_sr_adapter_sr")
            )
            if need_B:
                with Image.open(sr_rec["files"]["source_sr_pasteback"]["path"]) as im_pb:
                    pb_pil = src_canvas.image(im_pb.convert("RGB"), fill=(128, 128, 128))
                pair_B = encode_custom_pair(
                    pipe,
                    profile="single_2ref",
                    prompt_text=cond_spec["prompt"]["text"],
                    images=[pb_pil, pose_pil],
                    reference_roles=["source", "target_pose"],
                    reference_canvas_ids=[src_canvas_id, tgt_canvas_id],
                    target_canvas_id=tgt_canvas_id,
                    target_token_hw=(th, tw),
                )
                pair_B_dev = {kk: (vv.to(device) if torch.is_tensor(vv) else vv) for kk, vv in pair_B.items()}
                sl_B = primary_source(pair_B_dev)
                prep_B = trained_rt.encode(
                    item["batch"],
                    target_token_hw=(th, tw),
                    identity=identity_from_reference_v4(item["batch"], sl_B, pair_B_dev["source_token_hw"]),
                    source_latent=sl_B,
                    options=options,
                    base_options=base_options,
                )
                item_B_orig = {**item, "pair": pair_B, "faceid_condition": fid_cond_orig}
                item_B_sr = {**item, "pair": pair_B, "faceid_condition": fid_cond_sr}
                timings["B2"] = round(run_arm("trackB_sr_off", item_B_orig, prep_B, 0.0, arm_dirs["trackB_sr_off"] / f"{pid}.png"), 2)
                timings["B3"] = round(run_arm("trackB_sr_adapter_orig", item_B_orig, prep_B, args.faceid_strength, arm_dirs["trackB_sr_adapter_orig"] / f"{pid}.png"), 2)
                timings["B4"] = round(run_arm("trackB_sr_adapter_sr", item_B_sr, prep_B, args.faceid_strength, arm_dirs["trackB_sr_adapter_sr"] / f"{pid}.png"), 2)
                del pair_B, pair_B_dev, prep_B, sl_B

        if k % 4 == 0 or k == len(idxs) or k == 1:
            print(
                f"[stage2 s{args.shard_id} {k:02d}/{len(idxs)}] {pid} times={timings} "
                f"elapsed={(time.monotonic()-t0)/60:.2f}m peak_vram={torch.cuda.max_memory_allocated()/1024**3:.1f}GiB",
                flush=True,
            )
        if k % 8 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print(
        f"[stage2 shard {args.shard_id} DONE] elapsed={(time.monotonic()-t0)/60:.2f}m "
        f"peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
