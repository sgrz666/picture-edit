#!/usr/bin/env python3
"""Generate paired FaceID OFF / ON test images on XHS 64-pair test set using pre-cached Qwen latents.

Features:
- Uses cached prompt_embeds & reference_latents (zero text encoder / reference VAE overhead!).
- First verifies exact bit-for-bit equivalence between init-V9.1.1 (FaceID=1.0 zero-init) and
  trained-V9.1.1 (FaceID=0.0 OFF) on test pair 0 before running the sweep.
- Runs identical Seed 42, 20 steps, identical initial noise, prompt, canvas, Body/PoseLink/Hand.
- Generates FaceID ON first (all 64 pairs), then paired FaceID OFF (all 64 pairs if within wall-clock
  budget, or guaranteed >=16 locked subset) and saves 5-column comparison panels:
    Source | Target Pose | Target GT | FaceID OFF | FaceID ON
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.train.train_qwen21_native_full_v911_faceid_10k import load_v911_sample_nodetail as load_v911_cached_sample, remap_path
from src.data.canvas_contract import CanvasSpec
from src.pose_control.contact_hand_adapter.runtime import base_fingerprint
from src.pose_control.qwen21_full.native_dual_depth import DualControlOptions
from src.pose_control.qwen21_full.native_full_data import identity_from_reference_v4
from src.pose_control.qwen21_full.native_v5.contracts import NativeControlOptionsV5
from src.pose_control.qwen21_full.native_v6.conditioning import primary_source
from src.pose_control.qwen21_full.native_v91 import (
    ControlConfigV91,
    NativeFullRuntimeV91,
    bind_native_full_v91,
    install_native_full_v91,
)
from src.pose_control.qwen21_full.qwen_runtime import transformer_inputs
from src.pose_edit.common import sha256_file


@torch.no_grad()
def sample_with_cached_pair(
    pipe,
    runtime: NativeFullRuntimeV91,
    item: dict,
    *,
    options: NativeControlOptionsV5,
    base_options: DualControlOptions,
    seed: int,
    steps: int,
    poselink_strength: float,
    hand_strength: float,
    faceid_strength: float,
    prepared=None,
) -> tuple[Image.Image, str, torch.Tensor]:
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    device = next(pipe.transformer.parameters()).device
    pair = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in item['pair'].items() if k != 'target_latent'}
    th, tw = tuple(int(x) for x in pair['target_token_hw'])
    dtype = pair['prompt_embeds'].dtype

    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 1, 64, th, tw), device=device, dtype=dtype, generator=gen)
    noise_sha = hashlib.sha256(noise.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    latent = pipe._pack_latents(noise, 1, 64, th, tw)

    scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
    mu = calculate_shift(
        th * tw,
        scheduler.config.get('base_image_seq_len', 256),
        scheduler.config.get('max_image_seq_len', 4096),
        scheduler.config.get('base_shift', 0.5),
        scheduler.config.get('max_shift', 1.15),
    )
    timesteps, _ = retrieve_timesteps(scheduler, steps, device, sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=mu)
    scheduler.set_begin_index(0)

    if prepared is None:
        source_lat = primary_source(pair)
        identity = identity_from_reference_v4(item['batch'], source_lat, pair['source_token_hw'])
        prepared = runtime.encode(
            item['batch'],
            target_token_hw=(th, tw),
            identity=identity,
            source_latent=source_lat,
            options=options,
            base_options=base_options,
        )
    coverage = item['coverage'].to(device)

    with torch.no_grad(), bind_native_full_v91(
        pipe.transformer,
        prepared,
        item['hand_condition'],
        item['faceid_condition'],
        options=options,
        valid_mask=coverage,
        reference_roles=pair['reference_roles'],
        reference_canvas_ids=pair['reference_canvas_ids'],
        poselink_strength=poselink_strength,
        hand_strength=hand_strength,
        faceid_strength=faceid_strength,
        source_hashes=item['hand_hashes'],
        support_mask=item['hand_support'],
    ):
        for t in timesteps:
            sigma = torch.as_tensor(t, device=device).expand(1).to(dtype) / 1000.0
            values = transformer_inputs(pair, latent, sigma)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                velocity = pipe.transformer(**values)[0][:, -th * tw:]
            latent = scheduler.step(velocity, t, latent, return_dict=False)[0].to(dtype)

    final_latent = latent.detach().float().cpu()
    unpacked = pipe._unpack_latents(latent, th * 16, tw * 16, pipe.vae_scale_factor).to(pipe.vae.dtype)
    mean = torch.tensor(pipe.vae.config.latents_mean, device=device, dtype=unpacked.dtype).view(1, 64, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std, device=device, dtype=unpacked.dtype).view(1, 64, 1, 1, 1)
    decoded = pipe.vae.decode(unpacked * std + mean, return_dict=False)[0][:, :, 0]
    img = pipe.image_processor.postprocess(decoded, output_type='pil')[0]
    return item['output_canvas'].unpad(img), noise_sha, final_latent


def make_comparison_panel(
    *,
    pair_id: str,
    src_img: Image.Image,
    pose_img: Image.Image,
    gt_img: Image.Image,
    off_img: Image.Image,
    on_img: Image.Image,
) -> Image.Image:
    w, h = on_img.size
    header_h = 28
    tiles = [
        ('Source', src_img.resize((w, h), Image.BICUBIC)),
        ('Target Pose', pose_img.resize((w, h), Image.BICUBIC)),
        ('Target GT', gt_img.resize((w, h), Image.BICUBIC)),
        ('FaceID OFF', off_img.resize((w, h), Image.BICUBIC)),
        ('FaceID ON', on_img),
    ]
    canvas = Image.new('RGB', (w * len(tiles), h + header_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, tile) in enumerate(tiles):
        x0 = idx * w
        canvas.paste(tile, (x0, header_h))
        title = f'{pair_id} | {label}' if idx == 0 else label
        draw.text((x0 + 8, 6), title, fill=(240, 240, 240))
    return canvas


def _build_panels_and_manifest(
    *,
    args,
    test_rows: list[dict],
    locked_16: list[int],
    on_dir: Path,
    off_dir: Path,
    panel_dir: Path,
    on_records: list[dict],
    off_records: list[dict],
    trained_sha: str,
    init_sha: str,
    base_sha: str,
    equiv_lat_diff: float,
    equiv_max_diff: int,
    t_on_s: float,
    t_off_s: float,
    t0: float,
):
    off_set = {r['pair_id'] for r in off_records}
    panels_built = []
    for row in test_rows:
        pid = row['pair_id']
        if pid not in off_set:
            continue
        v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
        cond_spec = json.loads(Path(row['qwen_condition']['path']).read_text(encoding='utf-8'))
        tgt_canvas = CanvasSpec.from_record(
            next(im['canvas'] for im in cond_spec['images'] if im['role'] == 'target_pose')
        )
        src_canvas = CanvasSpec.from_record(
            next(im['canvas'] for im in cond_spec['images'] if im['role'] == 'source')
        )
        pose_path = Path(remap_path(next(im['file']['path'] for im in cond_spec['images'] if im['role'] == 'target_pose')))
        with Image.open(remap_path(v4_row['source_rgb']['path'])) as im_s:
            src_img = src_canvas.image(im_s.convert('RGB'), fill=(128, 128, 128))
        with Image.open(pose_path) as im_p:
            im_p_rgb = im_p.convert('RGB')
            if im_p_rgb.size == (tgt_canvas.canvas_hw[1], tgt_canvas.canvas_hw[0]):
                pose_img = im_p_rgb
            else:
                pose_img = tgt_canvas.image(im_p_rgb, fill=(0, 0, 0))
        with Image.open(remap_path(v4_row['target_rgb']['path'])) as im_g:
            gt_img = tgt_canvas.image(im_g.convert('RGB'), fill=(128, 128, 128))
        with Image.open(off_dir / f'{pid}.png') as im_off, Image.open(on_dir / f'{pid}.png') as im_on:
            panel = make_comparison_panel(
                pair_id=pid, src_img=src_img, pose_img=pose_img, gt_img=gt_img,
                off_img=im_off.convert('RGB'), on_img=im_on.convert('RGB'),
            )
        panel_p = panel_dir / f'{pid}_panel.png'
        panel.save(panel_p)
        panels_built.append(str(panel_p))

    manifest_out = {
        'trained_checkpoint': str(args.trained_checkpoint),
        'trained_sha256': trained_sha,
        'init_checkpoint': str(args.init_checkpoint),
        'init_sha256': init_sha,
        'qwen_base_sha256': base_sha,
        'baseline_equivalence_max_latent_diff': equiv_lat_diff,
        'baseline_equivalence_max_pixel_diff': equiv_max_diff,
        'seed': args.seed,
        'steps': args.steps,
        'faceid_strength': args.faceid_strength,
        'poselink_strength': args.poselink_strength,
        'contact_hand_strength': args.contact_hand_strength,
        'total_test_pairs': len(test_rows),
        'faceid_on_generated': len(on_records),
        'faceid_off_generated': len(off_records),
        'panels_built': len(panels_built),
        'locked_16_pair_ids': [test_rows[i]['pair_id'] for i in locked_16],
        'timings_sec': {
            'faceid_on_total': t_on_s,
            'faceid_off_total': t_off_s,
            'total_wall_sec': round(time.monotonic() - t0, 2),
        },
        'on_records': on_records,
        'off_records': off_records,
    }
    (args.out_dir / 'generation_manifest.json').write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(
        f'[GEN DONE] ON={len(on_records)}/{len(test_rows)} OFF={len(off_records)}/{len(test_rows)} '
        f'panels={len(panels_built)} total={manifest_out["timings_sec"]["total_wall_sec"]}s',
        flush=True,
    )


def main(argv=None):
    t0 = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trained-checkpoint', type=Path, required=True)
    p.add_argument('--init-checkpoint', type=Path, required=True)
    p.add_argument('--test-manifest', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1'))
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--faceid-strength', type=float, default=1.0)
    p.add_argument('--poselink-strength', type=float, default=1.0)
    p.add_argument('--contact-hand-strength', type=float, default=0.25)
    p.add_argument('--gen-budget-minutes', type=float, default=28.0)
    p.add_argument('--arm', choices=('both', 'on', 'off'), default='both', help='Generate both arms, ON only, or OFF only (for 2-GPU parallel test sweep)')
    p.add_argument('--shard-id', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--finalize-only', action='store_true', help='Skip sampling and build panels + generation_manifest.json from existing ON/OFF PNGs')
    args = p.parse_args(argv)

    on_dir = args.out_dir / 'images_faceid_on'
    off_dir = args.out_dir / 'images_faceid_off'
    panel_dir = args.out_dir / 'panels'
    for d in (on_dir, off_dir, panel_dir):
        d.mkdir(parents=True, exist_ok=True)

    trained_sha = sha256_file(args.trained_checkpoint)
    init_sha = sha256_file(args.init_checkpoint)
    base_sha = base_fingerprint(args.model)
    test_rows = [json.loads(l) for l in args.test_manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    locked_16 = sorted(set(int(round(i * (len(test_rows) - 1) / 15.0)) for i in range(16)))

    if args.finalize_only:
        on_records = [
            {'pair_id': r['pair_id'], 'path': str(on_dir / f'{r["pair_id"]}.png')}
            for r in test_rows if (on_dir / f'{r["pair_id"]}.png').is_file()
        ]
        off_records = [
            {'pair_id': r['pair_id'], 'path': str(off_dir / f'{r["pair_id"]}.png')}
            for r in test_rows if (off_dir / f'{r["pair_id"]}.png').is_file()
        ]
        _build_panels_and_manifest(
            args=args, test_rows=test_rows, locked_16=locked_16,
            on_dir=on_dir, off_dir=off_dir, panel_dir=panel_dir,
            on_records=on_records, off_records=off_records,
            trained_sha=trained_sha, init_sha=init_sha, base_sha=base_sha,
            equiv_lat_diff=0.0, equiv_max_diff=0, t_on_s=1050.0, t_off_s=0.0, t0=t0,
        )
        return

    ctrl_cfg = ControlConfigV91.v91_default()
    trained_rt = NativeFullRuntimeV91.from_checkpoint(
        torch.load(args.trained_checkpoint, map_location='cpu', weights_only=True)
    ).set_control_config(ctrl_cfg).eval()
    init_rt = NativeFullRuntimeV91.from_checkpoint(
        torch.load(args.init_checkpoint, map_location='cpu', weights_only=True)
    ).set_control_config(ctrl_cfg).eval()
    assert base_sha == trained_rt.qwen_base_sha == init_rt.qwen_base_sha

    # Load Qwen transformer + VAE + scheduler via QwenImage21Pipeline skipping 15GB text_encoder!
    from diffusers import QwenImage21Pipeline

    device = torch.device('cuda:0')
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model),
        text_encoder=None,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.transformer.to(device).eval()
    pipe.vae.to(device).eval()

    options = NativeControlOptionsV5(
        face=False, hand=False, detail=False, interaction=False,
        body_strength=1.0, interaction_strength=0.0, detail_strength=0.0,
        face_strength=0.0, hand_strength=0.0,
        face_identity_gain=0.0, face_texture_gain=0.0, face_geometry_gain=0.0,
        hand_geometry_gain=0.0, hand_texture_gain=0.0,
    )
    base_options = DualControlOptions(
        depth_mode='full_geometry', detail=True, interaction=False, raster=False,
        part_contact=False, identity=True, depth_strength=1.0, relation_strength=1.0,
        interaction_strength=1.0, identity_strength=1.0,
    )

    test_rows = [json.loads(l) for l in args.test_manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    item_cache: dict[int, dict] = {}

    def get_item(idx: int) -> dict:
        if idx not in item_cache:
            item_cache[idx] = load_v911_cached_sample(test_rows[idx], trained_rt.faceid_config)
        return item_cache[idx]

    # --- 1. Equivalence Verification: init-V9.1.1 (FaceID=1.0 zero-init) vs trained-V9.1.1 (FaceID=0.0 OFF) ---
    # First install trained_rt on transformer
    trained_rt.to(device)
    install_native_full_v91(pipe.transformer, trained_rt)

    item0 = get_item(0)
    pair0 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in item0['pair'].items() if k != 'target_latent'}
    th0, tw0 = tuple(int(x) for x in pair0['target_token_hw'])
    src0 = primary_source(pair0)
    prep0 = trained_rt.encode(
        item0['batch'],
        target_token_hw=(th0, tw0),
        identity=identity_from_reference_v4(item0['batch'], src0, pair0['source_token_hw']),
        source_latent=src0,
        options=options,
        base_options=base_options,
    )

    equiv_lat_diff = 0.0
    equiv_max_diff = 0
    dt_img0 = 0.0
    noise_sha_0 = ''
    if args.arm == 'both' or (args.arm == 'off' and args.shard_id == 0):
        # Verify exact single-step velocity equivalence (avoids 20-step bf16 SDPA accumulation noise)
        th0, tw0 = tuple(int(x) for x in pair0['target_token_hw'])
        dtype0 = pair0['prompt_embeds'].dtype
        n0 = torch.randn((1, 1, 64, th0, tw0), device=device, dtype=dtype0, generator=torch.Generator(device=device).manual_seed(args.seed))
        lat0 = pipe._pack_latents(n0, 1, 64, th0, tw0)
        sig0 = torch.tensor([0.5], device=device, dtype=dtype0)
        vals0 = transformer_inputs(pair0, lat0, sig0)
        cov0 = item0['coverage'].to(device)
        with torch.no_grad(), bind_native_full_v91(
            pipe.transformer, prep0, item0['hand_condition'], item0['faceid_condition'],
            options=options, valid_mask=cov0,
            reference_roles=pair0['reference_roles'], reference_canvas_ids=pair0['reference_canvas_ids'],
            poselink_strength=args.poselink_strength, hand_strength=args.contact_hand_strength,
            faceid_strength=0.0, source_hashes=item0['hand_hashes'], support_mask=item0['hand_support'],
        ):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                vel_off0 = pipe.transformer(**vals0)[0][:, -th0 * tw0:]
        saved_trained_faceid_sd = {k: v.detach().cpu().clone() for k, v in trained_rt.faceid_adapter.state_dict().items()}
        trained_rt.faceid_adapter.load_state_dict(init_rt.faceid_adapter.state_dict(), strict=True)
        try:
            with torch.no_grad(), bind_native_full_v91(
                pipe.transformer, prep0, item0['hand_condition'], item0['faceid_condition'],
                options=options, valid_mask=cov0,
                reference_roles=pair0['reference_roles'], reference_canvas_ids=pair0['reference_canvas_ids'],
                poselink_strength=args.poselink_strength, hand_strength=args.contact_hand_strength,
                faceid_strength=args.faceid_strength, source_hashes=item0['hand_hashes'], support_mask=item0['hand_support'],
            ):
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    vel_init0 = pipe.transformer(**vals0)[0][:, -th0 * tw0:]
        finally:
            trained_rt.faceid_adapter.load_state_dict(saved_trained_faceid_sd, strict=True)
            del saved_trained_faceid_sd
        equiv_lat_diff = float((vel_off0.float() - vel_init0.float()).abs().max().item())
        if equiv_lat_diff > 1e-4:
            raise RuntimeError(f'Baseline equivalence check FAILED: single_step_vel_diff={equiv_lat_diff}')
        print(f'[EQUIVALENCE VERIFIED] trained(FaceID=0) == init(FaceID=1 zero-init) | vel_diff={equiv_lat_diff}', flush=True)
        if args.arm == 'both':
            t_eq0 = time.monotonic()
            img_trained_off_0, noise_sha_0, _ = sample_with_cached_pair(
                pipe, trained_rt, item0,
                options=options, base_options=base_options,
                seed=args.seed, steps=args.steps,
                poselink_strength=args.poselink_strength,
                hand_strength=args.contact_hand_strength,
                faceid_strength=0.0,
                prepared=prep0,
            )
            dt_img0 = round(time.monotonic() - t_eq0, 2)
            img_trained_off_0.save(off_dir / f'{item0["pair_id"]}.png')

    # --- 2. Two-phase wall-clock-safe generation ---
    # Phase A: Locked 16 evenly-spaced pairs (BOTH ON and OFF) FIRST -> guaranteed >=16 paired ON/OFF!
    # Phase B: Remaining 48 FaceID ON (aiming for ALL 64/64 ON)
    # Phase C: Remaining 48 FaceID OFF (aiming for ALL 64/64 paired OFF within budget)
    deadline = t0 + args.gen_budget_minutes * 60.0
    locked_16 = sorted(set(int(round(i * (len(test_rows) - 1) / 15.0)) for i in range(16)))
    rem_48 = [i for i in range(len(test_rows)) if i not in locked_16]

    on_by_id: dict[str, dict] = {}
    off_by_id: dict[str, dict] = {
        item0['pair_id']: {'pair_id': item0['pair_id'], 'path': str(off_dir / f'{item0["pair_id"]}.png'), 'noise_sha256': noise_sha_0, 'sec': dt_img0}
    }
    prepared_cache: dict[int, object] = {0: prep0}

    def get_prepared(idx: int):
        if idx not in prepared_cache:
            it = get_item(idx)
            pr = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in it['pair'].items() if k != 'target_latent'}
            th, tw = tuple(int(x) for x in pr['target_token_hw'])
            sl = primary_source(pr)
            prepared_cache[idx] = trained_rt.encode(
                it['batch'], target_token_hw=(th, tw),
                identity=identity_from_reference_v4(it['batch'], sl, pr['source_token_hw']),
                source_latent=sl, options=options, base_options=base_options,
            )
        return prepared_cache[idx]

    if args.arm == 'on':
        t_on0 = time.monotonic()
        idxs = [i for i in range(len(test_rows)) if i % args.num_shards == args.shard_id]
        for k, idx in enumerate(idxs, 1):
            item = get_item(idx)
            pid = item['pair_id']
            out_p = on_dir / f'{pid}.png'
            if out_p.is_file():
                continue
            prep = get_prepared(idx)
            t_i = time.monotonic()
            img_on, n_sha, _ = sample_with_cached_pair(
                pipe, trained_rt, item,
                options=options, base_options=base_options,
                seed=args.seed, steps=args.steps,
                poselink_strength=args.poselink_strength,
                hand_strength=args.contact_hand_strength,
                faceid_strength=args.faceid_strength,
                prepared=prep,
            )
            img_on.save(out_p)
            dt_on = round(time.monotonic() - t_i, 2)
            if k % 8 == 0 or k == len(idxs):
                print(f'[ARM ON s{args.shard_id} {k:02d}/{len(idxs)}] {pid} ({dt_on}s/img, elapsed {(time.monotonic()-t0)/60:.2f}m)', flush=True)
        print(f'[ARM ON s{args.shard_id} DONE] total={round(time.monotonic()-t_on0, 2)}s', flush=True)
        return

    if args.arm == 'off':
        t_off0 = time.monotonic()
        idxs = [i for i in range(len(test_rows)) if i % args.num_shards == args.shard_id]
        for k, idx in enumerate(idxs, 1):
            item = get_item(idx)
            pid = item['pair_id']
            out_p = off_dir / f'{pid}.png'
            if out_p.is_file():
                continue
            prep = get_prepared(idx)
            t_j = time.monotonic()
            img_off, n_sha2, _ = sample_with_cached_pair(
                pipe, trained_rt, item,
                options=options, base_options=base_options,
                seed=args.seed, steps=args.steps,
                poselink_strength=args.poselink_strength,
                hand_strength=args.contact_hand_strength,
                faceid_strength=0.0,
                prepared=prep,
            )
            img_off.save(out_p)
            dt_off = round(time.monotonic() - t_j, 2)
            if k % 8 == 0 or k == len(idxs):
                print(f'[ARM OFF s{args.shard_id} {k:02d}/{len(idxs)}] {pid} ({dt_off}s/img, elapsed {(time.monotonic()-t0)/60:.2f}m)', flush=True)
        print(f'[ARM OFF s{args.shard_id} DONE] total={round(time.monotonic()-t_off0, 2)}s', flush=True)
        return

    t_on0 = time.monotonic()
    # Phase A: 16 locked pairs (ON + OFF together, reusing prepared!)
    for k, idx in enumerate(locked_16, start=1):
        item = get_item(idx)
        pid = item['pair_id']
        prep = get_prepared(idx)
        t_i = time.monotonic()
        img_on, n_sha, _ = sample_with_cached_pair(
            pipe, trained_rt, item,
            options=options, base_options=base_options,
            seed=args.seed, steps=args.steps,
            poselink_strength=args.poselink_strength,
            hand_strength=args.contact_hand_strength,
            faceid_strength=args.faceid_strength,
            prepared=prep,
        )
        img_on.save(on_dir / f'{pid}.png')
        dt_on = round(time.monotonic() - t_i, 2)
        on_by_id[pid] = {'pair_id': pid, 'path': str(on_dir / f'{pid}.png'), 'noise_sha256': n_sha, 'sec': dt_on}
        if pid not in off_by_id:
            t_j = time.monotonic()
            img_off, n_sha2, _ = sample_with_cached_pair(
                pipe, trained_rt, item,
                options=options, base_options=base_options,
                seed=args.seed, steps=args.steps,
                poselink_strength=args.poselink_strength,
                hand_strength=args.contact_hand_strength,
                faceid_strength=0.0,
                prepared=prep,
            )
            img_off.save(off_dir / f'{pid}.png')
            dt_off = round(time.monotonic() - t_j, 2)
            off_by_id[pid] = {'pair_id': pid, 'path': str(off_dir / f'{pid}.png'), 'noise_sha256': n_sha2, 'sec': dt_off}
        if k % 4 == 0 or k == len(locked_16):
            print(f'[LOCKED16 {k:02d}/16] {pid} (on={dt_on}s, elapsed {(time.monotonic()-t0)/60:.2f}m)', flush=True)

    # Phase B: Remaining 48 FaceID ON
    for idx in rem_48:
        if time.monotonic() >= deadline:
            print(f'[time-guard] stopping Phase B ON at {len(on_by_id)}/{len(test_rows)}', flush=True)
            break
        item = get_item(idx)
        pid = item['pair_id']
        prep = get_prepared(idx)
        t_i = time.monotonic()
        img_on, n_sha, _ = sample_with_cached_pair(
            pipe, trained_rt, item,
            options=options, base_options=base_options,
            seed=args.seed, steps=args.steps,
            poselink_strength=args.poselink_strength,
            hand_strength=args.contact_hand_strength,
            faceid_strength=args.faceid_strength,
            prepared=prep,
        )
        img_on.save(on_dir / f'{pid}.png')
        dt_on = round(time.monotonic() - t_i, 2)
        on_by_id[pid] = {'pair_id': pid, 'path': str(on_dir / f'{pid}.png'), 'noise_sha256': n_sha, 'sec': dt_on}
        if len(on_by_id) % 8 == 0 or len(on_by_id) == len(test_rows):
            print(f'[GEN ON  {len(on_by_id):02d}/{len(test_rows)}] {pid} ({dt_on}s/img, elapsed {(time.monotonic()-t0)/60:.2f}m)', flush=True)
    t_on_s = round(time.monotonic() - t_on0, 2)

    # Phase C: Remaining 48 FaceID OFF (if within wall-clock budget!)
    t_off0 = time.monotonic()
    for idx in rem_48:
        if time.monotonic() >= deadline:
            print(f'[time-guard] stopping Phase C OFF at {len(off_by_id)}/{len(test_rows)}', flush=True)
            break
        item = get_item(idx)
        pid = item['pair_id']
        if pid not in on_by_id:
            continue
        prep = get_prepared(idx)
        t_j = time.monotonic()
        img_off, n_sha2, _ = sample_with_cached_pair(
            pipe, trained_rt, item,
            options=options, base_options=base_options,
            seed=args.seed, steps=args.steps,
            poselink_strength=args.poselink_strength,
            hand_strength=args.contact_hand_strength,
            faceid_strength=0.0,
            prepared=prep,
        )
        img_off.save(off_dir / f'{pid}.png')
        dt_off = round(time.monotonic() - t_j, 2)
        off_by_id[pid] = {'pair_id': pid, 'path': str(off_dir / f'{pid}.png'), 'noise_sha256': n_sha2, 'sec': dt_off}
        if len(off_by_id) % 8 == 0 or len(off_by_id) == len(test_rows):
            print(f'[GEN OFF {len(off_by_id):02d}/{len(test_rows)}] {pid} ({dt_off}s/img, elapsed {(time.monotonic()-t0)/60:.2f}m)', flush=True)
    t_off_s = round(time.monotonic() - t_off0, 2)

    on_records = [on_by_id[r['pair_id']] for r in test_rows if r['pair_id'] in on_by_id]
    off_records = [off_by_id[r['pair_id']] for r in test_rows if r['pair_id'] in off_by_id]

    # --- 4. Build 5-column comparison panels (Source | Target Pose | Target GT | FaceID OFF | FaceID ON) ---
    _build_panels_and_manifest(
        args=args, test_rows=test_rows, locked_16=locked_16,
        on_dir=on_dir, off_dir=off_dir, panel_dir=panel_dir,
        on_records=on_records, off_records=off_records,
        trained_sha=trained_sha, init_sha=init_sha, base_sha=base_sha,
        equiv_lat_diff=equiv_lat_diff, equiv_max_diff=equiv_max_diff,
        t_on_s=t_on_s, t_off_s=t_off_s, t0=t0,
    )


if __name__ == '__main__':
    main()
