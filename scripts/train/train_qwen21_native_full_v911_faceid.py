#!/usr/bin/env python3
"""Native V9.1.1 Identity-Only FaceID SFT trainer (single-person XHS fast 90-min experiment).

Reuses Qwen-Image-2.1 FM sigma/noise/velocity conventions and pre-cached latents/geometry/FaceID V2
features without modifying Body, PoseLink, Interaction, Contact Hand V3, or Qwen weights.
Runs the mandatory 2-update real gradient gate before continuing within the strict wall-clock budget.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.canvas_contract import CanvasSpec
from src.pose_control.contact_hand_adapter.runtime import base_fingerprint
from src.pose_control.native_faceid.contracts import FaceIDCondition, SourceFaceFeatures
from src.pose_control.native_faceid.routing import build_faceid_routing_from_native
from src.pose_control.qwen21_full.native_full_assets import read_record
from src.pose_control.qwen21_full.native_full_data import BODY_SCHEMA, _rgb, collate_native_full_v4
from src.pose_control.qwen21_full.native_local_condition import LOCAL_SCHEMA
from src.pose_control.qwen21_full.native_v5.contracts import (
    DETAIL_SCHEMA,
    NativeControlOptionsV5,
    NativeDetailReferencesV5,
)
from src.pose_control.qwen21_full.native_v5.data import read_sidecar
from src.pose_control.qwen21_full.native_v6.conditioning import primary_source
from src.pose_control.qwen21_full.native_v62.data import collate_native_full_v62
from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition
from src.pose_control.qwen21_full.native_v91 import (
    ARCHITECTURE,
    ControlConfigV91,
    NativeFullRuntimeV91,
    bind_native_full_v91,
    install_native_full_v91,
)
from src.pose_control.qwen21_full.native_dual_depth import DualControlOptions
from src.pose_control.qwen21_full.native_full_data import identity_from_reference_v4
from src.pose_control.qwen21_full.qwen_runtime import transformer_inputs
from src.pose_edit.common import sha256_file

OLD_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single)/'
NEW_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single-rl)/'


def remap_path(path_str: str) -> str:
    if isinstance(path_str, str) and path_str.startswith(OLD_DS_PREFIX):
        cand = path_str.replace(OLD_DS_PREFIX, NEW_DS_PREFIX, 1)
        if not Path(path_str).exists() and Path(cand).exists():
            return cand
    return path_str


def remap_spec_for_runtime(spec: dict) -> dict:
    out = json.loads(json.dumps(spec))
    for im in out.get('images', []):
        if isinstance(im.get('file'), dict) and 'path' in im['file']:
            im['file']['path'] = remap_path(im['file']['path'])
    return out


def load_v911_cached_sample(row: dict, faceid_config) -> dict:
    """Load one pre-cached single-person sample (body, local, hand, FaceID V2 cache, Qwen latent cache)."""
    v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
    sample = read_record(v4_row['body'], schema=BODY_SCHEMA)
    local = read_record(v4_row['local'], schema=LOCAL_SCHEMA).validate()
    detail = read_sidecar(row['detail'], NativeDetailReferencesV5, DETAIL_SCHEMA)
    source_canvas = CanvasSpec.from_record(sample['source_canvas'])
    target_canvas = CanvasSpec.from_record(sample['target_canvas'])
    sample.update(
        native_scene_kind=v4_row['scene_kind'],
        local_condition_v4=local,
        detail_references_v5=detail,
        src_image=_rgb(v4_row['source_rgb'], source_canvas),
        supervised_target_rgb=False,
        data_profile=v4_row.get('data_profile', 'full_smplx'),
    )
    batch = collate_native_full_v62([sample])

    qwen_pair = torch.load(row['qwen_cache']['path'], map_location='cpu', weights_only=False)
    cond_spec = remap_spec_for_runtime(json.loads(Path(row['qwen_condition']['path']).read_text(encoding='utf-8')))

    # Contact Hand V3 condition
    hand_cond, hand_hashes, hand_support = prepare_hand_condition(batch, target_canvas, cond_spec)

    # FaceID V2 cached features + Target routing (separating FaceID injection mask vs Face Loss mask!)
    fid_cache_raw = torch.load(row['faceid_cache']['path'], map_location='cpu', weights_only=True)
    th, tw = tuple(int(x) for x in qwen_pair['target_token_hw'])
    coverage = F.avg_pool2d(batch['valid_image_mask'].float(), 16).flatten(1)

    routing_inject = build_faceid_routing_from_native(
        local, token_hw=(th, tw), valid_mask=coverage, config=faceid_config
    )
    routing_loss = build_faceid_routing_from_native(
        local,
        token_hw=(th, tw),
        valid_mask=coverage,
        config=replace(faceid_config, mask_feather_kernel=1),
    )

    p_count = routing_inject.person_weights.shape[1]
    g_tensor = torch.zeros((1, p_count, faceid_config.global_id_dim), dtype=torch.float32)
    l_tensor = torch.zeros((1, p_count, faceid_config.local_feature_tokens, faceid_config.local_feature_dim), dtype=torch.float32)
    v_tensor = torch.zeros((1, p_count), dtype=torch.bool)
    q_tensor = torch.zeros((1, p_count), dtype=torch.float32)
    g_tensor[0, 0] = fid_cache_raw['global_id'].float()
    l_tensor[0, 0] = fid_cache_raw['local_features'].float()
    v_tensor[0, 0] = bool(fid_cache_raw['valid'])
    q_tensor[0, 0] = float(fid_cache_raw['quality'])
    src_sha = str(fid_cache_raw['source_sha256'])
    shas = (src_sha,) + (None,) * (p_count - 1)

    features = SourceFaceFeatures(
        global_id=g_tensor,
        local_features=l_tensor,
        valid=v_tensor,
        quality=q_tensor,
        person_ids=routing_inject.person_ids,
        source_sha256s=(shas,),
        metadata=({
            'pair_id': row['pair_id'],
            'cache_schema': fid_cache_raw.get('schema'),
            'quality_mode': fid_cache_raw.get('quality_mode', 'detector_only'),
        },),
    ).validate()
    faceid_cond = FaceIDCondition(features=features, routing=routing_inject).validate()

    # Exact unfeathered Target legal visible Face Loss Mask [1, N]
    face_loss_mask = routing_loss.person_weights[:, 0].clamp(0.0, 1.0)
    face_inject_mask = routing_inject.person_weights[:, 0].clamp(0.0, 1.0)

    return {
        'pair_id': row['pair_id'],
        'batch': batch,
        'pair': qwen_pair,
        'hand_condition': hand_cond,
        'hand_hashes': hand_hashes,
        'hand_support': hand_support,
        'faceid_condition': faceid_cond,
        'coverage': coverage,
        'face_loss_mask': face_loss_mask,
        'face_inject_mask': face_inject_mask,
    }


def tensor_checksum(t: torch.Tensor) -> str:
    arr = t.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()[:16]


def snapshot_frozen_weights(model: torch.nn.Module, runtime: NativeFullRuntimeV91) -> dict[str, str]:
    """Sample deterministic checksums across every frozen subsystem (Qwen + Body + PoseLink + Interaction + Hand)."""
    snaps = {}
    for name, p in runtime.named_parameters():
        if not p.requires_grad:
            snaps['rt:' + name] = tensor_checksum(p)
    # Sample representative frozen Qwen transformer weights (first/mid/last blocks + proj_out)
    for name, p in model.named_parameters():
        if not p.requires_grad and not name.startswith(('native_', 'contact_hand_')):
            if any(tok in name for tok in ('img_in.', 'transformer_blocks.0.attn.to_q', 'transformer_blocks.15.attn.to_q', 'transformer_blocks.31.attn.to_q', 'proj_out.')):
                snaps['qwen:' + name] = tensor_checksum(p)
    return snaps


def verify_frozen_unchanged(model: torch.nn.Module, runtime: NativeFullRuntimeV91, snaps: dict[str, str]) -> dict:
    drifted = []
    grad_leaks = []
    for name, p in runtime.named_parameters():
        if not p.requires_grad:
            if p.grad is not None and p.grad.abs().sum().item() > 0:
                grad_leaks.append('rt:' + name)
            if snaps.get('rt:' + name) != tensor_checksum(p):
                drifted.append('rt:' + name)
    for name, p in model.named_parameters():
        if not p.requires_grad and not name.startswith(('native_', 'contact_hand_')):
            if p.grad is not None and p.grad.abs().sum().item() > 0:
                grad_leaks.append('qwen:' + name)
            key = 'qwen:' + name
            if key in snaps and snaps[key] != tensor_checksum(p):
                drifted.append(key)
    return {'checked_tensors': len(snaps), 'drifted': drifted, 'grad_leaks': grad_leaks, 'ok': not drifted and not grad_leaks}


def save_checkpoint_atomic(runtime: NativeFullRuntimeV91, out_path: Path, metadata: dict) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix('.tmp')
    if tmp_path.exists():
        tmp_path.unlink()
    torch.save(runtime.checkpoint_payload(metadata=metadata), tmp_path)
    os.replace(tmp_path, out_path)
    return sha256_file(out_path)


def main(argv=None):
    t_wall_start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-checkpoint', type=Path, required=True)
    p.add_argument('--init-sha', required=True)
    p.add_argument('--train-manifest', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1'))
    p.add_argument('--target-updates', type=int, default=80)
    p.add_argument('--max-updates', type=int, default=120)
    p.add_argument('--grad-accum', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-updates', type=int, default=5)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--global-fm-weight', type=float, default=0.3)
    p.add_argument('--face-roi-fm-weight', type=float, default=0.7)
    p.add_argument('--faceid-strength', type=float, default=1.0)
    p.add_argument('--poselink-strength', type=float, default=1.0)
    p.add_argument('--contact-hand-strength', type=float, default=0.25)
    p.add_argument('--save-every', type=int, default=20)
    p.add_argument('--train-budget-minutes', type=float, default=42.0, help='Hard monotonic wall-clock budget for training phase')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / 'train_log.jsonl'

    # Deterministic seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 1. Verify init checkpoint SHA256 & load NativeFullRuntimeV91
    actual_init_sha = sha256_file(args.init_checkpoint)
    if actual_init_sha != args.init_sha:
        raise ValueError(f'Init checkpoint SHA256 mismatch: expected {args.init_sha}, got {actual_init_sha}')

    saved = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True)
    ctrl_cfg = ControlConfigV91.v91_default()
    assert ctrl_cfg.spatial.enabled is False and ctrl_cfg.face_id_residual_cap is None
    runtime = NativeFullRuntimeV91.from_checkpoint(saved).set_control_config(ctrl_cfg)
    runtime.set_trainability('faceid-only')

    # Strictly verify trainable parameter set == faceid_adapter.* ONLY
    trainable_named = [(n, param) for n, param in runtime.named_parameters() if param.requires_grad]
    non_faceid_trainable = [n for n, _ in trainable_named if not n.startswith('faceid_adapter.')]
    if non_faceid_trainable:
        raise RuntimeError(f'Non-FaceID parameters unexpectedly trainable: {non_faceid_trainable[:5]}')
    trainable_param_count = sum(param.numel() for _, param in trainable_named)
    total_runtime_params = sum(param.numel() for param in runtime.parameters())
    assert all(param.dtype == torch.float32 for param in runtime.parameters()), 'Adapter weights must stay FP32'

    # Verify Qwen base fingerprint
    actual_base_sha = base_fingerprint(args.model)
    if actual_base_sha != runtime.qwen_base_sha:
        raise ValueError(f'Qwen base SHA differs: expected {runtime.qwen_base_sha}, got {actual_base_sha}')

    # 2. Load QwenImage21Transformer2DModel directly (no VAE/text_encoder needed during cached FM training!)
    t_load0 = time.monotonic()
    from diffusers import QwenImage21Transformer2DModel

    device = torch.device('cuda:0')
    transformer = QwenImage21Transformer2DModel.from_pretrained(
        str(args.model), subfolder='transformer', torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    transformer.requires_grad_(False)
    transformer.eval()
    runtime.to(device)
    runtime.eval()
    runtime.faceid_adapter.train()

    install_info = install_native_full_v91(transformer, runtime)
    transformer.enable_gradient_checkpointing()
    t_load_s = round(time.monotonic() - t_load0, 2)

    # Snapshot frozen weights BEFORE any update
    frozen_snaps = snapshot_frozen_weights(transformer, runtime)

    # 3. Lazy-load & cache train_192 rows on first access (avoids 2-minute upfront stall before gate!)
    t_data0 = time.monotonic()
    train_rows = [json.loads(l) for l in args.train_manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    sample_cache: dict[int, dict] = {}

    def get_sample(idx: int) -> dict:
        if idx not in sample_cache:
            sample_cache[idx] = load_v911_cached_sample(train_rows[idx], runtime.faceid_config)
        return sample_cache[idx]

    t_data_s = round(time.monotonic() - t_data0, 2)
    print(
        f'[setup] indexed {len(train_rows)} samples in {t_data_s}s | transformer+v911 in {t_load_s}s | '
        f'trainable={trainable_param_count:,} / {total_runtime_params:,}',
        flush=True,
    )

    # Fixed V9.1.1 Native options (legacy Face/Detail/Hand strictly OFF)
    native_options = NativeControlOptionsV5(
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

    def encode_native_frozen(item: dict) -> tuple[object, dict]:
        pair = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in item['pair'].items()}
        th, tw = tuple(int(x) for x in pair['target_token_hw'])
        with torch.no_grad():
            source_lat = primary_source(pair)
            identity = identity_from_reference_v4(item['batch'], source_lat, pair['source_token_hw'])
            prepared = runtime.encode(
                item['batch'],
                target_token_hw=(th, tw),
                identity=identity,
                source_latent=source_lat,
                options=native_options,
                base_options=base_options,
            )
        return prepared, pair

    def forward_microstep(item: dict, *, sigma: torch.Tensor, noise: torch.Tensor, faceid_strength: float):
        prepared, pair = encode_native_frozen(item)
        th, tw = tuple(int(x) for x in pair['target_token_hw'])
        target_lat = pair['target_latent']
        noisy = (1.0 - sigma[:, None, None]) * target_lat.float() + sigma[:, None, None] * noise.float()
        vel_target = noise.float() - target_lat.float()
        values = transformer_inputs(pair, noisy.to(target_lat.dtype), sigma)

        coverage = item['coverage'].to(device)
        face_loss_mask = item['face_loss_mask'].to(device)
        face_inject_mask = item['face_inject_mask'].to(device)

        with bind_native_full_v91(
            transformer,
            prepared,
            item['hand_condition'],
            item['faceid_condition'],
            options=native_options,
            valid_mask=coverage,
            reference_roles=pair['reference_roles'],
            reference_canvas_ids=pair['reference_canvas_ids'],
            poselink_strength=args.poselink_strength,
            hand_strength=args.contact_hand_strength,
            faceid_strength=faceid_strength,
            source_hashes=item['hand_hashes'],
            support_mask=item['hand_support'],
        ):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred = transformer(**values)[0][:, -th * tw:]

        pred_f = pred.float()
        sq_err = (pred_f - vel_target).square()  # [1, N, C]
        c_dim = sq_err.shape[-1]

        w_glob = coverage.float().unsqueeze(-1)  # [1, N, 1]
        loss_global = (sq_err * w_glob).sum() / (w_glob.sum().clamp_min(1e-6) * c_dim)

        w_face = face_loss_mask.float().unsqueeze(-1)  # [1, N, 1]
        face_tok_sum = float(w_face.sum().item())
        if face_tok_sum <= 1e-6:
            raise RuntimeError(f'Empty face loss mask on pair {item["pair_id"]}')
        loss_face = (sq_err * w_face).sum() / (w_face.sum().clamp_min(1e-6) * c_dim)

        total_loss = args.global_fm_weight * loss_global + args.face_roi_fm_weight * loss_face
        stats = {
            'pair_id': item['pair_id'],
            'sigma': float(sigma[0].item()),
            'loss_total': float(total_loss.detach().item()),
            'loss_global': float(loss_global.detach().item()),
            'loss_face': float(loss_face.detach().item()),
            'face_loss_mask_tokens': int((face_loss_mask > 0).sum().item()),
            'face_loss_mask_sum': round(face_tok_sum, 4),
            'face_inject_mask_tokens': int((face_inject_mask > 0).sum().item()),
            'face_inject_mask_sum': round(float(face_inject_mask.sum().item()), 4),
            'token_hw': [th, tw],
        }
        return pred_f, total_loss, stats

    # -----------------------------------------------------------------------
    # 4. REAL GRADIENT GATE (Section 7: 7 mandatory checks across 2 real updates)
    # -----------------------------------------------------------------------
    t_gate0 = time.monotonic()
    noise_gen = torch.Generator(device=device).manual_seed(args.seed)
    optimizer = torch.optim.AdamW(
        [param for _, param in trainable_named],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    def lr_for_update(upd_idx: int) -> float:
        # 1-based upd_idx; linear warmup for 1..warmup_updates, then constant lr
        if args.warmup_updates > 0 and upd_idx <= args.warmup_updates:
            return args.lr * (float(upd_idx) / float(args.warmup_updates))
        return args.lr

    # Check 1: Initial FaceID residual is strictly 0.0 (ON == OFF bit-for-bit on real sample 0!)
    s0 = get_sample(0)
    gate_sigma0 = torch.tensor([0.5], device=device)
    gate_noise0 = torch.randn(s0['pair']['target_latent'].shape, device=device, dtype=s0['pair']['target_latent'].dtype, generator=noise_gen)
    with torch.no_grad():
        pred_off, _, _ = forward_microstep(s0, sigma=gate_sigma0, noise=gate_noise0, faceid_strength=0.0)
        pred_on_init, _, s0_stats = forward_microstep(s0, sigma=gate_sigma0, noise=gate_noise0, faceid_strength=args.faceid_strength)
        init_max_diff = float((pred_on_init - pred_off).abs().max().item())
        if init_max_diff != 0.0:
            raise RuntimeError(f'Gate check 1 FAILED: initial zero-init FaceID diff={init_max_diff} != 0.0')

    # Deterministic shuffled training order across epochs
    order_rng = random.Random(args.seed)
    sample_order = list(range(len(train_rows)))
    order_rng.shuffle(sample_order)
    cursor = 0

    def next_sample() -> dict:
        nonlocal cursor
        if cursor >= len(sample_order):
            order_rng.shuffle(sample_order)
            cursor = 0
        item = get_sample(sample_order[cursor])
        cursor += 1
        return item

    def grad_norm_of(prefix: str) -> float:
        sq = 0.0
        for n, param in runtime.named_parameters():
            if n.startswith(prefix) and param.grad is not None:
                sq += float(param.grad.detach().float().square().sum().item())
        return math.sqrt(sq)

    def run_one_update(upd_idx: int) -> dict:
        t_u0 = time.monotonic()
        cur_lr = lr_for_update(upd_idx)
        for pg in optimizer.param_groups:
            pg['lr'] = cur_lr
        optimizer.zero_grad(set_to_none=True)

        micro_logs = []
        for _ in range(args.grad_accum):
            item = next_sample()
            sigma = torch.rand((1,), device=device, generator=noise_gen).clamp(1e-3, 1.0 - 1e-3)
            noise = torch.randn(
                item['pair']['target_latent'].shape,
                device=device,
                dtype=item['pair']['target_latent'].dtype,
                generator=noise_gen,
            )
            _, loss, st = forward_microstep(item, sigma=sigma, noise=noise, faceid_strength=args.faceid_strength)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at update {upd_idx} pair {item["pair_id"]}: {loss}')
            (loss / float(args.grad_accum)).backward()
            micro_logs.append(st)

        # Measure per-submodule gradient norms before clipping
        g_up = grad_norm_of('faceid_adapter.attention.output_heads.')
        g_up_only = math.sqrt(sum(
            float(param.grad.detach().float().square().sum().item())
            for n, param in runtime.named_parameters()
            if n.startswith('faceid_adapter.attention.output_heads.') and n.endswith('.up.weight') and param.grad is not None
        ))
        g_down_only = math.sqrt(sum(
            float(param.grad.detach().float().square().sum().item())
            for n, param in runtime.named_parameters()
            if n.startswith('faceid_adapter.attention.output_heads.') and n.endswith('.down.weight') and param.grad is not None
        ))
        g_resampler = grad_norm_of('faceid_adapter.resampler.')
        g_kv = math.sqrt(
            grad_norm_of('faceid_adapter.attention.k_proj.') ** 2
            + grad_norm_of('faceid_adapter.attention.v_proj.') ** 2
        )
        g_gate = grad_norm_of('faceid_adapter.attention.semantic_gate.')

        total_grad_norm = float(torch.nn.utils.clip_grad_norm_(
            [param for _, param in trainable_named], args.max_grad_norm
        ).item())
        if not math.isfinite(total_grad_norm):
            raise RuntimeError(f'Non-finite grad norm at update {upd_idx}: {total_grad_norm}')

        optimizer.step()
        dt = time.monotonic() - t_u0
        rec = {
            'update': upd_idx,
            'lr': cur_lr,
            'loss_total': round(float(np.mean([m['loss_total'] for m in micro_logs])), 6),
            'loss_global': round(float(np.mean([m['loss_global'] for m in micro_logs])), 6),
            'loss_face': round(float(np.mean([m['loss_face'] for m in micro_logs])), 6),
            'grad_norm_total': float(total_grad_norm),
            'grad_norm_up': float(g_up_only),
            'grad_norm_down': float(g_down_only),
            'grad_norm_resampler': float(g_resampler),
            'grad_norm_kv': float(g_kv),
            'grad_norm_gate': float(g_gate),
            'face_loss_mask_tokens_mean': round(float(np.mean([m['face_loss_mask_tokens'] for m in micro_logs])), 2),
            'face_inject_mask_tokens_mean': round(float(np.mean([m['face_inject_mask_tokens'] for m in micro_logs])), 2),
            'pairs': [m['pair_id'] for m in micro_logs],
            'sigmas': [round(m['sigma'], 4) for m in micro_logs],
            'update_sec': round(dt, 3),
            'elapsed_min': round((time.monotonic() - t_wall_start) / 60.0, 2),
            'peak_vram_gb': round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
        }
        with log_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return rec

    # Execute Updates 1 and 2 as the Real Gradient Gate
    u1 = run_one_update(1)
    if u1['grad_norm_up'] <= 0.0:
        raise RuntimeError(f'Gate check 2 FAILED: step-1 up.weight grad norm is {u1["grad_norm_up"]}')

    u2 = run_one_update(2)
    if u2['grad_norm_resampler'] <= 0.0 or u2['grad_norm_kv'] <= 0.0 or u2['grad_norm_gate'] <= 0.0:
        raise RuntimeError(
            f'Gate check 3 FAILED: step-2 upstream grads resampler={u2["grad_norm_resampler"]}, '
            f'kv={u2["grad_norm_kv"]}, gate={u2["grad_norm_gate"]}'
        )

    frozen_after_gate = verify_frozen_unchanged(transformer, runtime, frozen_snaps)
    if not frozen_after_gate['ok']:
        raise RuntimeError(f'Gate check 4 FAILED: frozen drift/leak={frozen_after_gate}')

    # Measure active FaceID residual magnitude after 2 updates (finite & non-zero)
    with torch.no_grad():
        pred_after_u2, _, _ = forward_microstep(s0, sigma=gate_sigma0, noise=gate_noise0, faceid_strength=args.faceid_strength)
        post_u2_diff = float((pred_after_u2 - pred_off).abs().max().item())
        if not math.isfinite(post_u2_diff) or post_u2_diff <= 0.0:
            raise RuntimeError(f'Gate check 6 FAILED: post-u2 diff={post_u2_diff}')

    t_gate_s = round(time.monotonic() - t_gate0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    sec_per_update_est = max(u2['update_sec'], 0.5)
    remaining_budget_s = max(0.0, args.train_budget_minutes * 60.0 - (time.monotonic() - t_wall_start))
    est_feasible_updates = int(2 + remaining_budget_s / sec_per_update_est)
    planned_updates = min(args.max_updates, max(args.target_updates, est_feasible_updates))
    planned_updates = min(planned_updates, args.max_updates)

    gate_report = {
        'passed': True,
        'check_1_init_zero_diff': init_max_diff,
        'check_2_step1_up_grad_norm': u1['grad_norm_up'],
        'check_3_step2_grads': {
            'resampler': u2['grad_norm_resampler'],
            'kv': u2['grad_norm_kv'],
            'semantic_gate': u2['grad_norm_gate'],
            'down': u2['grad_norm_down'],
            'up': u2['grad_norm_up'],
        },
        'check_4_frozen_verified': frozen_after_gate,
        'check_5_sample0_face_roi': {
            'face_inject_mask_tokens': s0_stats['face_inject_mask_tokens'],
            'face_loss_mask_tokens': s0_stats['face_loss_mask_tokens'],
        },
        'check_6_finite_post_u2_diff': post_u2_diff,
        'check_7_throughput': {
            'peak_vram_gb': peak_vram_gb,
            'update1_sec': u1['update_sec'],
            'update2_sec': u2['update_sec'],
            'remaining_train_budget_sec': round(remaining_budget_s, 1),
            'estimated_feasible_updates': est_feasible_updates,
            'planned_max_updates': planned_updates,
        },
        'gate_elapsed_sec': t_gate_s,
    }
    (args.out_dir / 'gradient_gate_report.json').write_text(
        json.dumps(gate_report, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(f'[GATE PASSED] {json.dumps(gate_report["check_3_step2_grads"])} | vram={peak_vram_gb}GB | u2={u2["update_sec"]}s', flush=True)

    # -----------------------------------------------------------------------
    # 5. MAIN SFT TRAINING LOOP (strict monotonic wall-clock guard)
    # -----------------------------------------------------------------------
    t_train0 = time.monotonic()
    deadline = t_wall_start + args.train_budget_minutes * 60.0
    history = [u1, u2]
    checkpoints_saved = []
    completed_updates = 2
    stop_reason = 'reached_max_updates'

    for upd in range(3, args.max_updates + 1):
        # Reserve 25 seconds for final checkpoint save & verification
        if time.monotonic() + 25.0 >= deadline:
            stop_reason = 'wall_clock_budget_reached'
            print(f'[time-guard] stopping cleanly after update {completed_updates} (elapsed {(time.monotonic()-t_wall_start)/60:.2f}m)', flush=True)
            break
        rec = run_one_update(upd)
        history.append(rec)
        completed_updates = upd
        if upd % 10 == 0 or upd == args.target_updates or upd == args.max_updates:
            print(
                f'[upd {upd:03d}/{args.max_updates}] loss={rec["loss_total"]:.4f} '
                f'(glob={rec["loss_global"]:.4f}, face={rec["loss_face"]:.4f}) '
                f'gnorm={rec["grad_norm_total"]:.3f} dt={rec["update_sec"]:.2f}s '
                f'elapsed={rec["elapsed_min"]:.2f}m',
                flush=True,
            )
        if upd % args.save_every == 0:
            ckpt_p = ckpt_dir / f'step_{upd:04d}.pt'
            sha = save_checkpoint_atomic(runtime, ckpt_p, metadata={
                'phase': 'v911_single_faceid_sft',
                'init_checkpoint': str(args.init_checkpoint),
                'init_sha256': args.init_sha,
                'update': upd,
                'loss_total': rec['loss_total'],
                'loss_face': rec['loss_face'],
            })
            checkpoints_saved.append({'update': upd, 'path': str(ckpt_p), 'sha256': sha})

    # Final frozen-weight audit & final checkpoint save
    frozen_final = verify_frozen_unchanged(transformer, runtime, frozen_snaps)
    if not frozen_final['ok']:
        raise RuntimeError(f'Frozen weight drift detected after training: {frozen_final}')

    final_ckpt_path = ckpt_dir / 'final.pt'
    final_sha = save_checkpoint_atomic(runtime, final_ckpt_path, metadata={
        'phase': 'v911_single_faceid_sft_final',
        'init_checkpoint': str(args.init_checkpoint),
        'init_sha256': args.init_sha,
        'completed_updates': completed_updates,
        'stop_reason': stop_reason,
    })

    # Verify strict readback of final checkpoint
    reloaded_check = NativeFullRuntimeV91.from_checkpoint(torch.load(final_ckpt_path, map_location='cpu', weights_only=True))
    assert reloaded_check.profile == 'faceid-only'

    # Measure parameter movement on FaceID vs zero movement on frozen modules
    init_sd = saved['state_dict']
    final_sd = reloaded_check.state_dict()
    faceid_l2_delta = math.sqrt(sum(
        float((final_sd[k].float() - init_sd[k].float()).square().sum().item())
        for k in final_sd if k.startswith('faceid_adapter.') and torch.is_tensor(final_sd[k])
    ))
    frozen_max_delta = max(
        float((final_sd[k].float() - init_sd[k].float()).abs().max().item())
        for k in final_sd if not k.startswith('faceid_adapter.') and torch.is_tensor(final_sd[k])
    )
    if frozen_max_delta != 0.0:
        raise RuntimeError(f'Non-zero drift on inherited frozen weights in final checkpoint: {frozen_max_delta}')

    summary = {
        'architecture': ARCHITECTURE,
        'version': '9.1.1',
        'init_checkpoint': str(args.init_checkpoint),
        'init_sha256': args.init_sha,
        'qwen_base_sha256': actual_base_sha,
        'final_checkpoint': str(final_ckpt_path),
        'final_sha256': final_sha,
        'strict_readback': True,
        'profile': 'faceid-only',
        'trainable_parameters': trainable_param_count,
        'total_runtime_parameters': total_runtime_params,
        'faceid_weight_l2_delta': round(faceid_l2_delta, 6),
        'frozen_weight_max_abs_delta': frozen_max_delta,
        'frozen_audit_final': frozen_final,
        'config': {
            'target_updates': args.target_updates,
            'max_updates': args.max_updates,
            'grad_accum': args.grad_accum,
            'lr': args.lr,
            'weight_decay': args.weight_decay,
            'warmup_updates': args.warmup_updates,
            'max_grad_norm': args.max_grad_norm,
            'global_fm_weight': args.global_fm_weight,
            'face_roi_fm_weight': args.face_roi_fm_weight,
            'faceid_strength': args.faceid_strength,
            'poselink_strength': args.poselink_strength,
            'contact_hand_strength': args.contact_hand_strength,
            'seed': args.seed,
            'train_budget_minutes': args.train_budget_minutes,
            'control_config_v91': ctrl_cfg.to_dict(),
            'faceid_config': runtime.faceid_config.to_dict(),
        },
        'completed_updates': completed_updates,
        'stop_reason': stop_reason,
        'checkpoints_saved': checkpoints_saved,
        'loss_first_5_mean': round(float(np.mean([h['loss_total'] for h in history[:5]])), 5),
        'loss_last_10_mean': round(float(np.mean([h['loss_total'] for h in history[-10:]])), 5),
        'loss_face_first_5_mean': round(float(np.mean([h['loss_face'] for h in history[:5]])), 5),
        'loss_face_last_10_mean': round(float(np.mean([h['loss_face'] for h in history[-10:]])), 5),
        'mean_update_sec': round(float(np.mean([h['update_sec'] for h in history[2:]])), 3) if len(history) > 2 else u2['update_sec'],
        'peak_vram_gb': round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
        'timings_sec': {
            'model_load': t_load_s,
            'data_load': t_data_s,
            'gradient_gate': t_gate_s,
            'main_train_loop': round(time.monotonic() - t_train0, 2),
            'total_wall_sec': round(time.monotonic() - t_wall_start, 2),
        },
    }
    (args.out_dir / 'train_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[TRAIN DONE] updates={completed_updates} final_sha={final_sha[:16]} face_loss {summary["loss_face_first_5_mean"]}->{summary["loss_face_last_10_mean"]} wall={summary["timings_sec"]["total_wall_sec"]}s', flush=True)


if __name__ == '__main__':
    main()
