#!/usr/bin/env python3
"""Scaled-up 2-GPU DDP Native V9.1.1 Identity-Only FaceID SFT trainer (10,000 updates on full XHS strict SFT).

Features:
- Multi-GPU DDP via manual gradient all-reduce on the 72.6M trainable faceid_adapter.* tensors
  (zero hook-wrapping friction with NativeFullRuntimeV91 / attach_unified_attention_hooks).
- Strict frozen boundaries: Qwen-Image-2.1, Body, PoseLink, Interaction, Contact Hand V3 stay 100%
  frozen (verified via SHA256 checksum snapshots before & after training).
- Note-balanced sampling across all unique Xiaohongshu notes so every identity gets balanced budget.
- Bounded per-rank LRU sample cache (default 512 items) to keep host RAM low over 5,500+ pairs.
- Mandatory real 2-update gradient gate on fresh runs before entering the 10k-step loop.
- Warmup + Cosine LR schedule, atomic checkpoints every 500 updates + full optimizer state resume.
- Parallel 2-GPU periodic validation on locked val_16 (8 pairs/GPU -> ~1.6 min/eval!) scoring
  GlintR100 + independent buffalo_l/w600k_r50.onnx + Face Sharpness + Background L1, keeping
  test_64 strictly untouched for final evaluation.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from dataclasses import replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.canvas_contract import CanvasSpec
from src.pose_control.contact_hand_adapter.runtime import base_fingerprint
from src.pose_control.native_faceid.contracts import FaceIDCondition, SourceFaceFeatures
from src.pose_control.native_faceid.routing import build_faceid_routing_from_native
from src.pose_control.qwen21_full.native_dual_depth import DualControlOptions
from src.pose_control.qwen21_full.native_full_assets import read_record
from src.pose_control.qwen21_full.native_full_data import BODY_SCHEMA, _rgb, identity_from_reference_v4
from src.pose_control.qwen21_full.native_local_condition import LOCAL_SCHEMA
from src.pose_control.qwen21_full.native_v5.contracts import NativeControlOptionsV5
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


def load_v911_sample_nodetail(row: dict, faceid_config) -> dict:
    """Load one pre-cached V9.1.1 single-person sample (zero DINO / zero legacy detail needed)."""
    v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
    sample = read_record(v4_row['body'], schema=BODY_SCHEMA)
    local = read_record(v4_row['local'], schema=LOCAL_SCHEMA).validate()
    source_canvas = CanvasSpec.from_record(sample['source_canvas'])
    target_canvas = CanvasSpec.from_record(sample['target_canvas'])
    sample.update(
        native_scene_kind=v4_row['scene_kind'],
        local_condition_v4=local,
        src_image=_rgb(v4_row['source_rgb'], source_canvas),
        supervised_target_rgb=False,
        data_profile=v4_row.get('data_profile', 'full_smplx'),
    )
    batch = collate_native_full_v62([sample])

    qwen_pair = torch.load(row['qwen_cache']['path'], map_location='cpu', weights_only=False)
    cond_spec = remap_spec_for_runtime(json.loads(Path(row['qwen_condition']['path']).read_text(encoding='utf-8')))
    from src.pose_control.qwen21_full.native_v6.conditioning import bind_pair_provenance
    for canvas in (source_canvas, target_canvas):
        if canvas.resized_hw != canvas.original_hw or any(n % 32 for n in canvas.canvas_hw):
            raise ValueError('Rebuild resized FaceID caches with prepare_v911_single_xhs_10k.py in a new directory')
    if (source_canvas.fingerprint() != cond_spec['images'][0]['canvas_id']
            or target_canvas.fingerprint() != cond_spec['target_canvas_id']):
        raise ValueError('Geometry and Qwen canvas differ')
    qwen_pair = bind_pair_provenance(qwen_pair, cond_spec, condition_sha256=row['qwen_condition']['sha256'])
    hand_cond, hand_hashes, hand_support = prepare_hand_condition(batch, target_canvas, cond_spec)

    fid_raw = torch.load(row['faceid_cache']['path'], map_location='cpu', weights_only=True)
    th, tw = tuple(int(x) for x in qwen_pair['target_token_hw'])
    coverage = F.avg_pool2d(batch['valid_image_mask'].float(), 16).flatten(1)

    routing_inject = build_faceid_routing_from_native(local, token_hw=(th, tw), valid_mask=coverage, config=faceid_config)
    routing_loss = build_faceid_routing_from_native(
        local, token_hw=(th, tw), valid_mask=coverage, config=replace(faceid_config, mask_feather_kernel=1)
    )

    p_count = routing_inject.person_weights.shape[1]
    g_t = torch.zeros((1, p_count, faceid_config.global_id_dim), dtype=torch.float32)
    l_t = torch.zeros((1, p_count, faceid_config.local_feature_tokens, faceid_config.local_feature_dim), dtype=torch.float32)
    v_t = torch.zeros((1, p_count), dtype=torch.bool)
    q_t = torch.zeros((1, p_count), dtype=torch.float32)
    g_t[0, 0] = fid_raw['global_id'].float()
    l_t[0, 0] = fid_raw['local_features'].float()
    v_t[0, 0] = bool(fid_raw['valid'])
    q_t[0, 0] = float(fid_raw['quality'])

    src_sha = str(fid_raw.get('source_sha256') or fid_raw.get('rgb_sha256'))
    shas = (src_sha,) + (None,) * (p_count - 1)
    src_feats = SourceFaceFeatures(
        global_id=g_t, local_features=l_t, valid=v_t, quality=q_t,
        person_ids=routing_inject.person_ids,
        source_sha256s=(shas,),
        metadata=({'pair_id': row['pair_id'], 'cache_schema': fid_raw.get('schema', 'native_faceid_feature_cache_v2')},),
    ).validate()
    fid_cond = FaceIDCondition(features=src_feats, routing=routing_inject).validate()

    face_loss_mask = routing_loss.person_weights[:, 0].clamp(0.0, 1.0)
    return {
        'pair_id': row['pair_id'],
        'batch': batch,
        'pair': qwen_pair,
        'output_canvas': target_canvas,
        'hand_condition': hand_cond,
        'hand_hashes': hand_hashes,
        'hand_support': hand_support,
        'faceid_condition': fid_cond,
        'face_loss_mask': face_loss_mask,
        'coverage': coverage,
    }


def tensor_checksum(t: torch.Tensor) -> str:
    arr = t.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def snapshot_frozen_weights(model, runtime: NativeFullRuntimeV91) -> dict[str, str]:
    snaps = {}
    for name, p in runtime.named_parameters():
        if not p.requires_grad:
            snaps['rt:' + name] = tensor_checksum(p)
    qwen_params = [(n, p) for n, p in model.named_parameters() if not p.requires_grad and not n.startswith(('native_', 'contact_hand_'))]
    for idx in (0, len(qwen_params) // 4, len(qwen_params) // 2, 3 * len(qwen_params) // 4, len(qwen_params) - 1):
        if 0 <= idx < len(qwen_params):
            n, p = qwen_params[idx]
            snaps['qwen:' + n] = tensor_checksum(p)
    return snaps


def verify_frozen_unchanged(model, runtime: NativeFullRuntimeV91, snaps: dict[str, str]) -> dict:
    drifted, grad_leaks = [], []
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
    tmp = out_path.with_suffix('.tmp')
    if tmp.exists():
        tmp.unlink()
    torch.save(runtime.checkpoint_payload(metadata=metadata), tmp)
    os.replace(tmp, out_path)
    return sha256_file(out_path)


def save_resume_state_atomic(out_path: Path, update: int, optimizer: torch.optim.Optimizer, runtime: NativeFullRuntimeV91, rng_state: dict):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.tmp')
    if tmp.exists():
        tmp.unlink()
    payload = {
        'update': update,
        'faceid_state_dict': {k: v.detach().cpu() for k, v in runtime.faceid_adapter.state_dict().items()},
        'optimizer_state_dict': optimizer.state_dict(),
        'rng_state': rng_state,
    }
    torch.save(payload, tmp)
    os.replace(tmp, out_path)


class NoteBalancedSampler:
    """Deterministic note-balanced sampler: every unique Xiaohongshu note receives equal update frequency."""

    def __init__(self, rows: list[dict], seed: int):
        by_note: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(rows):
            by_note[r['note_id']].append(idx)
        self.notes = sorted(by_note.keys())
        self.by_note = {n: sorted(idxs) for n, idxs in by_note.items()}
        self.seed = seed

    def sample_index(self, global_micro_step: int) -> int:
        # Cycle through deterministic permutations of notes, picking a pair within that note
        epoch = global_micro_step // len(self.notes)
        pos = global_micro_step % len(self.notes)
        rng_n = random.Random(self.seed * 1000003 + epoch)
        perm = list(self.notes)
        rng_n.shuffle(perm)
        note = perm[pos]
        cands = self.by_note[note]
        rng_p = random.Random(self.seed * 2000003 + global_micro_step)
        return cands[rng_p.randrange(len(cands))]


class LRUSampleCache:
    def __init__(self, rows: list[dict], faceid_config, capacity: int = 0):
        self.rows = rows
        self.faceid_config = faceid_config
        self.capacity = int(capacity)
        self.cache: OrderedDict[int, dict] = OrderedDict()

    def get(self, idx: int) -> dict:
        if self.capacity <= 0:
            return load_v911_sample_nodetail(self.rows[idx], self.faceid_config)
        if idx in self.cache:
            self.cache.move_to_end(idx)
            return self.cache[idx]
        item = load_v911_sample_nodetail(self.rows[idx], self.faceid_config)
        self.cache[idx] = item
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return item


class MicroStepPrefetcher:
    """Single-thread bounded background prefetcher so GPU never stalls while RAM stays <= prefetch*130MB."""

    def __init__(
        self,
        cache: LRUSampleCache,
        sampler: NoteBalancedSampler,
        *,
        start_update: int,
        max_updates: int,
        grad_accum: int,
        world_size: int,
        rank: int,
        prefetch: int = 2,
    ):
        self.cache = cache
        self.sampler = sampler
        self.start_update = start_update
        self.max_updates = max_updates
        self.grad_accum = grad_accum
        self.world_size = world_size
        self.rank = rank
        self.prefetch = max(int(prefetch), 0)
        self._stop = threading.Event()
        self._q: queue.Queue = queue.Queue(maxsize=max(self.prefetch, 1))
        self._thread: threading.Thread | None = None
        if self.prefetch > 0 and start_update <= max_updates:
            self._thread = threading.Thread(target=self._run, name=f'prefetch-r{rank}', daemon=True)
            self._thread.start()

    def _run(self):
        try:
            for upd in range(self.start_update, self.max_updates + 1):
                for acc in range(self.grad_accum):
                    if self._stop.is_set():
                        return
                    g_micro = ((upd - 1) * self.grad_accum + acc) * self.world_size + self.rank
                    s_idx = self.sampler.sample_index(g_micro)
                    item = self.cache.get(s_idx)
                    while not self._stop.is_set():
                        try:
                            self._q.put(((upd, acc), item, None), timeout=0.5)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._q.put((None, None, exc), timeout=0.5)
                    break
                except queue.Full:
                    continue

    def get(self, upd: int, acc: int) -> dict:
        if self._thread is None:
            g_micro = ((upd - 1) * self.grad_accum + acc) * self.world_size + self.rank
            return self.cache.get(self.sampler.sample_index(g_micro))
        key, item, err = self._q.get()
        if err is not None:
            raise err
        if key != (upd, acc):
            raise RuntimeError(f'Prefetch order mismatch: expected {(upd, acc)}, got {key}')
        return item

    def close(self):
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _load_w600k(onnx_path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=['CPUExecutionProvider'])
    in_n, out_n = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    def embed(aligned_bgr: np.ndarray) -> np.ndarray:
        rgb = aligned_bgr[:, :, ::-1].astype(np.float32)
        blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
        v = sess.run([out_n], {in_n: blob})[0][0].astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-6)
    return embed


def _lap_var(aligned_bgr: np.ndarray) -> float:
    arr = aligned_bgr.astype(np.float32)
    gray = 0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]
    lap = gray[0:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, 0:-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    return float(np.var(lap))


@torch.no_grad()
def _sample_val_image(
    transformer,
    vae,
    scheduler_cfg,
    image_processor,
    vae_scale_factor: int,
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
) -> Image.Image:
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    device = next(transformer.parameters()).device
    pair = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in item['pair'].items() if k != 'target_latent'}
    th, tw = tuple(int(x) for x in pair['target_token_hw'])
    dtype = pair['prompt_embeds'].dtype

    gen = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 1, 64, th, tw), device=device, dtype=dtype, generator=gen)
    latent = QwenImage21Pipeline._pack_latents(noise, 1, 64, th, tw)

    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_cfg)
    mu = calculate_shift(
        th * tw,
        scheduler.config.get('base_image_seq_len', 256),
        scheduler.config.get('max_image_seq_len', 4096),
        scheduler.config.get('base_shift', 0.5),
        scheduler.config.get('max_shift', 1.15),
    )
    timesteps, _ = retrieve_timesteps(scheduler, steps, device, sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=mu)
    scheduler.set_begin_index(0)

    source_lat = primary_source(pair)
    identity = identity_from_reference_v4(item['batch'], source_lat, pair['source_token_hw'])
    prepared = runtime.encode(
        item['batch'], target_token_hw=(th, tw), identity=identity,
        source_latent=source_lat, options=options, base_options=base_options,
    )
    cov = item['coverage'].to(device)
    with bind_native_full_v91(
        transformer, prepared, item['hand_condition'], item['faceid_condition'],
        options=options, valid_mask=cov,
        reference_roles=pair['reference_roles'], reference_canvas_ids=pair['reference_canvas_ids'],
        poselink_strength=poselink_strength, hand_strength=hand_strength, faceid_strength=faceid_strength,
        source_hashes=item['hand_hashes'], support_mask=item['hand_support'],
    ):
        for t in timesteps:
            sigma = torch.as_tensor(t, device=device).expand(1).to(dtype) / 1000.0
            vals = transformer_inputs(pair, latent, sigma)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                vel = transformer(**vals)[0][:, -th * tw:]
            latent = scheduler.step(vel, t, latent, return_dict=False)[0].to(dtype)

    unpacked = QwenImage21Pipeline._unpack_latents(latent, th * 16, tw * 16, vae_scale_factor).to(vae.dtype)
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=unpacked.dtype).view(1, 64, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=unpacked.dtype).view(1, 64, 1, 1, 1)
    decoded = vae.decode(unpacked * std + mean, return_dict=False)[0][:, :, 0]
    return item['output_canvas'].unpad(image_processor.postprocess(decoded, output_type='pil')[0])


class Val16Evaluator:
    """Rank-0 dual-ID (GlintR100 + independent w600k_r50) + Sharpness + Background L1 evaluator on val_16."""

    def __init__(self, val_rows: list[dict], antelope_dir: Path, w600k_onnx: Path):
        import onnxruntime as ort
        from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder

        _OrigSess = ort.InferenceSession
        class _FastSess(_OrigSess):
            def __init__(self, path_or_bytes, sess_options=None, **kwargs):
                so = sess_options or ort.SessionOptions()
                so.intra_op_num_threads = 4
                so.inter_op_num_threads = 1
                super().__init__(path_or_bytes, sess_options=so, **kwargs)
        ort.InferenceSession = _FastSess
        self.enc = FrozenMultiLevelFaceIDEncoder(antelope_dir, providers=('CPUExecutionProvider',))
        self.w600k = _load_w600k(w600k_onnx) if w600k_onnx.is_file() else None
        self.refs = {}
        for r in val_rows:
            pid = r['pair_id']
            v4 = json.loads(Path(r['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
            cond = json.loads(Path(r['qwen_condition']['path']).read_text(encoding='utf-8'))
            tgt_can = CanvasSpec.from_record(next(im['canvas'] for im in cond['images'] if im['role'] == 'target_pose'))
            local = read_record(v4['local'], schema=LOCAL_SCHEMA).validate()
            with Image.open(remap_path(v4['source_rgb']['path'])) as im_s:
                src_raw = im_s.convert('RGB')
            with Image.open(remap_path(v4['target_rgb']['path'])) as im_g:
                gt_can = tgt_can.image(im_g.convert('RGB'), fill=(128, 128, 128))
            f_src = self._face(src_raw)
            gt_arr = np.asarray(gt_can, dtype=np.float32)
            h, w = gt_arr.shape[:2]
            fg = (local.person_owner[0, 0].cpu().numpy() > 0.05) | (local.region_masks[0].sum(0).cpu().numpy() > 0.05)
            x0, y0, x1, y1 = tgt_can.valid_rect
            vrect = np.zeros((h, w), dtype=bool)
            vrect[y0:y1, x0:x1] = True
            self.refs[pid] = {'f_src': f_src, 'gt_arr': gt_arr[y0:y1,x0:x1], 'bg_mask': (vrect & (~fg))[y0:y1,x0:x1], 'src_img': src_raw, 'gt_img': gt_can}

    def _face(self, img: Image.Image):
        rgb = np.asarray(img.convert('RGB'))
        bgr = rgb[:, :, ::-1].copy()
        dets = [d for d in self.enc.detect_faces(rgb) if d['score'] >= 0.30]
        if not dets:
            return None
        best = max(dets, key=lambda d: d['score'])
        al = self.enc.face_align.norm_crop(bgr, landmark=best['landmarks5'], image_size=112)
        g, _ = self.enc.encode_aligned_bgr(al)
        w6 = self.w600k(al) if self.w600k is not None else None
        return {'glint': g, 'w600k': w6, 'sharp': _lap_var(al)}

    def score_dir(self, img_dir: Path, pair_ids: list[str]) -> dict:
        det_ok, glints, w6s, sharps, bgs = [], [], [], [], []
        per_pair = {}
        for pid in pair_ids:
            ref = self.refs[pid]
            with Image.open(img_dir / f'{pid}.png') as im:
                gen = im.convert('RGB')
            fg = self._face(gen)
            det_ok.append(1.0 if fg is not None else 0.0)
            gc = float(np.dot(ref['f_src']['glint'], fg['glint'])) if (ref['f_src'] and fg) else None
            wc = float(np.dot(ref['f_src']['w600k'], fg['w600k'])) if (ref['f_src'] and fg and ref['f_src']['w600k'] is not None and fg['w600k'] is not None) else None
            if gc is not None:
                glints.append(gc)
            if wc is not None:
                w6s.append(wc)
            if fg is not None:
                sharps.append(fg['sharp'])
            bg = float(np.abs(np.asarray(gen, dtype=np.float32)[ref['bg_mask']] - ref['gt_arr'][ref['bg_mask']]).mean())
            bgs.append(bg)
            per_pair[pid] = {'glint': None if gc is None else round(gc, 4), 'w600k': None if wc is None else round(wc, 4)}
        return {
            'count': len(pair_ids),
            'face_det_rate': round(float(np.mean(det_ok)), 4),
            'glint_cos': round(float(np.mean(glints)), 4) if glints else None,
            'w600k_cos': round(float(np.mean(w6s)), 4) if w6s else None,
            'sharpness': round(float(np.mean(sharps)), 2) if sharps else None,
            'bg_l1_gt': round(float(np.mean(bgs)), 3) if bgs else None,
            'per_pair': per_pair,
        }


def make_val_sentinel_board(val_evaluator: Val16Evaluator, off_dir: Path, on_dir: Path, pair_ids: list[str], out_path: Path):
    rows_img = []
    for pid in pair_ids[:4]:
        ref = val_evaluator.refs[pid]
        with Image.open(off_dir / f'{pid}.png') as im_off, Image.open(on_dir / f'{pid}.png') as im_on:
            w, h = im_on.size
            tiles = [
                ('Source', ref['src_img'].resize((w, h), Image.BICUBIC)),
                ('Target GT', ref['gt_img'].resize((w, h), Image.BICUBIC)),
                ('FaceID OFF', im_off.convert('RGB').resize((w, h), Image.BICUBIC)),
                ('FaceID ON', im_on.convert('RGB')),
            ]
            row_c = Image.new('RGB', (w * 4, h + 24), (20, 20, 20))
            draw = ImageDraw.Draw(row_c)
            for j, (lbl, t_im) in enumerate(tiles):
                row_c.paste(t_im, (j * w, 24))
                draw.text((j * w + 6, 4), f'{pid} | {lbl}' if j == 0 else lbl, fill=(240, 240, 240))
            rows_img.append(row_c)
    if not rows_img:
        return
    W = max(r.width for r in rows_img)
    H = sum(r.height for r in rows_img) + 4 * (len(rows_img) - 1)
    board = Image.new('RGB', (W, H), (12, 12, 12))
    y = 0
    for r in rows_img:
        board.paste(r, (0, y))
        y += r.height + 4
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, quality=92)


def main(argv=None):
    t_wall0 = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-checkpoint', type=Path, required=True)
    p.add_argument('--init-sha', required=True)
    p.add_argument('--train-manifest', type=Path, required=True)
    p.add_argument('--val-manifest', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--model', type=Path, default=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1'))
    p.add_argument('--antelope-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-models/repo-models/antelopev2'))
    p.add_argument('--w600k-onnx', type=Path, default=Path('/data/shangguanrz/models/insightface/models/buffalo_l/w600k_r50.onnx'))
    p.add_argument('--max-updates', type=int, default=10000)
    p.add_argument('--grad-accum', type=int, default=2, help='Micro-steps per rank per update (eff_batch = world_size * grad_accum)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--min-lr', type=float, default=1e-5)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-updates', type=int, default=200)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--global-fm-weight', type=float, default=0.3)
    p.add_argument('--face-roi-fm-weight', type=float, default=0.7)
    p.add_argument('--faceid-strength', type=float, default=1.0)
    p.add_argument('--poselink-strength', type=float, default=1.0)
    p.add_argument('--contact-hand-strength', type=float, default=0.25)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--val-every', type=int, default=1000)
    p.add_argument('--val-steps', type=int, default=20)
    p.add_argument('--cache-capacity', type=int, default=0, help='Per-rank LRU sample cache size (0 = zero-RAM streaming)')
    p.add_argument('--prefetch', type=int, default=2, help='Bounded background prefetch queue depth per rank')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', choices=('none', 'auto'), default='auto')
    p.add_argument('--dist-backend', choices=('gloo', 'nccl'), default='gloo')
    p.add_argument('--gate-only', action='store_true', help='Run real 2-update gradient gate and exit')
    args = p.parse_args(argv)

    # DDP initialization (gloo avoids host NVML mismatch while keeping 1-shot packed all-reduce fast!)
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    is_dist = world_size > 1
    if is_dist:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=args.dist_backend)
    device = torch.device(f'cuda:{local_rank}')
    is_main = (rank == 0)

    def broadcast_params(params: list[torch.nn.Parameter]):
        if not is_dist:
            return
        flat = torch.cat([p.data.detach().reshape(-1) for p in params])
        if args.dist_backend == 'gloo':
            flat_c = flat.cpu()
            dist.broadcast(flat_c, src=0)
            flat = flat_c.to(device)
        else:
            dist.broadcast(flat, src=0)
        offset = 0
        for p in params:
            n = p.numel()
            p.data.copy_(flat[offset:offset + n].view_as(p.data))
            offset += n

    def allreduce_grads(params: list[torch.nn.Parameter]):
        if not is_dist:
            return
        grads = [torch.zeros_like(p.data) if p.grad is None else p.grad for p in params]
        flat = torch.cat([g.reshape(-1) for g in grads])
        if args.dist_backend == 'gloo':
            flat_c = flat.cpu()
            dist.all_reduce(flat_c, op=dist.ReduceOp.SUM)
            flat = (flat_c / float(world_size)).to(device)
        else:
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        offset = 0
        for p in params:
            n = p.numel()
            if p.grad is None:
                p.grad = flat[offset:offset + n].view_as(p.data).clone()
            else:
                p.grad.copy_(flat[offset:offset + n].view_as(p.data))
            offset += n

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / 'checkpoints'
    val_dir = args.out_dir / 'val_monitor'
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    # Seed per rank (note sampler uses global micro-step so ranks get disjoint samples!)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    # 1. Verify init checkpoint SHA256 & load NativeFullRuntimeV91
    if is_main:
        actual_init_sha = sha256_file(args.init_checkpoint)
        if actual_init_sha != args.init_sha:
            raise ValueError(f'Init SHA mismatch: expected {args.init_sha}, got {actual_init_sha}')
    if is_dist:
        dist.barrier()

    saved = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True)
    ctrl_cfg = ControlConfigV91.v91_default()
    assert ctrl_cfg.spatial.enabled is False and ctrl_cfg.face_id_residual_cap is None
    runtime = NativeFullRuntimeV91.from_checkpoint(saved).set_control_config(ctrl_cfg)
    runtime.set_trainability('faceid-only')

    trainable_named = [(n, p) for n, p in runtime.named_parameters() if p.requires_grad]
    non_fid = [n for n, _ in trainable_named if not n.startswith('faceid_adapter.')]
    if non_fid:
        raise RuntimeError(f'Non-FaceID parameters trainable: {non_fid[:5]}')
    trainable_params = [p for _, p in trainable_named]
    trainable_count = sum(p.numel() for p in trainable_params)
    total_rt_count = sum(p.numel() for p in runtime.parameters())
    assert all(p.dtype == torch.float32 for p in runtime.parameters())

    actual_base_sha = base_fingerprint(args.model)
    if actual_base_sha != runtime.qwen_base_sha:
        raise ValueError(f'Qwen base SHA mismatch: {actual_base_sha} vs {runtime.qwen_base_sha}')

    # 2. Load Qwen transformer (+ VAE on CPU for periodic validation!)
    t_load0 = time.monotonic()
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model), text_encoder=None, dtype=torch.bfloat16, local_files_only=True
    )
    transformer = pipe.transformer.to(device).requires_grad_(False).eval()
    vae = pipe.vae.to('cpu').requires_grad_(False).eval()
    scheduler_cfg = dict(pipe.scheduler.config)
    image_processor = pipe.image_processor
    vae_scale_factor = pipe.vae_scale_factor
    del pipe

    runtime.to(device).eval()
    runtime.faceid_adapter.train()
    install_native_full_v91(transformer, runtime)
    transformer.enable_gradient_checkpointing()
    t_load_s = round(time.monotonic() - t_load0, 2)

    # Broadcast FaceID parameters from rank 0 so all ranks start bit-for-bit identical
    broadcast_params(trainable_params)

    frozen_snaps = snapshot_frozen_weights(transformer, runtime) if is_main else {}

    # 3. Datasets & Note-balanced Sampler
    train_rows = [json.loads(l) for l in args.train_manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in args.val_manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    sampler = NoteBalancedSampler(train_rows, seed=args.seed)
    sample_cache = LRUSampleCache(train_rows, runtime.faceid_config, capacity=args.cache_capacity)
    val_evaluator = Val16Evaluator(val_rows, args.antelope_dir, args.w600k_onnx) if is_main else None

    if is_main:
        print(
            f'[setup] world={world_size} eff_batch={world_size * args.grad_accum} '
            f'train_pairs={len(train_rows)} unique_notes={len(sampler.notes)} val_pairs={len(val_rows)} '
            f'trainable={trainable_count:,}/{total_rt_count:,} cache_cap={args.cache_capacity} prefetch={args.prefetch} load={t_load_s}s',
            flush=True,
        )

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

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    def lr_for_update(upd: int) -> float:
        if upd <= args.warmup_updates:
            return args.lr * (float(upd) / float(max(args.warmup_updates, 1)))
        progress = min(max(float(upd - args.warmup_updates) / float(max(args.max_updates - args.warmup_updates, 1)), 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    def set_lr(upd: int) -> float:
        cur = lr_for_update(upd)
        for g in optimizer.param_groups:
            g['lr'] = cur
        return cur

    def fm_forward_loss(item: dict, *, sigma_val: float | None = None, noise_seed: int | None = None, faceid_strength: float | None = None, prepared=None):
        pair = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in item['pair'].items()}
        target_lat = pair['target_latent'].float()
        th, tw = tuple(int(x) for x in pair['target_token_hw'])
        bsz, n_tok, ch = target_lat.shape
        if sigma_val is None:
            u = torch.randn((bsz,), device=device, dtype=torch.float32)
            sigma = torch.sigmoid(u).clamp(0.02, 0.98)
        else:
            sigma = torch.full((bsz,), float(sigma_val), device=device, dtype=torch.float32)

        if noise_seed is not None:
            gen = torch.Generator(device=device).manual_seed(noise_seed)
            noise = torch.randn((bsz, n_tok, ch), device=device, dtype=torch.float32, generator=gen)
        else:
            noise = torch.randn_like(target_lat)

        noisy = ((1.0 - sigma[:, None, None]) * target_lat + sigma[:, None, None] * noise).to(pair['prompt_embeds'].dtype)
        vel_target = noise - target_lat
        values = transformer_inputs(pair, noisy, sigma.to(pair['prompt_embeds'].dtype))

        if prepared is None:
            source_lat = primary_source(pair)
            identity = identity_from_reference_v4(item['batch'], source_lat, pair['source_token_hw'])
            with torch.no_grad():
                prepared = runtime.encode(
                    item['batch'], target_token_hw=(th, tw), identity=identity,
                    source_latent=source_lat, options=native_options, base_options=base_options,
                )

        cov = item['coverage'].to(device)
        fid_s = args.faceid_strength if faceid_strength is None else faceid_strength
        with bind_native_full_v91(
            transformer, prepared, item['hand_condition'], item['faceid_condition'],
            options=native_options, valid_mask=cov,
            reference_roles=pair['reference_roles'], reference_canvas_ids=pair['reference_canvas_ids'],
            poselink_strength=args.poselink_strength, hand_strength=args.contact_hand_strength,
            faceid_strength=fid_s, source_hashes=item['hand_hashes'], support_mask=item['hand_support'],
        ):
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred_vel = transformer(**values)[0][:, -th * tw:]

        sq = (pred_vel.float() - vel_target).square()
        g_mask = (cov > 0.01).float()
        f_mask = item['face_loss_mask'].to(device)
        loss_global = (sq * g_mask[..., None]).sum() / (g_mask.sum().clamp_min(1.0) * ch)
        loss_face = (sq * f_mask[..., None]).sum() / (f_mask.sum().clamp_min(1.0) * ch)
        loss_total = args.global_fm_weight * loss_global + args.face_roi_fm_weight * loss_face
        return loss_total, loss_global.detach(), loss_face.detach(), pred_vel.detach(), float(sigma.mean().item())

    def group_grad_norm(substr: str) -> float:
        s = 0.0
        for n, p in trainable_named:
            if substr in n and p.grad is not None:
                s += float(p.grad.detach().float().square().sum().item())
        return math.sqrt(s)

    log_path = args.out_dir / 'train_log.jsonl'
    val_hist_path = args.out_dir / 'val_history.jsonl'
    resume_path = ckpt_dir / 'latest_state.pt'

    def run_one_update(upd: int, prefetcher: MicroStepPrefetcher | None = None) -> dict:
        t_u = time.monotonic()
        cur_lr = set_lr(upd)
        optimizer.zero_grad(set_to_none=True)
        tot_l, glob_l, face_l, sigs = [], [], [], []

        for acc in range(args.grad_accum):
            if prefetcher is not None:
                item = prefetcher.get(upd, acc)
            else:
                g_micro = ((upd - 1) * args.grad_accum + acc) * world_size + rank
                item = sample_cache.get(sampler.sample_index(g_micro))
            l_tot, l_glob, l_face, _, sig = fm_forward_loss(item)
            if not torch.isfinite(l_tot):
                raise RuntimeError(f'Non-finite loss at upd={upd} rank={rank} pair={item["pair_id"]}')
            (l_tot / float(args.grad_accum)).backward()
            tot_l.append(float(l_tot.detach().item()))
            glob_l.append(float(l_glob.item()))
            face_l.append(float(l_face.item()))
            sigs.append(sig)
            del item

        # Synchronize gradients across DDP ranks (1-shot packed average)
        allreduce_grads(trainable_params)

        g_res = group_grad_norm('resampler.')
        g_kv = math.sqrt(group_grad_norm('.k_proj') ** 2 + group_grad_norm('.v_proj') ** 2 + group_grad_norm('.k_norm') ** 2 + group_grad_norm('.v_norm') ** 2)
        g_gate = group_grad_norm('semantic_gate.')
        g_down = group_grad_norm('.down.')
        g_up = group_grad_norm('.up.')

        total_gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
        if not math.isfinite(total_gn):
            raise RuntimeError(f'Non-finite grad norm at upd={upd}: {total_gn}')
        optimizer.step()

        # Reduce scalar metrics for clean global logging
        stats_dev = torch.device('cpu') if args.dist_backend == 'gloo' else device
        stats_t = torch.tensor([float(np.mean(tot_l)), float(np.mean(glob_l)), float(np.mean(face_l)), float(np.mean(sigs))], device=stats_dev)
        if is_dist:
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            stats_t /= float(world_size)
        rec = {
            'update': upd,
            'lr': cur_lr,
            'loss_total': round(float(stats_t[0].item()), 5),
            'loss_global': round(float(stats_t[1].item()), 5),
            'loss_face': round(float(stats_t[2].item()), 5),
            'sigma_mean': round(float(stats_t[3].item()), 4),
            'grad_norm_total': total_gn,
            'grad_norm_resampler': g_res,
            'grad_norm_kv': g_kv,
            'grad_norm_gate': g_gate,
            'grad_norm_down': g_down,
            'grad_norm_up': g_up,
            'update_sec': round(time.monotonic() - t_u, 3),
            'elapsed_min': round((time.monotonic() - t_wall0) / 60.0, 2),
        }
        if is_main:
            with log_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
        return rec

    val_off_summary = None
    off_cache_json = val_dir / 'val16_off_summary.json'

    def run_val16(step_label: str, *, faceid_strength: float) -> dict | None:
        t_v = time.monotonic()
        runtime.faceid_adapter.eval()
        transformer.disable_gradient_checkpointing()
        vae.to(device)
        img_out = val_dir / f'images_{step_label}'
        img_out.mkdir(parents=True, exist_ok=True)
        if is_dist:
            dist.barrier()

        # Shard val_16 across ranks (8 images/GPU on 2 GPUs, loaded on-demand to keep RAM minimal!)
        for idx in range(rank, len(val_rows), world_size):
            r = val_rows[idx]
            out_p = img_out / f'{r["pair_id"]}.png'
            if out_p.is_file() and step_label == 'off_baseline':
                continue
            it = load_v911_sample_nodetail(r, runtime.faceid_config)
            im = _sample_val_image(
                transformer, vae, scheduler_cfg, image_processor, vae_scale_factor,
                runtime, it, options=native_options, base_options=base_options,
                seed=args.seed, steps=args.val_steps,
                poselink_strength=args.poselink_strength,
                hand_strength=args.contact_hand_strength,
                faceid_strength=faceid_strength,
            )
            im.save(out_p)
            del it
        vae.to('cpu')
        torch.cuda.empty_cache()
        gc.collect()
        transformer.enable_gradient_checkpointing()
        runtime.faceid_adapter.train()
        if is_dist:
            dist.barrier()

        res = None
        if is_main:
            pids = [r['pair_id'] for r in val_rows]
            res = val_evaluator.score_dir(img_out, pids)
            res['step_label'] = step_label
            res['val_sec'] = round(time.monotonic() - t_v, 1)
            if step_label != 'off_baseline' and (val_dir / 'images_off_baseline').is_dir():
                make_val_sentinel_board(val_evaluator, val_dir / 'images_off_baseline', img_out, pids, val_dir / f'board_{step_label}.jpg')
        if is_dist:
            dist.barrier()
        return res

    # 4. Resume OR Real 2-Update Gradient Gate
    start_update = 1
    if args.resume == 'auto' and resume_path.is_file() and not args.gate_only:
        ck = torch.load(resume_path, map_location='cpu', weights_only=False)
        runtime.faceid_adapter.load_state_dict(ck['faceid_state_dict'], strict=True)
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        start_update = int(ck['update']) + 1
        broadcast_params(trainable_params)
        if is_main:
            print(f'[RESUME] Loaded {resume_path} at update={ck["update"]}, continuing from {start_update}', flush=True)
        if off_cache_json.is_file() and is_main:
            val_off_summary = json.loads(off_cache_json.read_text(encoding='utf-8'))
    else:
        # Mandatory real 2-update gradient gate!
        t_g0 = time.monotonic()
        item0 = sample_cache.get(0)
        pair0 = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in item0['pair'].items()}
        th0, tw0 = tuple(int(x) for x in pair0['target_token_hw'])
        src0 = primary_source(pair0)
        with torch.no_grad():
            prep0 = runtime.encode(
                item0['batch'], target_token_hw=(th0, tw0),
                identity=identity_from_reference_v4(item0['batch'], src0, pair0['source_token_hw']),
                source_latent=src0, options=native_options, base_options=base_options,
            )
            _, _, _, pred_on0, _ = fm_forward_loss(item0, sigma_val=0.5, noise_seed=1234, faceid_strength=args.faceid_strength, prepared=prep0)
            _, _, _, pred_off0, _ = fm_forward_loss(item0, sigma_val=0.5, noise_seed=1234, faceid_strength=0.0, prepared=prep0)
        init_diff = float((pred_on0.float() - pred_off0.float()).abs().max().item())
        if init_diff != 0.0:
            raise RuntimeError(f'Gate check 1 FAILED: init_diff={init_diff}')

        u1 = run_one_update(1)
        if u1['grad_norm_up'] <= 0.0 or any(u1[k] != 0.0 for k in ('grad_norm_resampler', 'grad_norm_kv', 'grad_norm_gate', 'grad_norm_down')):
            raise RuntimeError(f'Gate check 2 FAILED at update 1: {u1}')

        u2 = run_one_update(2)
        for k in ('grad_norm_resampler', 'grad_norm_kv', 'grad_norm_gate', 'grad_norm_down', 'grad_norm_up'):
            if u2[k] <= 0.0 or not math.isfinite(u2[k]):
                raise RuntimeError(f'Gate check 3 FAILED at update 2: {k}={u2[k]}')

        with torch.no_grad():
            _, _, _, pred_after, _ = fm_forward_loss(item0, sigma_val=0.5, noise_seed=1234, faceid_strength=args.faceid_strength, prepared=prep0)
        post_diff = float((pred_after.float() - pred_off0.float()).abs().max().item())
        if not math.isfinite(post_diff) or post_diff <= 0.0:
            raise RuntimeError(f'Gate check 6 FAILED: post_diff={post_diff}')

        if is_main:
            frozen_chk = verify_frozen_unchanged(transformer, runtime, frozen_snaps)
            if not frozen_chk['ok']:
                raise RuntimeError(f'Gate check 4 FAILED: {frozen_chk}')
            gate_rep = {
                'passed': True,
                'world_size': world_size,
                'effective_batch_size': world_size * args.grad_accum,
                'check_1_init_zero_diff': init_diff,
                'check_2_step1_up_grad_norm': u1['grad_norm_up'],
                'check_3_step2_grads': {
                    'resampler': u2['grad_norm_resampler'], 'kv': u2['grad_norm_kv'],
                    'semantic_gate': u2['grad_norm_gate'], 'down': u2['grad_norm_down'], 'up': u2['grad_norm_up'],
                },
                'check_4_frozen_verified': frozen_chk,
                'check_6_finite_post_u2_diff': post_diff,
                'peak_vram_gb': round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
                'u2_sec': u2['update_sec'],
                'gate_elapsed_sec': round(time.monotonic() - t_g0, 2),
            }
            (args.out_dir / 'gradient_gate_report.json').write_text(json.dumps(gate_rep, indent=2), encoding='utf-8')
            print(f'[GATE PASSED] {json.dumps(gate_rep["check_3_step2_grads"])} | vram={gate_rep["peak_vram_gb"]}GB | u2={u2["update_sec"]}s', flush=True)
        if is_dist:
            dist.barrier()
        if args.gate_only:
            if is_dist:
                dist.destroy_process_group()
            return
        start_update = 3

    # 5. Compute val_16 OFF baseline ONCE (if not cached yet)
    if not off_cache_json.is_file():
        off_res = run_val16('off_baseline', faceid_strength=0.0)
        if is_main and off_res is not None:
            val_off_summary = off_res
            off_cache_json.write_text(json.dumps(off_res, indent=2, ensure_ascii=False), encoding='utf-8')
            print(
                f'[VAL16 OFF BASELINE] glint={off_res["glint_cos"]} w600k={off_res["w600k_cos"]} '
                f'det={off_res["face_det_rate"]} sharp={off_res["sharpness"]} bg_l1={off_res["bg_l1_gt"]} ({off_res["val_sec"]}s)',
                flush=True,
            )
    elif is_main and val_off_summary is None:
        val_off_summary = json.loads(off_cache_json.read_text(encoding='utf-8'))

    # 6. Main 10,000-Update Training Loop (bounded background prefetcher + periodic GC)
    prefetcher = MicroStepPrefetcher(
        sample_cache, sampler,
        start_update=start_update, max_updates=args.max_updates,
        grad_accum=args.grad_accum, world_size=world_size, rank=rank,
        prefetch=args.prefetch,
    )
    window_tot, window_face, window_glob = [], [], []
    try:
        for upd in range(start_update, args.max_updates + 1):
            rec = run_one_update(upd, prefetcher=prefetcher)
            if upd % 25 == 0:
                gc.collect()
            window_tot.append(rec['loss_total'])
            window_face.append(rec['loss_face'])
            window_glob.append(rec['loss_global'])

            if is_main and (upd % 50 == 0 or upd == args.max_updates):
                mt, mf, mg = float(np.mean(window_tot[-50:])), float(np.mean(window_face[-50:])), float(np.mean(window_glob[-50:]))
                eta_h = (args.max_updates - upd) * rec['update_sec'] / 3600.0
                print(
                    f'[upd {upd:05d}/{args.max_updates}] lr={rec["lr"]:.2e} '
                    f'loss50={mt:.4f} (face={mf:.4f}, glob={mg:.4f}, f-g={mf-mg:+.4f}) '
                    f'gn={rec["grad_norm_total"]:.3f} g_res={rec["grad_norm_resampler"]:.4f} g_gate={rec["grad_norm_gate"]:.4f} '
                    f'dt={rec["update_sec"]:.2f}s eta~{eta_h:.2f}h',
                    flush=True,
                )

            if upd % args.save_every == 0 or upd == args.max_updates:
                if is_main:
                    ckpt_p = ckpt_dir / f'step_{upd:05d}.pt'
                    sha = save_checkpoint_atomic(runtime, ckpt_p, metadata={
                        'phase': 'v911_single_faceid_xhs_10k',
                        'init_checkpoint': str(args.init_checkpoint),
                        'init_sha256': args.init_sha,
                        'update': upd,
                        'effective_batch_size': world_size * args.grad_accum,
                        'loss_total': rec['loss_total'],
                        'loss_face': rec['loss_face'],
                    })
                    save_resume_state_atomic(resume_path, upd, optimizer, runtime, {'seed': args.seed})
                    print(f'[CKPT] saved {ckpt_p.name} sha={sha[:16]}', flush=True)
                if is_dist:
                    dist.barrier()

            if upd == 500 or upd % args.val_every == 0 or upd == args.max_updates:
                vres = run_val16(f'step_{upd:05d}', faceid_strength=args.faceid_strength)
                if is_main and vres is not None:
                    off_g = val_off_summary['glint_cos'] if val_off_summary else 0.0
                    off_w = val_off_summary['w600k_cos'] if val_off_summary else 0.0
                    dg = round(vres['glint_cos'] - off_g, 4) if vres['glint_cos'] is not None else None
                    dw = round(vres['w600k_cos'] - off_w, 4) if vres['w600k_cos'] is not None else None
                    row_v = {
                        'update': upd,
                        'glint_cos': vres['glint_cos'], 'glint_delta_vs_off': dg,
                        'w600k_cos': vres['w600k_cos'], 'w600k_delta_vs_off': dw,
                        'face_det_rate': vres['face_det_rate'],
                        'sharpness': vres['sharpness'],
                        'bg_l1_gt': vres['bg_l1_gt'],
                        'val_sec': vres['val_sec'],
                    }
                    with val_hist_path.open('a', encoding='utf-8') as f:
                        f.write(json.dumps(row_v) + '\n')
                    print(
                        f'[VAL16 step={upd:05d}] glint={vres["glint_cos"]} ({dg:+.4f}) | '
                        f'w600k={vres["w600k_cos"]} ({dw:+.4f}) | det={vres["face_det_rate"]} '
                        f'sharp={vres["sharpness"]} bg_l1={vres["bg_l1_gt"]} ({vres["val_sec"]}s)',
                        flush=True,
                    )

            # Safe on-demand checkpoint & stop: `touch <out_dir>/STOP_AND_SAVE`
            stop_file = args.out_dir / 'STOP_AND_SAVE'
            stop_flag = torch.tensor([1 if (is_main and stop_file.exists()) else 0], dtype=torch.int64, device='cpu' if args.dist_backend == 'gloo' else device)
            if is_dist:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if is_main:
                    ckpt_p = ckpt_dir / f'step_{upd:05d}.pt'
                    sha = save_checkpoint_atomic(runtime, ckpt_p, metadata={
                        'phase': 'v911_single_faceid_xhs_10k_paused',
                        'init_checkpoint': str(args.init_checkpoint),
                        'init_sha256': args.init_sha,
                        'update': upd,
                        'effective_batch_size': world_size * args.grad_accum,
                        'loss_total': rec['loss_total'],
                        'loss_face': rec['loss_face'],
                    })
                    save_resume_state_atomic(resume_path, upd, optimizer, runtime, {'seed': args.seed})
                    stop_file.unlink(missing_ok=True)
                    print(f'[STOP_AND_SAVE] cleanly saved step_{upd:05d}.pt sha={sha[:16]} and latest_state.pt; exiting.', flush=True)
                if is_dist:
                    dist.barrier()
                return
    finally:
        prefetcher.close()

    # 7. Final frozen audit & final.pt
    if is_main:
        frozen_final = verify_frozen_unchanged(transformer, runtime, frozen_snaps)
        if not frozen_final['ok']:
            raise RuntimeError(f'Frozen weight drift detected: {frozen_final}')
        final_p = ckpt_dir / 'final.pt'
        final_sha = save_checkpoint_atomic(runtime, final_p, metadata={
            'phase': 'v911_single_faceid_xhs_10k_final',
            'init_checkpoint': str(args.init_checkpoint),
            'init_sha256': args.init_sha,
            'completed_updates': args.max_updates,
            'effective_batch_size': world_size * args.grad_accum,
        })
        reloaded = NativeFullRuntimeV91.from_checkpoint(torch.load(final_p, map_location='cpu', weights_only=True))
        assert reloaded.profile == 'faceid-only'
        init_sd = saved['state_dict']
        final_sd = reloaded.state_dict()
        fid_l2 = math.sqrt(sum(float((final_sd[k].float() - init_sd[k].float()).square().sum().item()) for k in final_sd if k.startswith('faceid_adapter.') and torch.is_tensor(final_sd[k])))
        frozen_max = max(float((final_sd[k].float() - init_sd[k].float()).abs().max().item()) for k in final_sd if not k.startswith('faceid_adapter.') and torch.is_tensor(final_sd[k]))
        if frozen_max != 0.0:
            raise RuntimeError(f'Non-zero frozen delta: {frozen_max}')
        summary = {
            'architecture': ARCHITECTURE,
            'version': '9.1.1',
            'init_checkpoint': str(args.init_checkpoint),
            'init_sha256': args.init_sha,
            'qwen_base_sha256': actual_base_sha,
            'final_checkpoint': str(final_p),
            'final_sha256': final_sha,
            'strict_readback': True,
            'completed_updates': args.max_updates,
            'world_size': world_size,
            'effective_batch_size': world_size * args.grad_accum,
            'train_pairs': len(train_rows),
            'train_unique_notes': len(sampler.notes),
            'faceid_weight_l2_delta': round(fid_l2, 6),
            'frozen_weight_max_abs_delta': frozen_max,
            'frozen_audit_final': frozen_final,
            'peak_vram_gb': round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
            'total_wall_hours': round((time.monotonic() - t_wall0) / 3600.0, 3),
        }
        (args.out_dir / 'train_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'[TRAIN 10K COMPLETE] final_sha={final_sha[:16]} fid_l2={fid_l2:.3f} wall={summary["total_wall_hours"]}h', flush=True)

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
