#!/usr/bin/env python3
"""Run controlled Native V9 Phase-1 ablation sweep (E0..E5) on a single loaded Qwen+V8/V9 model."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _render_canvas_rgb(rgb_path: Path, canvas_spec) -> Image.Image:
    """Place an original RGB image onto the exact CanvasSpec geometry for evaluation/visualization."""
    img = Image.open(rgb_path).convert('RGB')
    h_orig, w_orig = canvas_spec.original_hw
    if img.size != (w_orig, h_orig):
        img = img.resize((w_orig, h_orig), Image.Resampling.BICUBIC)
    rh, rw = canvas_spec.resized_hw
    if (rh, rw) != (h_orig, w_orig):
        img = img.resize((rw, rh), Image.Resampling.BICUBIC)
    ch, cw = canvas_spec.canvas_hw
    canvas_img = Image.new('RGB', (cw, ch), (0, 0, 0))
    ox, oy = canvas_spec.offset_xy
    canvas_img.paste(img, (ox, oy))
    return canvas_img


def _load_arm_config(arm_name: str, overrides_map: dict):
    from src.pose_control.qwen21_full.native_v9 import ControlConfigV9

    if arm_name in overrides_map:
        return ControlConfigV9.from_dict(overrides_map[arm_name])
    return ControlConfigV9.from_preset(arm_name)


def main(argv=None):
    p = argparse.ArgumentParser(description='Native V9 Phase-1 ablation sweep on locked V8/V9 checkpoint.')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha', required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pair-indices', default='0,3,4,10,12,13')
    p.add_argument('--arms', default='e0,e1')
    p.add_argument('--arm-configs-json', type=Path, default=None,
                   help='Optional JSON dict mapping arm name -> ControlConfigV9 dict')
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--poselink-strength', type=float, default=1.0)
    p.add_argument('--contact-hand-strength', type=float, default=0.25)
    p.add_argument('--probe-arms', default='e0', help='Comma-separated arms to run fixed-input Hand block-impact probe')
    p.add_argument('--probe-pair-count', type=int, default=3, help='How many pairs run Hand block-impact probe')
    p.add_argument('--force', action='store_true', help='Overwrite existing arm folders if present')
    args = p.parse_args(argv)

    from diffusers import QwenImage21Pipeline
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.contact_hand_adapter.runtime import base_fingerprint
    from src.pose_control.qwen21_full.native_dual_depth import DualControlOptions
    from src.pose_control.qwen21_full.native_v5.contracts import NativeControlOptionsV5
    from src.pose_control.qwen21_full.native_v6.conditioning import encode_pair, read_condition
    from src.pose_control.qwen21_full.native_v62.data import NativeFullDatasetV62, collate_native_full_v62
    from src.pose_control.qwen21_full.native_v62.generation import generate_native
    from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition
    from src.pose_control.qwen21_full.native_v9 import (
        DiagnosticsV9,
        NativeFullRuntimeV9,
        bind_native_full_v9,
        install_native_full_v9,
    )

    ckpt_sha = _sha256_file(args.checkpoint)
    if ckpt_sha != args.checkpoint_sha:
        raise ValueError(f'Checkpoint SHA mismatch: expected {args.checkpoint_sha}, got {ckpt_sha}')
    saved = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=True)
    source_arch = saved.get('architecture')
    runtime = NativeFullRuntimeV9.from_any_checkpoint(saved)
    base_sha = base_fingerprint(args.model)
    if base_sha != runtime.qwen_base_sha:
        raise ValueError(f'Qwen base SHA mismatch: {base_sha} vs {runtime.qwen_base_sha}')

    overrides_map = {}
    if args.arm_configs_json is not None:
        overrides_map = json.loads(args.arm_configs_json.read_text(encoding='utf8'))

    pair_indices = [int(x.strip()) for x in args.pair_indices.split(',') if x.strip()]
    arms = [x.strip().lower() for x in args.arms.split(',') if x.strip()]
    probe_arms = {x.strip().lower() for x in args.probe_arms.split(',') if x.strip()}
    arm_configs = {arm: _load_arm_config(arm, overrides_map) for arm in arms}

    print(f'[V9 Sweep] Checkpoint: {args.checkpoint} (SHA={ckpt_sha[:16]}..., arch={source_arch})', flush=True)
    print(f'[V9 Sweep] Qwen Base:  {args.model} (SHA={base_sha[:16]}...)', flush=True)
    print(f'[V9 Sweep] Pairs:      {pair_indices}', flush=True)
    print(f'[V9 Sweep] Arms:       {arms} (probe_arms={sorted(probe_arms)})', flush=True)

    reader = NativeFullDatasetV62(args.manifest, load_target=False, data_profile='auto')
    args.output.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    runtime.eval().to('cuda')
    pipe = QwenImage21Pipeline.from_pretrained(str(args.model), dtype=torch.bfloat16, local_files_only=True).to('cuda')
    install_info = install_native_full_v9(pipe.transformer, runtime)
    print(f'[V9 Sweep] Model loaded & V9 installed in {time.time() - t0:.1f}s', flush=True)

    manifest_path = args.output / 'sweep_manifest.json'
    if manifest_path.exists():
        sweep_record = json.loads(manifest_path.read_text(encoding='utf8'))
    else:
        sweep_record = {
            'checkpoint': str(args.checkpoint),
            'checkpoint_sha256': ckpt_sha,
            'source_architecture': source_arch,
            'qwen_base': str(args.model),
            'qwen_base_sha256': base_sha,
            'manifest': str(args.manifest),
            'steps': args.steps,
            'seed': args.seed,
            'poselink_strength': args.poselink_strength,
            'contact_hand_strength': args.contact_hand_strength,
            'pairs': {},
        }

    probe_steps = (0, max(0, args.steps // 2 - 1), max(0, args.steps - 2))

    for pair_pos, pair_idx in enumerate(pair_indices):
        row = reader.rows[pair_idx]
        pair_id = row['pair_id']
        sample = reader[pair_idx]
        batch = collate_native_full_v62([sample])
        kind = batch['native_scene_kind']
        options = NativeControlOptionsV5(
            face=True, hand=False, detail=True, interaction=(kind == 'dual'),
            body_strength=1.0, interaction_strength=1.0, detail_strength=1.0,
            face_strength=1.0, hand_strength=0.0,
            face_identity_gain=1.0, face_texture_gain=1.0, face_geometry_gain=1.0,
            hand_geometry_gain=0.0, hand_texture_gain=0.0,
        )
        base_opts = DualControlOptions(
            depth_mode='full_geometry', detail=True,
            interaction=(kind == 'dual'), raster=(kind == 'dual'), part_contact=(kind == 'dual'),
            identity=True, depth_strength=1.0, relation_strength=1.0,
            interaction_strength=1.0, identity_strength=1.0,
        )
        spec = read_condition(row['qwen_condition'], sample)
        canvas = CanvasSpec.from_record(sample['target_canvas'])
        hand, hashes, support_mask = prepare_hand_condition(batch, canvas, spec)

        # Ensure text_encoder is on GPU for encode_pair, then move to CPU during diffusion
        pipe.text_encoder.to('cuda')
        pair_encoded = encode_pair(pipe, sample, spec, include_target=False)
        pipe.text_encoder.to('cpu')
        torch.cuda.empty_cache()

        pair_dir = args.output / pair_id
        pair_dir.mkdir(parents=True, exist_ok=True)

        # Save canvas-aligned source_ref & target_gt (ONLY for offline eval/boards; never fed to model)
        v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf8').splitlines()[0])
        src_rgb_path = Path(v4_row['source_rgb']['path'])
        tgt_rgb_path = Path(v4_row['target_rgb']['path'])
        tgt_canvas_path = pair_dir / 'target_gt.png'
        src_canvas_path = pair_dir / 'source_ref.png'
        if not tgt_canvas_path.exists():
            _render_canvas_rgb(tgt_rgb_path, canvas).save(tgt_canvas_path)
        if not src_canvas_path.exists():
            # Source image has its own CanvasSpec; keep original & resized preview
            src_img = Image.open(src_rgb_path).convert('RGB')
            src_img.save(src_canvas_path)

        # Save exact ROI metadata from local_condition_v4 for offline evaluation & visualization
        loc = batch['local_condition_v4']
        h, w = canvas.canvas_hw
        roi_meta = {
            'pair_id': pair_id,
            'pair_index': pair_idx,
            'canvas_hw': [h, w],
            'valid_rect': list(canvas.valid_rect),
            'source_rgb_path': str(src_rgb_path),
            'target_rgb_path': str(tgt_rgb_path),
            'prompt_sha256': spec['prompt']['sha256'],
            'qwen_condition_profile': spec['profile'],
            'person_valid': loc.person_valid[0].tolist(),
            'face_roi_valid': loc.face_roi_valid[0].tolist(),
            'face_boxes_norm': loc.face_boxes[0].tolist(),
            'hand_roi_valid': loc.hand_roi_valid[0].tolist(),
            'hand_boxes_norm': loc.hand_boxes[0].tolist(),
            'visible_hand_joints': hand.visible.sum(-1).tolist(),
        }
        (pair_dir / 'pair_meta.json').write_text(json.dumps(roi_meta, indent=2, ensure_ascii=False), encoding='utf8')

        pair_entry = sweep_record['pairs'].setdefault(pair_id, {'pair_index': pair_idx, 'canvas_hw': [h, w], 'arms': {}})
        locked_noise_sha = pair_entry.get('initial_noise_sha256')

        for arm in arms:
            arm_dir = pair_dir / arm
            img_path = arm_dir / 'image.png'
            diag_path = arm_dir / 'diagnostics.json'
            req_path = arm_dir / 'request.json'
            if img_path.exists() and diag_path.exists() and not args.force:
                print(f'  [{pair_id}] {arm}: already exists, skipping', flush=True)
                continue

            cfg = arm_configs[arm]
            runtime.set_control_config(cfg)
            do_probe = (arm in probe_arms) and (pair_pos < args.probe_pair_count)
            observer = DiagnosticsV9(probe_hand_block_impact=do_probe, probe_step_indices=probe_steps)
            sampling = {}

            binder = partial(
                bind_native_full_v9,
                hand_condition=hand,
                hand_strength=args.contact_hand_strength,
                source_hashes=hashes,
                support_mask=support_mask,
            )

            t_start = time.time()
            with torch.no_grad():
                image = generate_native(
                    pipe, runtime, batch, pair_encoded,
                    options=options, base_options=base_opts,
                    seed=args.seed, steps=args.steps,
                    poselink_strength=args.poselink_strength,
                    observer=observer, sampling_report=sampling,
                    bind_control=binder,
                )
            elapsed = time.time() - t_start
            if image.size != (w, h):
                raise ValueError(f'Image size mismatch: {image.size} vs {(w, h)}')

            noise_sha = sampling['initial_noise_sha256']
            if locked_noise_sha is None:
                locked_noise_sha = noise_sha
                pair_entry['initial_noise_sha256'] = locked_noise_sha
            elif noise_sha != locked_noise_sha:
                raise RuntimeError(f'Initial noise SHA drift on {pair_id}/{arm}!')

            arm_dir.mkdir(parents=True, exist_ok=True)
            image.save(img_path)
            img_sha = _sha256_file(img_path)
            report = observer.report()
            diag_path.write_text(json.dumps({'diagnostics': report, 'sampling': sampling}, indent=2, ensure_ascii=False), encoding='utf8')
            req = {
                'arm': arm,
                'pair_id': pair_id,
                'pair_index': pair_idx,
                'checkpoint': str(args.checkpoint),
                'checkpoint_sha256': ckpt_sha,
                'qwen_base_sha256': base_sha,
                'v9_control_config': cfg.to_dict(),
                'poselink_strength': args.poselink_strength,
                'contact_hand_strength': args.contact_hand_strength,
                'steps': args.steps,
                'seed': args.seed,
                'initial_noise_sha256': noise_sha,
                'prompt_sha256': spec['prompt']['sha256'],
                'image_sha256': img_sha,
                'elapsed_sec': round(elapsed, 2),
                'probed_hand_impact': do_probe,
                'diagnostics_summary': report['summary'],
            }
            req_path.write_text(json.dumps(req, indent=2, ensure_ascii=False), encoding='utf8')
            pair_entry['arms'][arm] = {
                'image_sha256': img_sha,
                'elapsed_sec': round(elapsed, 2),
                'preset': cfg.preset,
                'probed_hand_impact': do_probe,
            }
            manifest_path.write_text(json.dumps(sweep_record, indent=2, ensure_ascii=False), encoding='utf8')

            # Print concise live summary
            s = report['summary']
            b_late = s['rms_ratio_by_branch_phase_roi'].get('body', {}).get('late', {}).get('face_roi', {}).get('mean', 0.0)
            p_late = s['rms_ratio_by_branch_phase_roi'].get('poselink', {}).get('late', {}).get('face_roi', {}).get('mean', 0.0)
            f_late = s['rms_ratio_by_branch_phase_roi'].get('face', {}).get('late', {}).get('face_roi', {}).get('mean', 0.0)
            h_late = s['hand_attention_by_phase'].get('late', {}).get('mean_rms_ratio', 0.0)
            c_bf = s['cosine_by_pair_phase_roi'].get('body__vs__face', {}).get('late', {}).get('face_roi', {}).get('mean', float('nan'))
            print(
                f'  [{pair_id}] {arm:4s} ({elapsed:5.1f}s) | late face_roi R: body={b_late:.3f} pl={p_late:.3f} face={f_late:.3f} '
                f'| hand_attn={h_late:.3f} | cos(body,face)={c_bf:+.3f}',
                flush=True,
            )

    print(f'[V9 Sweep] Completed {len(pair_indices)} pairs x {len(arms)} arms -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
