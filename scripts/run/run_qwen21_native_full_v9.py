#!/usr/bin/env python3
"""Run Native Full V9 decoupled control inference (accepts V8 or V9 checkpoints)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pose_control.qwen21_full.native_v5.cli import add_controls, options_for


def _parse_v9_config(args):
    from src.pose_control.qwen21_full.native_v9 import ControlConfigV9

    if args.v9_config_json is not None:
        raw = json.loads(args.v9_config_json.read_text(encoding='utf8'))
        return ControlConfigV9.from_dict(raw)
    return ControlConfigV9.from_preset(args.v9_preset)


def main(argv=None):
    p = argparse.ArgumentParser(description='native_full_v9 decoupled-control inference.')
    for name in ('checkpoint', 'manifest', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--checkpoint-sha', required=True, help='Pinned V8 or V9 checkpoint SHA256')
    p.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[2] / 'models/Qwen-Image-2.1')
    p.add_argument('--pair-index', type=int, default=0)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--prompt', default=None)
    p.add_argument('--poselink-strength', type=float, default=1.0)
    p.add_argument('--contact-hand-strength', type=float, default=0.25)
    p.add_argument('--v9-preset', default='e0_baseline',
                   help='e0_baseline|e1_pose_late_decay|e2_face_late_boost|e3_hand_schedule|e4_spatial_decoupled|e5_residual_capped')
    p.add_argument('--v9-config-json', type=Path, default=None, help='Optional JSON overriding --v9-preset')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--probe-hand-impact', action='store_true',
                   help='Run fixed-input Hand ON/OFF block-output impact probe on early/mid/late steps')
    p.add_argument('--hand-condition', type=Path, default=None)
    p.add_argument('--hand-condition-sha', default=None)
    p.add_argument('--hand-condition-driver-sha', default=None)
    add_controls(p, legacy_hand=False)
    args = p.parse_args(argv)

    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps <= 0 or args.pair_index < 0:
        raise ValueError('Positive steps and valid pair index required')
    for val in (args.poselink_strength, args.contact_hand_strength):
        if not math.isfinite(val) or val < 0:
            raise ValueError('Strength must be finite nonnegative')

    import torch
    from diffusers import QwenImage21Pipeline
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.contact_hand_adapter.runtime import base_fingerprint, load_condition
    from src.pose_control.qwen21_full.native_v5.conditioning import verified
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
    from src.pose_edit.common import sha256_file

    ckpt_sha = sha256_file(args.checkpoint)
    if ckpt_sha != args.checkpoint_sha:
        raise ValueError(f'Checkpoint SHA256 mismatch: expected {args.checkpoint_sha}, got {ckpt_sha}')
    v9_config = _parse_v9_config(args)
    saved = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=True)
    source_arch = saved.get('architecture')
    runtime = NativeFullRuntimeV9.from_any_checkpoint(saved, control_config=v9_config)
    if runtime.config.verification_only:
        raise ValueError('Verification checkpoints cannot run production inference')
    base_sha = base_fingerprint(args.model)
    if base_sha != runtime.qwen_base_sha:
        raise ValueError('Checkpoint belongs to a different frozen Qwen base')

    reader = NativeFullDatasetV62(args.manifest, load_target=False, data_profile=args.data_profile)
    sample = reader[args.pair_index]
    batch = collate_native_full_v62([sample])
    options, base = options_for(args, batch['native_scene_kind'], legacy_hand=False)
    spec = read_condition(reader.rows[args.pair_index]['qwen_condition'], sample)
    if args.prompt is not None and args.prompt != spec['prompt']['text']:
        raise ValueError('Explicit Prompt differs from locked per-pair Plan A')

    explicit = None
    if args.hand_condition is not None:
        explicit = load_condition(verified({'path': str(args.hand_condition.resolve()), 'sha256': args.hand_condition_sha}))
    canvas = CanvasSpec.from_record(sample['target_canvas'])
    hand, hashes, support_mask = prepare_hand_condition(
        batch, canvas, spec, condition=explicit, driver_record_sha256=args.hand_condition_driver_sha
    )
    binder = partial(
        bind_native_full_v9,
        hand_condition=hand,
        hand_strength=args.contact_hand_strength,
        source_hashes=hashes,
        support_mask=support_mask,
    )

    runtime.eval().to('cuda')
    pipe = QwenImage21Pipeline.from_pretrained(str(args.model), dtype=torch.bfloat16, local_files_only=True).to('cuda')
    install = install_native_full_v9(pipe.transformer, runtime)
    h, w = sample['target_canvas']['canvas_hw']
    pair = encode_pair(pipe, sample, spec, include_target=False)
    pipe.text_encoder.to('cpu')

    args.output.mkdir(parents=True, exist_ok=False)
    probe_steps = (0, max(0, args.steps // 2 - 1), max(0, args.steps - 2)) if args.probe_hand_impact else ()
    observer = DiagnosticsV9(probe_hand_block_impact=args.probe_hand_impact, probe_step_indices=probe_steps) if (args.diagnostics or args.probe_hand_impact) else None
    sampling = {} if observer is not None else None
    with torch.no_grad():
        image = generate_native(
            pipe, runtime, batch, pair,
            options=options, base_options=base,
            seed=args.seed, steps=args.steps,
            poselink_strength=args.poselink_strength,
            observer=observer, sampling_report=sampling,
            bind_control=binder,
        )
    if image.size != (w, h):
        raise ValueError('Generated image grid differs')
    image.save(args.output / 'image.png')
    if observer is not None:
        with (args.output / 'diagnostics.json').open('x', encoding='utf8') as f:
            json.dump({'diagnostics': observer.report(), 'sampling': sampling}, f, ensure_ascii=False, indent=2)
    with (args.output / 'request.json').open('x', encoding='utf8') as f:
        json.dump({
            'architecture': 'native_full_v9',
            'source_checkpoint_architecture': source_arch,
            'checkpoint_sha256': ckpt_sha,
            'qwen_base_sha256': base_sha,
            'v9_control_config': v9_config.to_dict(),
            'pose_config': runtime.pose_config.to_dict(),
            'poselink_strength': args.poselink_strength,
            'contact_hand_strength': args.contact_hand_strength,
            'data_profile': sample['data_profile'],
            'pair': sample['pair_metadata'],
            'controls': asdict(options),
            'base': asdict(base),
            'installation': install,
            'qwen_condition_profile': spec['profile'],
            'prompt_sha256': spec['prompt']['sha256'],
            'target_rgb_loaded': False,
            'steps': args.steps,
            'seed': args.seed,
            'visible_hand_joints': hand.visible.sum(-1).tolist(),
        }, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
