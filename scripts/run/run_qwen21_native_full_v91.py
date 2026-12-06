#!/usr/bin/env python3
"""Run Native Full V9.1 (Identity-Only FaceID + Contact Hand V3 + V9.1 Coordinator) inference."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from functools import partial
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pose_control.qwen21_full.native_v5.cli import add_controls, options_for


def _parse_v91_control_config(args):
    from src.pose_control.qwen21_full.native_v91.contracts import ControlConfigV91

    if args.v91_config_json is not None:
        raw = json.loads(args.v91_config_json.read_text(encoding='utf-8'))
        block = raw.get('control_config_v91', raw)
        return ControlConfigV91.from_dict(block)
    return ControlConfigV91.from_preset(args.v91_preset)


def main(argv=None):
    p = argparse.ArgumentParser(description='native_full_v91 identity-only FaceID inference.')
    for name in ('checkpoint', 'manifest', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--checkpoint-sha', required=True, help='Pinned V9.1 checkpoint SHA256')
    p.add_argument('--model', type=Path, default=Path(__file__).resolve().parents[2] / 'models/Qwen-Image-2.1')
    p.add_argument('--antelope-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-models/repo-models/antelopev2'))
    p.add_argument('--faceid-cache-dir', type=Path, default=None, help='Optional offline FaceID feature cache directory')
    p.add_argument('--pair-index', type=int, default=0)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--prompt', default=None)
    p.add_argument('--poselink-strength', type=float, default=1.0)
    p.add_argument('--contact-hand-strength', type=float, default=0.25)
    p.add_argument('--faceid-strength', type=float, default=1.0)
    p.add_argument('--v91-preset', default='v91_default',
                   help='v91_default|v91_zero_faceid|v91_e0_compat|v91_hand_spatial')
    p.add_argument('--v91-config-json', type=Path, default=None, help='Optional V9.1 JSON overriding --v91-preset')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--probe-faceid-impact', action='store_true',
                   help='Run fixed-input FaceID ON/OFF block-output impact probe on early/mid/late steps')
    p.add_argument('--hand-condition', type=Path, default=None)
    p.add_argument('--hand-condition-sha', default=None)
    p.add_argument('--hand-condition-driver-sha', default=None)
    add_controls(p, legacy_hand=False)
    args = p.parse_args(argv)

    if args.output.exists():
        raise FileExistsError(args.output)
    if args.steps <= 0 or args.pair_index < 0:
        raise ValueError('Positive steps and valid pair index required')
    for val in (args.poselink_strength, args.contact_hand_strength, args.faceid_strength):
        if not math.isfinite(val) or val < 0:
            raise ValueError('Strength must be finite nonnegative')

    import torch
    from diffusers import QwenImage21Pipeline
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.contact_hand_adapter.runtime import base_fingerprint, load_condition
    from src.pose_control.native_faceid.diagnostics import FaceIDDiagnostics
    from src.pose_control.native_faceid.encoder import FaceIDFeatureCache, FrozenMultiLevelFaceIDEncoder
    from src.pose_control.qwen21_full.native_v5.conditioning import verified
    from src.pose_control.qwen21_full.native_v6.conditioning import encode_pair, read_condition
    from src.pose_control.qwen21_full.native_v62.data import NativeFullDatasetV62, collate_native_full_v62
    from src.pose_control.qwen21_full.native_v62.generation import generate_native
    from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition
    from src.pose_control.qwen21_full.native_v91 import (
        ARCHITECTURE,
        NativeFullRuntimeV91,
        bind_native_full_v91,
        install_native_full_v91,
        prepare_faceid_condition,
    )
    from src.pose_edit.common import sha256_file

    ckpt_sha = sha256_file(args.checkpoint)
    if ckpt_sha != args.checkpoint_sha:
        raise ValueError(f'Checkpoint SHA256 mismatch: expected {args.checkpoint_sha}, got {ckpt_sha}')

    ctrl_config = _parse_v91_control_config(args)
    saved = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=True)
    runtime = NativeFullRuntimeV91.from_checkpoint(saved).set_control_config(ctrl_config)
    if runtime.config.verification_only:
        raise ValueError('Verification checkpoints cannot run production inference')
    base_sha = base_fingerprint(args.model)
    if base_sha != runtime.qwen_base_sha:
        raise ValueError('Checkpoint belongs to a different frozen Qwen base')

    reader = NativeFullDatasetV62(args.manifest, load_target=False, data_profile=args.data_profile)
    sample = reader[args.pair_index]
    batch = collate_native_full_v62([sample])
    options, base = options_for(args, batch['native_scene_kind'], legacy_hand=False)
    # V9.1 strictly disables all legacy Face / Detail / Hand block branches.
    options = replace(
        options,
        face=False,
        hand=False,
        detail=False,
        face_strength=0.0,
        detail_strength=0.0,
        hand_strength=0.0,
        face_identity_gain=0.0,
        face_texture_gain=0.0,
        face_geometry_gain=0.0,
        hand_geometry_gain=0.0,
        hand_texture_gain=0.0,
    )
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

    encoder = FrozenMultiLevelFaceIDEncoder(antelope_dir=args.antelope_dir)
    cache = FaceIDFeatureCache(args.faceid_cache_dir) if args.faceid_cache_dir is not None else None
    faceid_cond = prepare_faceid_condition(
        batch,
        spec,
        encoder=encoder,
        token_hw=tuple(canvas.token_hw),
        config=runtime.faceid_config,
        cache=cache,
    )

    binder = partial(
        bind_native_full_v91,
        hand_condition=hand,
        faceid_condition=faceid_cond,
        hand_strength=args.contact_hand_strength,
        faceid_strength=args.faceid_strength,
        source_hashes=hashes,
        support_mask=support_mask,
    )

    runtime.eval().to('cuda')
    pipe = QwenImage21Pipeline.from_pretrained(str(args.model), dtype=torch.bfloat16, local_files_only=True).to('cuda')
    install = install_native_full_v91(pipe.transformer, runtime)
    h, w = sample['target_canvas']['canvas_hw']
    pair = encode_pair(pipe, sample, spec, include_target=False)
    pipe.text_encoder.to('cpu')

    args.output.mkdir(parents=True, exist_ok=False)
    probe_steps = (0, max(0, args.steps // 2 - 1), max(0, args.steps - 2)) if args.probe_faceid_impact else ()
    observer = (
        FaceIDDiagnostics(probe_faceid_block_impact=args.probe_faceid_impact, probe_step_indices=probe_steps)
        if (args.diagnostics or args.probe_faceid_impact)
        else None
    )
    sampling = {} if observer is not None else None
    with torch.no_grad():
        image = generate_native(
            pipe,
            runtime,
            batch,
            pair,
            options=options,
            base_options=base,
            seed=args.seed,
            steps=args.steps,
            poselink_strength=args.poselink_strength,
            observer=observer,
            sampling_report=sampling,
            bind_control=binder,
        )
    if image.size != (w, h):
        raise ValueError('Generated image grid differs')
    image.save(args.output / 'image.png')
    if observer is not None:
        with (args.output / 'diagnostics.json').open('x', encoding='utf-8') as f:
            json.dump({'diagnostics': observer.report(), 'sampling': sampling}, f, ensure_ascii=False, indent=2)
    with (args.output / 'request.json').open('x', encoding='utf-8') as f:
        json.dump({
            'architecture': ARCHITECTURE,
            'checkpoint_sha256': ckpt_sha,
            'qwen_base_sha256': base_sha,
            'faceid_config': runtime.faceid_config.to_dict(),
            'control_config_v91': ctrl_config.to_dict(),
            'pose_config': runtime.pose_config.to_dict(),
            'poselink_strength': args.poselink_strength,
            'contact_hand_strength': args.contact_hand_strength,
            'faceid_strength': args.faceid_strength,
            'faceid_valid': faceid_cond.features.valid.tolist(),
            'faceid_quality': faceid_cond.features.quality.tolist(),
            'faceid_provenance': list(faceid_cond.features.metadata),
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
