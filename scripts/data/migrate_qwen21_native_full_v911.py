#!/usr/bin/env python3
"""Migrate a SHA-pinned Native V9.1 (or V8/V9) checkpoint into Native V9.1.1 with strict verification.

Guarantees:
- Verifies parent SHA256 before and after migration.
- For V9.1 -> V9.1.1: strictly inherits every unchanged tensor bit-for-bit (Body, PoseLink,
  Interaction, Contact Hand V3, and unchanged FaceID modules); independently initializes only
  explicitly declared new/replaced FaceID modules (e.g. semantic_gate native_lowrank q_down/q_up).
- Zero silent missing keys and zero strict=False loading.
- Performs atomic write + strict NativeFullRuntimeV91.from_checkpoint readback verification.
- Does NOT inherit optimizer or RNG state and does NOT start training.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _load_v911_configs(config_path: Path | None, resampler_preset: str | None):
    from src.pose_control.native_faceid.contracts import FaceIDConfig
    from src.pose_control.qwen21_full.native_v91.contracts import ControlConfigV91

    if config_path is None:
        faceid_cfg = (
            FaceIDConfig.from_resampler_preset(resampler_preset)
            if resampler_preset
            else FaceIDConfig()
        )
        return faceid_cfg, ControlConfigV91.v91_default()
    raw = json.loads(config_path.read_text(encoding='utf-8'))
    faceid_raw = dict(raw.get('faceid_config') or {})
    if resampler_preset is not None:
        preset_cfg = FaceIDConfig.from_resampler_preset(resampler_preset)
        for field_name in ('resampler_width', 'resampler_depth', 'resampler_heads', 'num_id_tokens'):
            faceid_raw[field_name] = getattr(preset_cfg, field_name)
    return FaceIDConfig.from_dict(faceid_raw), ControlConfigV91.from_dict(raw.get('control_config_v91'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, type=Path, help='Source Native V9.1 (or V8/V9) checkpoint path')
    parser.add_argument('--parent-sha', required=True, help='Pinned SHA256 of source checkpoint')
    parser.add_argument('--output', required=True, type=Path, help='Destination Native V9.1.1 checkpoint path')
    parser.add_argument('--report', required=True, type=Path, help='Destination JSON migration report path')
    parser.add_argument('--config-json', type=Path, default=None, help='Optional V9.1.1 config JSON')
    parser.add_argument('--resampler-preset', choices=('full', 'medium', 'lite'), default=None,
                        help='Optional Resampler capacity preset override')
    parser.add_argument('--profile', default='frozen', choices=('frozen', 'faceid-only', 'faceid-heads'),
                        help='Initial trainability profile recorded in V9.1.1 checkpoint (default: frozen)')
    args = parser.parse_args(argv)

    paths = [p.resolve() for p in (args.parent, args.output, args.report)]
    if len(set(paths)) != len(paths) or args.output.exists() or args.report.exists():
        raise FileExistsError('Use distinct new V9.1.1 checkpoint and report paths (never overwrite existing artifacts)')

    import torch
    from src.pose_control.qwen21_full.native_v91.contracts import (
        ARCHITECTURE,
        FACEID_PREFIX,
        RETIRED_LEGACY_FACE_PREFIXES,
        RETIRED_LEGACY_HAND_PREFIXES,
    )
    from src.pose_control.qwen21_full.native_v91.runtime import NativeFullRuntimeV91
    from src.pose_edit.common import sha256_file

    actual_parent_sha = sha256_file(args.parent)
    if actual_parent_sha != args.parent_sha:
        raise ValueError(f'Parent checkpoint SHA256 differs: expected {args.parent_sha}, got {actual_parent_sha}')

    faceid_cfg, ctrl_cfg = _load_v911_configs(args.config_json, args.resampler_preset)
    parent_saved = torch.load(args.parent, map_location='cpu', mmap=True, weights_only=True)
    parent_arch = parent_saved.get('architecture')
    parent_state = parent_saved['state_dict']

    if parent_arch == ARCHITECTURE:
        runtime = NativeFullRuntimeV91.from_v91_checkpoint(
            parent_saved,
            faceid_config=faceid_cfg,
            control_config=ctrl_cfg,
            profile=args.profile,
        )
    else:
        runtime = NativeFullRuntimeV91.from_v8_or_v9_checkpoint(
            parent_saved,
            faceid_config=faceid_cfg,
            control_config=ctrl_cfg,
            profile=args.profile,
        )

    parent_record = {
        'path': str(paths[0]),
        'sha256': args.parent_sha,
        'architecture': parent_arch,
        'faceid_schema': parent_saved.get('runtime_config', {}).get('faceid_schema'),
        'qwen_base_sha256': runtime.qwen_base_sha,
    }
    print(f'parent {json.dumps(parent_record, ensure_ascii=False)}', flush=True)

    retired_legacy = RETIRED_LEGACY_FACE_PREFIXES + RETIRED_LEGACY_HAND_PREFIXES
    new_or_replaced = set(runtime.inheritance_report.get('new_keys', [])) | set(
        runtime.inheritance_report.get('replaced_keys', [])
    ) | set(runtime.inheritance_report.get('new_faceid_keys', []))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix='.native-v911-migration-') as directory:
        candidate = Path(directory) / args.output.name
        payload = runtime.checkpoint_payload(metadata={
            'parent': parent_record,
            'config_json': str(args.config_json.resolve()) if args.config_json is not None else None,
            'phase': 'V9.1.1-init',
        })
        with candidate.open('xb') as stream:
            torch.save(payload, stream)

        reloaded_raw = torch.load(candidate, map_location='cpu', weights_only=True)
        checked = NativeFullRuntimeV91.from_checkpoint(reloaded_raw)
        checked_state = checked.state_dict()

        inherited_verified = 0
        initialized_verified = 0
        for key, value in checked_state.items():
            if not torch.is_tensor(value):
                continue
            if key.startswith(retired_legacy):
                raise RuntimeError(f'Retired legacy key leaked into V9.1.1 checkpoint: {key}')
            if key in new_or_replaced:
                if not torch.isfinite(value).all():
                    raise RuntimeError(f'Non-finite newly initialized tensor: {key}')
                if key.startswith(FACEID_PREFIX) and key.endswith('.up.weight') and torch.count_nonzero(value).item() != 0:
                    raise RuntimeError(f'FaceID low-rank up projection must be zero-initialized: {key}')
                initialized_verified += 1
                continue
            expected = parent_state[key]
            if value.dtype != expected.dtype or value.shape != expected.shape or not torch.equal(value.cpu(), expected.cpu()):
                raise RuntimeError(f'Readback tensor differs from parent: {key}')
            inherited_verified += 1

        if sha256_file(args.parent) != args.parent_sha:
            raise RuntimeError('Parent checkpoint mutated during migration')
        output_sha = sha256_file(candidate)
        os.link(candidate, args.output)

    report = {
        'architecture': ARCHITECTURE,
        'version': '9.1.1',
        'parent': parent_record,
        'output': str(paths[1]),
        'output_sha256': output_sha,
        'strict_readback': True,
        'tensors_verified_against_parent': inherited_verified,
        'initialized_tensors_verified': initialized_verified,
        'zero_init_output_heads_verified': all(
            torch.count_nonzero(h.up.weight).item() == 0
            for h in checked.faceid_adapter.attention.output_heads
        ),
        'legacy_face_active': False,
        'optimizer_inherited': False,
        'rng_inherited': False,
        'profile': checked.profile,
        'training_started': False,
        'faceid_config': checked.faceid_config.to_dict(),
        'control_config_v91': checked.control_config.to_dict(),
        'contact_hand_layers': list(checked.contact_hand_adapter.config.layers),
        'parameter_summary': checked.parameter_summary(),
        'inheritance': runtime.inheritance_report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(
        f'Native V9.1.1 {paths[1]} SHA256={output_sha} '
        f'inherited_tensors={inherited_verified} initialized_tensors={initialized_verified}',
        flush=True,
    )


if __name__ == '__main__':
    main()
