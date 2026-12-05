#!/usr/bin/env python3
"""Combine two SHA-pinned parents and verify the serialized V8 checkpoint."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('native-v7', 'contact-hand', 'output', 'report'):
        parser.add_argument('--' + name, required=True, type=Path)
    for name in ('native-v7-sha', 'contact-hand-sha', 'base-sha'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args(argv)
    paths = [path.resolve() for path in (args.native_v7, args.contact_hand, args.output, args.report)]
    if len(set(paths)) != len(paths) or args.output.exists() or args.report.exists():
        raise FileExistsError('Use distinct new V8 checkpoint and report paths')

    import torch
    from src.pose_control.contact_hand_adapter.runtime import load_adapter
    from src.pose_control.qwen21_full.native_depth_runtime import _check_state
    from src.pose_control.qwen21_full.native_v8.runtime import ARCHITECTURE, CONTACT_PREFIX, NativeFullRuntimeV8
    from src.pose_edit.common import sha256_file

    pins = ((args.native_v7, args.native_v7_sha), (args.contact_hand, args.contact_hand_sha))
    for path, expected in pins:
        if sha256_file(path) != expected:
            raise ValueError(f'Parent checkpoint SHA256 differs for {path}')
    native = torch.load(args.native_v7, map_location='cpu', mmap=True, weights_only=True)
    adapter, hand = load_adapter(args.contact_hand, base_sha=args.base_sha)
    hand_state = torch.load(args.contact_hand, map_location='cpu', mmap=True, weights_only=True)['adapter']
    _check_state(hand_state, adapter.state_dict())
    runtime = NativeFullRuntimeV8.from_v7_checkpoint(native, adapter, base_sha=args.base_sha)
    parents = {'native_v7': {'path': str(paths[0]), 'sha256': args.native_v7_sha},
               'contact_hand_v3': {'path': str(paths[1]), 'sha256': args.contact_hand_sha,
                                   'step': hand['step'], 'base_sha256': hand['base_sha']}}
    for name, record in parents.items():
        print(f'{name} {json.dumps(record)}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix='.native-v8-migration-') as directory:
        candidate = Path(directory) / args.output.name
        with candidate.open('xb') as stream:
            torch.save(runtime.checkpoint_payload(metadata={'parents': parents, 'phase': 'S0'}), stream)
        checked = NativeFullRuntimeV8.from_checkpoint(torch.load(candidate, map_location='cpu', weights_only=True))
        tensor_count = 0
        for key, value in checked.state_dict().items():
            if not torch.is_tensor(value):
                continue
            expected = (hand_state[key.removeprefix(CONTACT_PREFIX)] if key.startswith(CONTACT_PREFIX)
                        else native['state_dict'][key])
            if value.dtype != expected.dtype or not torch.equal(value, expected):
                raise RuntimeError(f'Readback differs from parent tensor {key}')
            tensor_count += 1
        for path, expected in pins:
            if sha256_file(path) != expected:
                raise RuntimeError(f'Parent checkpoint changed during migration: {path}')
        output_sha = sha256_file(candidate)
        os.link(candidate, args.output)
    report = {'architecture': ARCHITECTURE, 'parents': parents, 'qwen_base_sha256': args.base_sha,
              'output': str(paths[2]), 'output_sha256': output_sha,
              'strict_readback': True, 'tensors_verified_against_parents': tensor_count,
              'contact_hand_layers': list(checked.contact_hand_adapter.config.layers),
              'profile': checked.profile, 'training_started': False, 'inheritance': runtime.inheritance_report}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(f'Native V8 {paths[2]} SHA256={report["output_sha256"]} tensors={tensor_count}', flush=True)


if __name__ == '__main__':
    main()
