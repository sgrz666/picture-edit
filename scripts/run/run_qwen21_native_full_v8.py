#!/usr/bin/env python3
"""Run Native V8 with ordered Native geometry and Contact Hand V3."""

from functools import partial
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def add_arguments(parser):
    parser.add_argument('--checkpoint-sha', required=True, help='Pinned Native V8 checkpoint SHA256')
    parser.add_argument('--contact-hand-strength', type=float, default=.25,
                        help='Contact Hand V3 residual gain, with 0 for a paired baseline')
    parser.add_argument('--hand-condition', type=Path, help='Optional Contact Hand condition for this manifest row')
    parser.add_argument('--hand-condition-sha', help='Required SHA256 for --hand-condition')
    parser.add_argument('--hand-condition-driver-sha', help='Native Driver SHA256 bound to this hand condition')


def configure_runtime(runtime, args):
    from src.pose_control.contact_hand_adapter.runtime import base_fingerprint
    from src.pose_edit.common import sha256_file

    if not math.isfinite(args.contact_hand_strength) or args.contact_hand_strength < 0:
        raise ValueError('Contact Hand strength must be finite and nonnegative')
    sidecar = (args.hand_condition, args.hand_condition_sha, args.hand_condition_driver_sha)
    if any(value is not None for value in sidecar) and any(value is None for value in sidecar):
        raise ValueError('Supply --hand-condition, --hand-condition-sha and --hand-condition-driver-sha together')
    checkpoint_sha = sha256_file(args.checkpoint)
    if checkpoint_sha != args.checkpoint_sha:
        raise ValueError('Native V8 checkpoint SHA256 differs')
    sha = base_fingerprint(args.model)
    if sha != runtime.qwen_base_sha:
        raise ValueError('V8 checkpoint belongs to a different frozen Qwen base')
    return {'qwen_base_sha256': sha, 'checkpoint_sha256': checkpoint_sha,
            'contact_hand_strength': args.contact_hand_strength}


def prepare_generation(args, sample, batch, spec):
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.contact_hand_adapter.runtime import load_condition
    from src.pose_control.qwen21_full.native_v5.conditioning import verified
    from src.pose_control.qwen21_full.native_v8 import bind_native_full_v8
    from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition

    explicit = None
    if args.hand_condition is not None:
        explicit = load_condition(verified({'path': str(args.hand_condition.resolve()), 'sha256': args.hand_condition_sha}))
    canvas = CanvasSpec.from_record(sample['target_canvas'])
    hand, hashes, support_mask = prepare_hand_condition(batch, canvas, spec, condition=explicit,
                                                        driver_record_sha256=args.hand_condition_driver_sha)
    binder = partial(bind_native_full_v8, hand_condition=hand,
                     hand_strength=args.contact_hand_strength, source_hashes=hashes, support_mask=support_mask)
    metadata = {'hand_condition_sha256': args.hand_condition_sha, 'hand_canvas_sha256': canvas.fingerprint(),
                'hand_source_sha256s': hashes, 'visible_hand_joints': hand.visible.sum(-1).tolist(),
                'hand_appearance_valid': None if hand.appearance_valid is None else hand.appearance_valid.tolist(),
                'explicit_hand_pairs': len(hand.pairs), 'hand_mesh_supplied': hand.mesh is not None,
                'hand_geometry_map_pixels': None if hand.map_valid is None else hand.map_valid.sum((0, 2, 3)).tolist(),
                'driver_record_sha256': batch['local_condition_v4'].metadata[0]['driver_record_sha256']}
    return {'bind_control': binder}, metadata


def main(argv=None):
    from scripts.run.run_qwen21_native_full_v62 import main as shared_main
    from src.pose_control.qwen21_full.native_v8 import NativeFullRuntimeV8, install_native_full_v8

    return shared_main(argv, runtime_type=NativeFullRuntimeV8, installer=install_native_full_v8,
                       architecture='native_full_v8', add_arguments=add_arguments,
                       configure_runtime=configure_runtime, prepare_generation=prepare_generation, legacy_hand=False)


if __name__ == '__main__':
    main()
