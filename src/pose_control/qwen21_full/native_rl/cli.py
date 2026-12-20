"""Native V6.2/V7 online RL with fixed held-out ODE evaluation."""

import argparse
from contextlib import ExitStack
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

from src.pose_control.rl_schedule import DENOISING_STEPS

from .rewards import reward_weights as _reward_weights
from .validation import add_regression_arguments, regression_limits, regressions, upper_regression_limits


def _emit(payload, *, stream=None, ensure_ascii=True):
    """Emit structured progress JSON without letting a broken SSH/tee pipe abort training."""
    try:
        print(json.dumps(payload, ensure_ascii=ensure_ascii), flush=True, file=stream or sys.stdout)
    except BrokenPipeError:
        pass


def _arguments(argv):
    from src.evaluation.native_kprpe import add_adaface_arguments, adaface_arguments
    from .runner import add_sde_arguments, configure_sde
    from .spatial_reward import add_spatial_arguments, configure_spatial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check-data', 'preflight', 'train', 'resume'))
    parser.add_argument('--config', type=Path, required=True, help='Native V6.2 or V7 SFT configuration with bound data/cache/initialization')
    parser.add_argument('--output', type=Path, help='New run directory under /data/shangguanrz/')
    parser.add_argument('--checkpoint', type=Path, help='Committed RL checkpoint for resume')
    parser.add_argument('--models', type=Path, default=Path('/home/shangguanrz/project/pic-edit/models'))
    add_adaface_arguments(parser)
    parser.add_argument('--route', help='Route name from the SFT configuration')
    parser.add_argument('--updates', '--optimizer-updates', type=int, default=1, help='Number of successful optimizer.step calls')
    parser.add_argument('--max-rollout-batches', type=int, help='Rollout cap including groups without an effective advantage (default: 5 × updates)')
    parser.add_argument('--pose-device', default='cpu', help='SDPose detector/inference device, e.g. cpu or cuda:0')
    parser.add_argument('--pose-python', type=Path, help='SDPose interpreter (default: the project SDPose environment)')
    parser.add_argument('--background-index', type=Path, help='Optional SHA-bound Source mask evidence indexed by source and pair')
    parser.add_argument('--background-weight', type=float, help='Background fraction before applying SpatialReward')
    parser.add_argument('--reward-profile', choices=('legacy', 'hands42', 'dual-unlabeled', 'v911_dual'),
                        help='Default: hands42 with SpatialReward (v911_dual for V9.1.1 dual), legacy otherwise')
    parser.add_argument('--reward-weights-json', type=str,
                        help='Optional JSON string or path overriding reward weights without hardcoding')
    parser.add_argument('--contact-weight', type=float, help='Optional Contact reward weight in v911_dual')
    parser.add_argument('--person-count-reward-weight', type=float,
                        help='Optional person_count reward weight in v911_dual (default 0; handled via cost)')
    parser.add_argument('--spatial-interaction-reward', action='store_true',
                        help='Include spatial_interaction in GDPO reward weights (default False; diagnostic-only)')
    parser.add_argument('--policy-profile', choices=('geometry-only', 'hand-only', 'faceid-only',
                                                     'local-only', 'joint-heads', 'joint-heads-gated'),
                        help='V9.1/V9.1.1 trainable branch profile (default: joint-heads)')
    parser.add_argument('--train-semantic-gate', action='store_true',
                        help='Allow FaceID semantic_gate to train in faceid-only/local-only/joint-heads-gated')
    parser.add_argument('--train-hand-gate', action='store_true',
                        help='Allow Contact Hand gate to train in joint-heads-gated')
    parser.add_argument('--branch-lrs', type=str,
                        help='Optional JSON string/path or comma-separated branch=lr overrides')
    parser.add_argument('--antelope-dir', type=Path, help='Override AntelopeV2 directory for V9.1 FaceID')
    parser.add_argument('--faceid-cache-dir', type=Path, help='Override FaceID V2 feature cache directory')
    parser.add_argument('--contact-hand-strength', type=float, help='Override Contact Hand V3 strength for V9.1')
    parser.add_argument('--faceid-strength', type=float, help='Override Native FaceID strength for V9.1')
    parser.add_argument('--v91-preset', type=str, help='Override V9.1 coordinator preset')
    parser.add_argument('--v91-control-json', type=Path, help='Override V9.1 ControlConfigV91 from JSON')
    parser.add_argument('--allow-init-sft', action='store_true',
                        help='Allow untrained V9.1/V9.1.1 FaceID init checkpoint (e.g., for geometry-only/hand-only smoke)')
    parser.add_argument('--diagnostics', action='store_true',
                        help='Capture DiagnosticsV9 + FaceIDDiagnostics during rollout')
    parser.add_argument('--branch-advantage-mode', choices=('shared', 'decoupled'), default='shared',
                        help='P2 experimental per-branch advantage decoupling (default: shared)')
    add_spatial_arguments(parser)
    parser.add_argument('--group-size', type=int, default=8)
    parser.add_argument('--groups-per-update', type=int, default=4)
    parser.add_argument('--steps', type=int, default=DENOISING_STEPS)
    parser.add_argument('--eval-steps', type=int, default=DENOISING_STEPS, help='Independent ODE validation steps')
    add_sde_arguments(parser)
    parser.add_argument('--noise-level', type=float, default=.7)
    parser.add_argument('--aggregation', choices=('gdpo', 'gdpo-guarded', 'sum'), default='gdpo-guarded')
    parser.add_argument('--pose-only', action='store_true')
    parser.add_argument('--std-floor', type=float, default=.001)
    parser.add_argument('--constraint-weight', type=float, default=0.,
                        help='Default post-GDPO weight for confirmed dual failures when per-cost weights are unset')
    parser.add_argument('--count-cost-weight', type=float,
                        help='Separate post-GDPO cost weight for high-confidence person count errors (default: --constraint-weight)')
    parser.add_argument('--swap-cost-weight', type=float,
                        help='Separate post-GDPO cost weight for confirmed identity swap/collapse (default: --constraint-weight)')
    parser.add_argument('--swap-margin', type=float, default=.20, help='Minimum crossed-over-direct similarity margin for cost')
    parser.add_argument('--occlusion-iou', type=float, default=.55,
                        help='Skip 1-person count cost when GT dual target box IoU meets or exceeds this occlusion threshold')
    parser.add_argument('--max-cost-advantage-abs', type=float,
                        help='Optional symmetric clamp on post-cost advantages to prevent failing samples dominating PPO')
    parser.add_argument('--appearance-model', type=Path, help='Optional local frozen DINOv2 directory for per-person appearance reward')
    parser.add_argument('--appearance-weight', type=float, help='Default when --appearance-model is enabled: .08. Use 0 for scoring only')
    parser.add_argument('--appearance-device', default='cpu')
    parser.add_argument('--region-fm-weight', type=float, default=0.)
    parser.add_argument('--region-fm-manifest', type=Path, help='SHA-bound, vetted Source A SFT pairs for optional RegionFM')
    parser.add_argument('--region-fm-pairs-per-update', type=int, default=1,
                        help='Number of vetted RegionFM pairs averaged per RL update (micro-accumulated)')
    parser.add_argument('--region-fm-max-grad-ratio', type=float,
                        help='Optional upper bound on RegionFM/RL gradient norm ratio rho')
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--clip', type=float, default=.001)
    parser.add_argument('--beta', type=float, default=.001)
    parser.add_argument('--replay-epochs', type=int, default=2)
    parser.add_argument('--max-replay-kl', type=float,
                        help='Early-stop remaining replay epochs on a rollout batch when KL exceeds this ceiling')
    parser.add_argument('--max-replay-clip', type=float,
                        help='Early-stop remaining replay epochs on a rollout batch when clip fraction exceeds this ceiling')
    parser.add_argument('--kl-stop-patience', type=int,
                        help='Stop training with kl_instability after this many consecutive batches exceeding --max-replay-kl')
    parser.add_argument('--sampling-mode', choices=('uniform', 'stratified'), default='uniform',
                        help='Training pair sampling: uniform or geometry-difficulty stratified')
    parser.add_argument('--min-identity-coverage', type=float, default=0.)
    parser.add_argument('--min-binding-coverage', type=float, default=0.)
    parser.add_argument('--min-hands-coverage', type=float, default=0.)
    parser.add_argument('--min-background-coverage', type=float, default=0.)
    parser.add_argument('--min-contact-coverage', type=float, default=0.)
    parser.add_argument('--min-free-gib', type=float, default=0.,
                        help='Non-destructive disk budget: pause with a resumable checkpoint if free space drops below GiB')
    parser.add_argument('--parity-tolerance', type=float, default=1e-4)
    parser.add_argument('--validate-every', type=int, default=25)
    parser.add_argument('--save-every', type=int, default=5, help='Checkpoint cadence in optimizer updates')
    parser.add_argument('--stop-after-updates', type=int, help='Pause after this absolute update; keep the full --updates budget')
    parser.add_argument('--val-limit', type=int, help='Fixed sample cap for a bounded pilot')
    add_regression_arguments(parser)
    parser.add_argument('--keep-replay', action='store_true')
    args = parser.parse_args(argv)
    args.lr_explicit = args.lr is not None
    if args.lr is None:
        args.lr = 1e-5
    args.reward_profile_explicit = args.reward_profile is not None
    args.spatial_mode_explicit = '--spatial-mode' in (argv if argv is not None else sys.argv[1:])
    fixed_step = 14 if args.steps == DENOISING_STEPS else 3
    args.sde_indices = configure_sde(parser, args, steps=args.steps, default=(fixed_step,))
    args.sde_step = args.sde_indices[0]
    if (args.group_size < 2 or args.eval_steps < 1 or
            min(args.updates, args.groups_per_update, args.replay_epochs, args.validate_every, args.save_every, args.patience,
                args.region_fm_pairs_per_update) < 1 or
            (args.val_limit is not None and args.val_limit < 1) or
            (args.max_rollout_batches is not None and args.max_rollout_batches < 1) or
            (args.kl_stop_patience is not None and args.kl_stop_patience < 1)):
        parser.error('Positive budgets and one internal SDE step required')
    coverage_floors = (args.min_identity_coverage, args.min_binding_coverage, args.min_hands_coverage,
                       args.min_background_coverage, args.min_contact_coverage)
    if (not all(0 <= x <= 1 for x in (args.hands_drop, args.two_person_drop, args.occlusion_iou, *coverage_floors,
                                      *regression_limits(args).values(), *upper_regression_limits(args).values())) or
            not all(math.isfinite(x) for x in (args.lr, args.clip, args.beta, args.noise_level, args.parity_tolerance,
                                          args.std_floor, args.pose_drop, args.id_drop, args.background_drop, args.binding_drop,
                                          args.min_free_gib)) or
            min(args.lr, args.noise_level, args.parity_tolerance) <= 0 or not 0 < args.clip < 1 or
            min(args.beta, args.std_floor, args.pose_drop, args.id_drop, args.background_drop, args.binding_drop,
                args.min_free_gib) < 0 or
            (args.background_weight is not None and not 0 <= args.background_weight < 1)):
        parser.error('Invalid optimizer, SDE, variance or regression settings')
    configure_spatial(parser, args)
    if args.count_cost_weight is None:
        args.count_cost_weight = args.constraint_weight
    if args.swap_cost_weight is None:
        args.swap_cost_weight = args.constraint_weight
    has_cost = bool(args.count_cost_weight or args.swap_cost_weight)
    if (any(not math.isfinite(x) or x < 0 for x in (args.constraint_weight, args.count_cost_weight, args.swap_cost_weight))
            or not 0 < args.swap_margin <= 4
            or (args.max_cost_advantage_abs is not None and (not math.isfinite(args.max_cost_advantage_abs) or args.max_cost_advantage_abs <= 0))
            or has_cost and (args.pose_only or args.aggregation != 'gdpo-guarded')):
        parser.error('Confirmed cost is available only in non-pose-only Guarded-GDPO')
    if args.appearance_model is None and args.appearance_weight is not None:
        parser.error('--appearance-weight requires --appearance-model')
    if args.appearance_weight is None:
        args.appearance_weight = .08 if args.appearance_model is not None else 0.
    if not math.isfinite(args.appearance_weight) or not 0 <= args.appearance_weight < 1:
        parser.error('--appearance-weight must lie in [0, 1)')
    if (not math.isfinite(args.region_fm_weight) or args.region_fm_weight < 0
            or bool(args.region_fm_weight) != (args.region_fm_manifest is not None)
            or (args.region_fm_max_grad_ratio is not None and (not math.isfinite(args.region_fm_max_grad_ratio) or args.region_fm_max_grad_ratio <= 0))
            or (args.region_fm_max_grad_ratio is not None and not args.region_fm_weight)):
        parser.error('Supply a vetted manifest together with a positive RegionFM weight')
    if ((args.max_replay_kl is not None and (not math.isfinite(args.max_replay_kl) or args.max_replay_kl <= 0))
            or (args.max_replay_clip is not None and (not math.isfinite(args.max_replay_clip) or not 0 < args.max_replay_clip <= 1))
            or (args.kl_stop_patience is not None and args.max_replay_kl is None)):
        parser.error('Invalid replay KL or clipping stability guard')
    args.reward_profile = args.reward_profile or ('hands42' if args.spatial_model is not None else 'legacy')
    if args.pose_only and (args.spatial_model is not None or args.appearance_model is not None or args.reward_profile not in ('legacy', 'v911_dual')):
        parser.error('--pose-only cannot be combined with SpatialReward, Appearance or the hands42 profile')
    if args.reward_profile == 'v911_dual' and args.spatial_model is not None and not args.spatial_mode_explicit:
        args.spatial_mode = 'face-id-hand'
    if adaface_arguments(parser, args) and args.pose_only:
        parser.error('AdaFace training requires a non-pose-only run')
    if (args.action == 'resume') != (args.checkpoint is not None):
        parser.error('Supply --checkpoint with resume')
    if args.stop_after_updates is not None and (args.action not in ('train', 'resume') or
                                                not 0 < args.stop_after_updates < args.updates):
        parser.error('--stop-after-updates must precede the full optimizer budget')
    if args.action != 'check-data':
        if args.output is None or not args.output.resolve().is_relative_to('/data/shangguanrz'):
            parser.error('--output must be a new directory under /data/shangguanrz/')
        if args.output.exists():
            parser.error('--output already exists')
    return args


def _parse_reward_weights_arg(raw_arg):
    if not raw_arg:
        return None
    p = Path(raw_arg)
    text = p.read_text(encoding='utf8') if p.is_file() else raw_arg
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError('--reward-weights-json must decode to a JSON object')
    return {str(k): float(v) for k, v in parsed.items()}


def _parse_branch_lrs_arg(raw_arg):
    if not raw_arg:
        return None
    p = Path(raw_arg)
    if p.is_file():
        return {str(k): float(v) for k, v in json.loads(p.read_text(encoding='utf8')).items()}
    stripped = raw_arg.strip()
    if stripped.startswith('{'):
        return {str(k): float(v) for k, v in json.loads(stripped).items()}
    out = {}
    for item in stripped.split(','):
        item = item.strip()
        if not item:
            continue
        k, v = item.split('=', 1)
        out[k.strip()] = float(v.strip())
    return out


def _settings(args):
    from ..native_v62.training.config import LossSpec, TrainingConfig
    from ..native_v7.training import TrainingConfigV7
    from ..native_v7.losses import PaperLossConfig
    from ..native_v91.contracts import ControlConfigV91
    from ..native_v91.training.config import TrainingConfigV91

    raw = json.loads(args.config.read_text(encoding='utf8'))
    configs = {kind.expected_schema: kind for kind in (TrainingConfig, TrainingConfigV7, TrainingConfigV91)}
    schema = raw.get('schema', TrainingConfig.expected_schema)
    if schema not in configs:
        raise ValueError('RL requires a Native V6.2, V7, or V9.1 training configuration')
    config = configs[schema].from_dict(raw)
    routes = [r for r in config.stage.routes if args.route is None or r.name == args.route]
    if len(routes) != 1:
        raise ValueError('Select one Native route with --route')
    route = replace(routes[0], loss=LossSpec())
    rl_overrides = dict(paper_loss=PaperLossConfig(person_fm=0., contact_fm=0., identity_contrastive=0.),
                        preservation=None, preservation_index=None) if isinstance(config, TrainingConfigV7) else {}
    if isinstance(config, TrainingConfigV91):
        if getattr(args, 'antelope_dir', None) is not None:
            rl_overrides['antelope_dir'] = str(args.antelope_dir.resolve())
        if getattr(args, 'faceid_cache_dir', None) is not None:
            rl_overrides['faceid_cache_dir'] = str(args.faceid_cache_dir.resolve())
        if getattr(args, 'contact_hand_strength', None) is not None:
            rl_overrides['contact_hand_strength'] = float(args.contact_hand_strength)
        if getattr(args, 'faceid_strength', None) is not None:
            rl_overrides['faceid_strength'] = float(args.faceid_strength)
        if getattr(args, 'v91_control_json', None) is not None:
            raw_ctrl = json.loads(args.v91_control_json.read_text(encoding='utf8'))
            rl_overrides['control_config_v91'] = ControlConfigV91.from_dict(raw_ctrl.get('control_config_v91', raw_ctrl))
        elif getattr(args, 'v91_preset', None) is not None:
            rl_overrides['control_config_v91'] = ControlConfigV91.from_preset(args.v91_preset)
        if getattr(args, 'policy_profile', None) is not None:
            rl_overrides['policy_profile'] = args.policy_profile
        if getattr(args, 'diagnostics', False):
            rl_overrides['diagnostics'] = True
    config = replace(config, stage=replace(config.stage, routes=(route,)), evaluators=None, **rl_overrides)
    if args.action in ('train', 'resume') and config.experiment_mode != 'standard':
        raise ValueError('Online updates require held-out validation from disjoint videos/sequences')
    if config.initialization is None or not config.initialization.get('sha256'):
        raise ValueError('Pin the complete Native SFT initialization SHA256 in --config')
    if args.action != 'check-data' and any(not getattr(config, x) for x in ('cache_root', 'cache_identity', 'model_manifest')):
        raise ValueError('Rollout requires a prepared frozen Native condition cache and model manifest')
    return config, route


def _backend_for(config):
    from ..native_v62.training.backend import NativeBackend
    from ..native_v62.training.data import DataPlan
    from ..native_v7.training import DataPlanV7, NativeBackendV7, TrainingConfigV7
    from ..native_v91.training import DataPlanV91, NativeBackendV91, TrainingConfigV91

    if isinstance(config, TrainingConfigV91):
        return DataPlanV91, NativeBackendV91, 'native_full_v91'
    if isinstance(config, TrainingConfigV7):
        return DataPlanV7, NativeBackendV7, 'native_full_v7'
    return DataPlan, NativeBackend, 'native_full_v62'


def _background_records(path, records):
    from ..native_v62.training.io import read_json_ref

    if path is None:
        return None, {}
    index, ref = read_json_ref({'path': str(path.resolve())})
    entries = index.get('entries')
    if index.get('schema') != 'native_rl_background_index_v1' or not isinstance(entries, dict):
        raise ValueError('Invalid Native RL background index')
    keys = {(row['source_id'], row['pair_id']) for row in records}
    for source, pairs in entries.items():
        if not isinstance(pairs, dict) or any((source, pair) not in keys for pair in pairs):
            raise ValueError('Background index contains a pair outside the selected Native data')
    return ref, entries


def _mask_difficulty(sample):
    info = {}
    local = sample.get('local_condition_v4')
    if local is None:
        return info
    slots = local.person_valid[0].nonzero().flatten().tolist()
    masks = []
    for i in slots:
        key = 'human_mask' if i == 0 else 'human_mask_b'
        if key in sample:
            masks.append(sample[key].squeeze().bool().cpu().numpy())
    if masks:
        info['person_mask_areas'] = [int(mask.sum()) for mask in masks]
    if len(masks) == 2:
        inter = int((masks[0] & masks[1]).sum())
        union = int((masks[0] | masks[1]).sum())
        info['mask_iou'] = float(inter / union) if union > 0 else 0.
    if 'dual_depth' in sample:
        from ..native_v62.conditions import part_contact_permissions
        positive, _ = part_contact_permissions(sample['dual_depth'].part_contact[0])
        info['has_contact_labels'] = bool(positive.any())
    return info


def _targets(bank, data, records, background_entries):
    from .background import regional_mask_failure
    from .rewards import UnscorableTarget

    targets, skipped, provenance = {}, [], {}
    for info in records:
        key = (info['source_id'], info['index'])
        condition = data.conditions[key][1]
        sample = data.sample(*key)
        meta = sample['local_condition_v4'].metadata[0]
        source_bank = sample.get('source_bank_v5')
        bank_shas = [src.rgb_sha256 for src in source_bank.sources] if source_bank is not None else []
        provenance[key] = {
            **{name: meta[name] for name in ('driver_rgb_sha256', 'driver_record_sha256',
                                             'target_canvas_id', 'target_person_ids', 'source_person_ids')},
            **({'source_rgb_sha256': meta['source_rgb_sha256']} if meta.get('source_rgb_sha256') else {}),
            **({'source_bank_rgb_sha256s': bank_shas} if bank_shas else {}),
        }
        try:
            entry = background_entries.get(info['source_id'], {}).get(info['pair_id'])
            regions = data.regional.get(info['source_id'], {}).get('entries', {})
            mask_failure = regional_mask_failure(regions, f"{meta['source_rgb_sha256']}:{meta['source_canvas_id']}",
                                                  f"{meta['driver_rgb_sha256']}:{meta['target_canvas_id']}")
            targets[key] = bank.target(sample, condition, entry, background_failure=mask_failure)
        except UnscorableTarget as exc:
            skipped.append({'source': info['source_id'], 'role': info.get('role'), 'pair_id': info['pair_id'],
                            'reason': str(exc), **_mask_difficulty(sample)})
    return targets, skipped, provenance


def _skipped_summary(skipped, total_by_role):
    by_role = Counter(row.get('role') or 'unknown' for row in skipped)
    by_reason = Counter(row.get('reason') or 'unknown' for row in skipped)
    occluded = sum((row.get('mask_iou') or 0.) >= .25 for row in skipped)
    contact = sum(bool(row.get('has_contact_labels')) for row in skipped)
    total = sum(total_by_role.values())
    return {
        'total_skipped': len(skipped),
        'total_candidates': total,
        'skip_rate': (len(skipped) / total) if total else 0.,
        'by_role': {role: {'skipped': by_role.get(role, 0), 'total': count,
                           'rate': (by_role.get(role, 0) / count) if count else 0.}
                    for role, count in total_by_role.items()},
        'by_reason': dict(by_reason),
        'occluded_skipped': occluded,
        'contact_labeled_skipped': contact,
    }


def _target_stratum(target):
    if getattr(target, 'contacts', ()):
        return 'contact_or_hand_close'
    prox = getattr(target, 'target_hand_proximity', None)
    if prox is not None and prox <= .10:
        return 'contact_or_hand_close'
    iou = getattr(target, 'target_box_iou', None)
    if iou is not None and iou >= .25:
        return 'occluded'
    return 'standard'


def _select_batch_keys(train_keys, targets, selector, count, mode):
    if mode == 'uniform' or count >= len(train_keys):
        return selector.sample(train_keys, count)
    buckets = {}
    for key in train_keys:
        stratum = _target_stratum(targets[key][0])
        buckets.setdefault(stratum, []).append(key)
    if len(buckets) <= 1:
        return selector.sample(train_keys, count)
    order = sorted(buckets)
    selector.shuffle(order)
    pools = {name: list(buckets[name]) for name in order}
    for pool in pools.values():
        selector.shuffle(pool)
    chosen = []
    while len(chosen) < count:
        progressed = False
        for name in order:
            if pools[name] and len(chosen) < count:
                chosen.append(pools[name].pop())
                progressed = True
        if not progressed:
            break
    return chosen


def _eligibility_coverage(targets, keys, scene, *, has_spatial, has_appearance):
    if not keys:
        return {}
    n = len(keys)
    counts = Counter()
    for key in keys:
        target = targets[key][0]
        counts['pose'] += 1
        identities = getattr(target, 'identities', ())
        id_valid = sum(x is not None for x in identities)
        if id_valid > 0:
            counts['identity'] += 1
        if scene == 'dual' and id_valid == 2:
            counts['binding'] += 1
        if getattr(target, 'background', None) is not None:
            counts['background'] += 1
        if getattr(target, 'contacts', ()):
            counts['contact'] += 1
        poses = getattr(target, 'poses', ())
        has_hands = False
        for pose in poses:
            if getattr(pose, 'wholebody', None) is not None and getattr(pose, 'wholebody_valid', None) is not None:
                wv = pose.wholebody_valid
                if int(wv[92:113].sum()) >= 8 or int(wv[113:134].sum()) >= 8:
                    has_hands = True
                    break
        if has_hands:
            counts['hands'] += 1
        if has_appearance and any(x is not None for x in getattr(target, 'appearance', ())):
            counts['appearance'] += 1
        if has_spatial and getattr(target, 'spatial', None) is not None:
            plan = getattr(target.spatial, 'region_plan', None) or {}
            rois = plan.get('target_rois', {})
            if any(k.endswith(':face') for k in rois):
                counts['spatial_face'] += 1
            if any(k.endswith('_hand') for k in rois):
                counts['spatial_hand'] += 1
            if '0_1:interaction' in rois:
                counts['spatial_interaction'] += 1
    fields = ['pose', 'hands', 'identity', 'background']
    if scene == 'dual':
        fields.extend(('binding', 'contact'))
    if has_appearance:
        fields.append('appearance')
    if has_spatial:
        fields.extend(('spatial_face', 'spatial_hand', 'spatial_interaction'))
    return {name: {'eligible': counts[name], 'total': n, 'rate': counts[name] / n} for name in fields}


def _cross_split_audit(targets, train_rows, val_rows, provenance, *, strict_rgb):
    import numpy as np

    def rgb_set(rows):
        out = set()
        for row in rows:
            info = provenance.get((row['source_id'], row['index']), {})
            for field in ('driver_rgb_sha256', 'source_rgb_sha256'):
                if info.get(field):
                    out.add(info[field])
            out.update(info.get('source_bank_rgb_sha256s', ()))
        return out

    train_rgb, val_rgb = rgb_set(train_rows), rgb_set(val_rows)
    overlap = sorted(train_rgb & val_rgb)
    if strict_rgb and overlap:
        raise ValueError('Source/Target RGB leakage between rollout and evaluation')

    def face_embeddings(rows):
        vectors = []
        for row in rows:
            entry = targets.get((row['source_id'], row['index']))
            if entry is None:
                continue
            for emb in getattr(entry[0], 'identities', ()):
                if emb is None or isinstance(emb, bool):
                    continue
                arr = np.asarray(emb, dtype=np.float32)
                if arr.ndim == 1 and arr.size > 1 and np.isfinite(arr).all():
                    vectors.append(arr)
        return vectors

    train_faces, val_faces = face_embeddings(train_rows), face_embeddings(val_rows)
    audit = {'rgb_overlap_count': len(overlap), 'checked_train_faces': len(train_faces),
             'checked_val_faces': len(val_faces), 'max_val_to_train_face_cosine': None,
             'val_faces_above_070': 0}
    if train_faces and val_faces:
        t_mat = np.stack(train_faces)
        v_mat = np.stack(val_faces)
        sims = v_mat @ t_mat.T
        per_val_max = sims.max(axis=1)
        audit['max_val_to_train_face_cosine'] = float(per_val_max.max())
        audit['val_faces_above_070'] = int((per_val_max >= .70).sum())
    return audit


def _generator(backend, route, key, args):
    from .backend_protocol import NativeRLBackendProtocol
    from ..native_v62.training.data import route_options
    from .runner import NativeRollout

    if isinstance(backend, NativeRLBackendProtocol):
        condition = backend.prepare_condition(*key, route)
        return NativeRollout(backend, condition, steps=args.steps, sde_step=args.sde_step, noise_level=args.noise_level)
    sample, batch, pair = backend.pair(*key)
    options, base = route_options(route, sample['native_scene_kind'])
    rollout = NativeRollout(backend, batch, pair, route, options, base,
                            steps=args.steps, sde_step=args.sde_step, noise_level=args.noise_level)
    return rollout


def _summarize(rows):
    rewards = [row['reward'] for row in rows]
    metrics = {name: sum(item[name] for item in rewards if name in item) / sum(name in item for item in rewards)
               for name in sorted(set().union(*rewards))}
    metrics['pck_002'] = sum(r['pck_002'] for r in rows) / len(rows)
    metrics['contact_applicable_rate'] = sum('contact' in r for r in rewards) / len(rows)
    contact_status = Counter(row['contact_status'] for row in rows if 'contact_status' in row)
    if contact_status:
        metrics['contact_status_counts'] = dict(contact_status)
    eligible_people = sum(r['id_eligible'] for r in rows)
    if eligible_people:
        metrics['id_missing_rate'] = sum(r['id_missing'] for r in rows) / eligible_people
    swaps = [r['id_swap'] for r in rows if r.get('id_swap') is not None]
    if swaps:
        metrics['id_swap_rate'] = sum(swaps) / len(swaps)
    collapses = [r['identity_collapse'] for r in rows if r.get('identity_collapse') is not None]
    if collapses:
        metrics['identity_collapse_rate'] = sum(collapses) / len(collapses)
    app_swaps = [r['appearance_swap'] for r in rows if r.get('appearance_swap') is not None]
    if app_swaps:
        metrics['appearance_swap_rate'] = sum(app_swaps) / len(app_swaps)
    for key in ('two_person_detected', 'person_count_error', 'person0_hand_pck_002', 'person1_hand_pck_002',
                'worst_person_pose', 'worst_person_identity', 'worst_person_hands', 'worst_person_binding',
                'worst_person_appearance', 'hands_placement', 'hands_gesture',
                'source_background_l1', 'source_background_mse'):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            metrics['two_person_detection_rate' if key == 'two_person_detected' else key] = sum(values) / len(values)
    for field in ('person_face_scores', 'person_hand_anatomy'):
        scores = [min(row['spatial'][field].values()) for row in rows if row.get('spatial', {}).get(field)]
        if scores:
            metrics['worst_' + field] = sum(scores) / len(scores)
    regions = [region for row in rows for region in row.get('spatial', {}).get('regions', {}).values()]
    assessed = [region for region in regions if any(region.get(stream, {}).get('assessable')
                                                    for stream in ('sc', 'pq', 'context_pq'))]
    if regions:
        metrics['spatial_assessed_regions'] = len(assessed)
        metrics['spatial_eligible_regions'] = len(regions)
    if assessed:
        metrics['spatial_severe_rate'] = sum(any(region.get(stream, {}).get('severity') == 'severe'
                                                 for stream in ('sc', 'pq', 'context_pq')) for region in assessed) / len(assessed)
    parse_retries = sum(row.get('spatial', {}).get('parse_retries', 0) for row in rows)
    if parse_retries:
        metrics['spatial_parse_retries'] = parse_retries
    structure = [row['spatial']['structure'] for row in rows if row.get('spatial', {}).get('structure', {}).get('assessable')]
    if structure:
        metrics['structure_severe_rate'] = sum(item['severity'] == 'severe' for item in structure) / len(structure)
    contacts = [row for row in rows if row.get('contact_status') == 'eligible_2d_proxy']
    if contacts:
        metrics['contact_labeled_subset'] = {'samples': len(contacts), 'contact_proxy': sum(
            row['reward']['contact'] for row in contacts) / len(contacts)}
    metrics['background_applicable_rate'] = sum('background' in r for r in rewards) / len(rows)
    if any('occlusion_consistency' in row for row in rows):
        metrics['occlusion_consistency'] = None
    return metrics


def _evaluate(backend, data, route, bank, targets, keys, args, directory):
    from ..native_v62.training.io import file_sha

    directory.mkdir()
    rows = []
    eval_args = argparse.Namespace(**{**vars(args), 'steps': args.eval_steps})
    reward_interaction = getattr(args, 'spatial_interaction_reward', False) or (
        getattr(backend, 'runtime', None) is not None and getattr(backend.runtime, 'control_config', None) is None
    )
    for i, key in enumerate(keys):
        rollout = _generator(backend, route, key, eval_args)
        condition, _ = data.conditions[key]
        if condition['sha256'] != rollout.pair['condition_sha256']:
            raise ValueError('ODE image is not bound to the validation condition')
        seed = backend.config.generation_seed + i
        image, _ = rollout.generate(seed)
        path = directory / f'{i:04d}.png'
        image.save(path)
        reward, detail = bank.score(*targets[key], image)
        asset = {'path': str(path.resolve()), 'sha256': file_sha(path)}
        row = {'source': key[0], 'pair_id': data.datasets[key[0]].rows[key[1]]['pair_id'],
               'seed': seed, 'steps': args.eval_steps, 'image': asset, 'condition': condition, 'reward': reward, **detail}
        _add_spatial(bank, targets[key][0], [asset], [row], directory, key, reward_interaction=reward_interaction)
        rows.append(row)
    return _summarize(rows), rows


def _score(metrics, weights):
    return sum(w * metrics[k] for k, w in weights.items() if k in metrics) / sum(w for k, w in weights.items() if k in metrics)


def _add_spatial(bank, target, paths, candidates, directory, key, *, reward_interaction=True):
    spatial = getattr(bank, 'spatial', None)
    if spatial is None:
        return
    from ..native_v62.training.io import file_sha, write_json
    from .spatial_reward import visual_components

    try:
        files = []
        for path, candidate in zip(paths, candidates, strict=True):
            if 'spatial_rois' in candidate:
                asset = path if isinstance(path, dict) else {'path': str(path.resolve()), 'sha256': file_sha(path)}
                candidate['image'] = asset
                entry = {**asset, 'spatial_rois': candidate['spatial_rois']}
                if 'spatial_hand_context_rois' in candidate:
                    entry['spatial_hand_context_rois'] = candidate['spatial_hand_context_rois']
                files.append(entry)
            else:
                files.append(path)
        rows = spatial.score_group(target.spatial, files)
        interaction = getattr(spatial, 'interaction_crop', False)
        for candidate, result in zip(candidates, rows, strict=True):
            candidate['reward'].update(visual_components(result, interaction_crop=interaction,
                                                         reward_interaction=reward_interaction))
            candidate['spatial'] = {**result, 'prompt_sha256': target.spatial.prompt_sha256}
    except Exception as exc:
        write_json(directory / 'evaluation-failed.json', {'status': 'evaluator_error', 'evaluator': 'spatialreward',
                   'source': key[0], 'index': key[1], 'message': str(exc)})
        raise


def _regressions(metrics, baseline, args):
    return regressions(metrics, baseline, regression_limits(args), upper_limits=upper_regression_limits(args))


class _CombinedV91Observer:
    def __init__(self, v9_obs, fid_obs):
        self.v9_obs = v9_obs
        self.fid_obs = fid_obs

    def capture(self):
        from ..native_v91.training.backend import _combined_diagnostics
        return _combined_diagnostics(self.v9_obs, self.fid_obs)

    def report(self):
        return {
            'v9_diagnostics': self.v9_obs.report(),
            'faceid_diagnostics': self.fid_obs.report(),
        }


def _collect_batch(backend, data, route, bank, targets, keys, args, selector, weights, directory):
    import torch
    from ...native_faceid.diagnostics import FaceIDDiagnostics
    from ..native_v62.observation import DiagnosticsV62
    from ..native_v62.training.io import write_json
    from ..native_v9.diagnostics import DiagnosticsV9
    from .backend_protocol import NativeRLBackendProtocol
    from .objective import advantages, apply_absolute_costs
    from .spatial_reward import spatial_floors

    is_v91 = isinstance(backend, NativeRLBackendProtocol)
    reward_interaction = getattr(args, 'spatial_interaction_reward', False) or (not is_v91)
    started = time.monotonic()
    reward_seconds = 0.
    replay_groups, reward_groups, details, native_stats = [], [], [], []
    for i, key in enumerate(keys):
        rollout = _generator(backend, route, key, args)
        replay, scores, candidates, paths = [], [], [], []
        for j in range(args.group_size):
            seed = selector.randrange(2**63)
            if backend.config.diagnostics and j == 0:
                observer = _CombinedV91Observer(DiagnosticsV9(), FaceIDDiagnostics()) if is_v91 else DiagnosticsV62()
            else:
                observer = None
            report = {} if observer is not None else None
            image, row = rollout.generate(seed, stochastic=True, observer=observer, report=report)
            if observer is not None:
                native_stats.append({'group': i, 'native': observer.report(), 'sampling': report})
            path = directory / f'{i:02d}-{j:02d}.png'
            image.save(path)
            paths.append(path)
            reward_started = time.monotonic()
            try:
                reward, detail = bank.score(*targets[key], image)
            except Exception as exc:
                write_json(directory / 'evaluation-failed.json', {'status': 'evaluator_error',
                           'source': key[0], 'index': key[1], 'seed': seed, 'message': str(exc)})
                raise
            reward_seconds += time.monotonic() - reward_started
            replay.append(row)
            scores.append(reward)
            candidates.append({'seed': seed, 'old_log_prob': float(row.old_log_prob), 'sigma': row.sigma,
                               'next_sigma': row.next_sigma, 'reward': reward, **detail})
        reward_started = time.monotonic()
        _add_spatial(bank, targets[key][0], paths, candidates, directory, key, reward_interaction=reward_interaction)
        reward_seconds += time.monotonic() - reward_started
        if any(score.keys() != scores[0].keys() for score in scores):
            raise ValueError('Reward eligibility changed within a Native Rollout group')
        replay_groups.append((replay, rollout.predict))
        reward_groups.append({name: [score[name] for score in scores] for name in scores[0]})
        detail = {'source': key[0], 'pair_id': data.datasets[key[0]].rows[key[1]]['pair_id'],
                  'condition_sha256': rollout.pair['condition_sha256'], 'candidates': candidates}
        if getattr(bank, 'spatial', None) is not None:
            detail.update(condition=data.conditions[key][0], spatial_target=targets[key][0].spatial.record())
        details.append(detail)
    diagnostics = {}
    interaction_crop = getattr(args, 'spatial_interaction_crop', False)
    adv, stats = advantages(reward_groups, weights, mode=args.aggregation, std_floor=args.std_floor,
                            std_floors=spatial_floors(args.spatial_std_floor, interaction_crop=interaction_crop,
                                                      reward_interaction=reward_interaction),
                            diagnostics=diagnostics)
    count_weight = getattr(args, 'count_cost_weight', args.constraint_weight)
    swap_weight = getattr(args, 'swap_cost_weight', args.constraint_weight)
    cost_diagnostics = None
    if count_weight or swap_weight:
        occlusion_iou = getattr(args, 'occlusion_iou', .55)
        max_cost_abs = getattr(args, 'max_cost_advantage_abs', None)
        count_costs, swap_costs, collapse_costs = [], [], []
        for detail in details:
            g_count, g_swap, g_collapse = [], [], []
            for candidate in detail['candidates']:
                reasons, suppressed = [], []
                c_val = s_val = col_val = 0.
                if candidate.get('person_count_error'):
                    confident = candidate.get('confident_detections', candidate.get('detections'))
                    target_iou = candidate.get('target_box_iou')
                    min_joints = candidate.get('target_min_visible_joints', 17)
                    if confident is None or confident == 0 or confident > 2:
                        c_val = 1.
                    elif confident == 1 and (target_iou is None or target_iou < occlusion_iou) and min_joints >= 6:
                        c_val = 1.
                    else:
                        suppressed.append('person_count_occluded_or_spurious')
                    if c_val:
                        reasons.append('person_count')
                margin = candidate.get('identity_swap_margin')
                gains = candidate.get('identity_cross_gains')
                cross = candidate.get('identity_cross_cosines')
                source_sim = candidate.get('source_identity_similarity')
                distinct = source_sim is None or source_sim < .7
                if distinct and margin is not None and gains is not None and margin <= -args.swap_margin and min(gains) > 0:
                    s_val = 1.
                    reasons.append('identity_swap')
                elif distinct and gains is not None and cross is not None:
                    peak = max(range(len(gains)), key=lambda idx: gains[idx])
                    if gains[peak] >= args.swap_margin and cross[peak] >= .35:
                        col_val = 1.
                        reasons.append('identity_collapse')
                candidate['confirmed_cost'] = reasons
                if suppressed:
                    candidate['cost_suppressed'] = suppressed
                g_count.append(c_val)
                g_swap.append(s_val)
                g_collapse.append(col_val)
            count_costs.append(g_count)
            swap_costs.append(g_swap)
            collapse_costs.append(g_collapse)
        cost_diagnostics = {}
        adv = apply_absolute_costs(
            adv,
            {'person_count': count_costs, 'identity_swap': swap_costs, 'identity_collapse': collapse_costs},
            {'person_count': count_weight, 'identity_swap': swap_weight, 'identity_collapse': swap_weight},
            max_abs=max_cost_abs,
            diagnostics=cost_diagnostics,
        )
    groups = [(rows, a, predict) for (rows, predict), a in zip(replay_groups, adv)]
    if args.keep_replay:
        torch.save([[{k: v.cpu() if torch.is_tensor(v) else v for k, v in vars(row).items()}
                     for row in rows] for rows, _, _ in groups], directory / 'replay.pt')
    event = {'groups': details, 'advantage_stats': stats, 'advantages': adv.tolist(), 'reward_diagnostics': diagnostics,
             **({'cost_diagnostics': cost_diagnostics} if cost_diagnostics is not None else {}),
             'sde_step': args.sde_step,
             'reward_summary': _summarize([c for g in details for c in g['candidates']]),
             'rollout_seconds': time.monotonic() - started - reward_seconds, 'reward_seconds': reward_seconds,
             'native_diagnostics': native_stats}
    return groups, adv, event


def _pending_batch(keys, conditions, groups, means, cursor, epochs):
    return {'cursor': cursor, 'epochs': epochs, 'groups': [
        {'key': key, 'condition': condition, 'rows': [vars(row) for row in rows],
         'advantage': advantage, 'means': [means[id(row)] for row in rows]}
        for key, condition, (rows, advantage, _) in zip(keys, conditions, groups)]}


def _rebind_pending(pending, backend, route, args):
    import torch
    from .runner import Replay

    keys, conditions, groups, means = [], [], [], {}
    for saved in pending['groups']:
        key = tuple(saved['key'])
        rollout = _generator(backend, route, key, args)
        if rollout.pair['condition_sha256'] != saved['condition']:
            raise ValueError('Resumed Replay condition differs')
        rows = [Replay(**{k: v.to(backend.device) if torch.is_tensor(v) else v for k, v in row.items()})
                for row in saved['rows']]
        if len(rows) != len(saved['means']) or len(rows) != len(saved['advantage']):
            raise ValueError('Incomplete pending Native Replay')
        means.update({id(row): mean.to(backend.device) for row, mean in zip(rows, saved['means'])})
        groups.append((rows, saved['advantage'], rollout.predict))
        keys.append(key)
        conditions.append(saved['condition'])
    return keys, conditions, groups, means


def main(argv=None):
    args = _arguments(argv)
    with ExitStack() as resources:
        _run(args, resources)


def _run(args, resources):
    import numpy as np
    import torch
    from src.evaluation.sdpose import SDPOSE_PYTHON
    from ..native_v62.training.checkpointing import environment, load_committed
    from ..native_v62.training.data import route_options
    from ..native_v62.training.io import file_sha, verify, write_json
    from .checkpointing import load_checkpoint, restore_checkpoint, save_checkpoint
    from .policy_profiles import snapshot_frozen_parameters
    from .pose_worker import SDPoseWorker
    from .spatial_reward import FACE_ID_HAND_MODE
    from .spatial_worker import SpatialWorker
    from .background import BACKGROUND_METRIC, BACKGROUND_SCALE
    from .rewards import ImageRewardBank, evaluator_assets
    from .regularization import bind_region_fm, region_fm_batch_keys, region_fm_pair_loss
    from .runner import FrozenReference, RunCounters, audit_replay, fixed_reference_means, rollout_sde_step, update_policy
    from ..region_rewards import HAND_REWARD
    from ..native_v91.training import git_commit_hash, load_v91_sft_checkpoint

    config, route = _settings(args)
    training = args.action in ('train', 'resume')
    args.pose_python = (args.pose_python or Path(SDPOSE_PYTHON)).absolute()
    resumed, resume_ref = (load_checkpoint({'path': str(args.checkpoint.resolve()), 'sha256': None})
                           if args.action == 'resume' else (None, None))
    data_type, backend_type, architecture = _backend_for(config)
    scene = 'single' if config.qwen_condition_profile == 'single_2ref' else 'dual'
    if architecture == 'native_full_v91':
        if not getattr(args, 'reward_profile_explicit', False) and not args.pose_only:
            args.reward_profile = 'v911_dual' if scene == 'dual' else 'hands42'
        if args.spatial_model is not None and not getattr(args, 'spatial_mode_explicit', False):
            args.spatial_mode = FACE_ID_HAND_MODE

    data = data_type(config)
    train_rows = [r for r in data.records if r['eligible'] and r['role'] == 'train']
    val_rows = [r for r in data.records if r['eligible'] and r['role'] == 'validation']
    if not training and config.experiment_mode == 'fixed_pair_overfit':
        val_rows = [r for r in data.records if r['eligible'] and r['role'] == 'observation']
    if not train_rows or not val_rows:
        raise ValueError('Native RL requires eligible training and evaluation conditions')
    has_dual_cost = bool(getattr(args, 'count_cost_weight', args.constraint_weight)
                         or getattr(args, 'swap_cost_weight', args.constraint_weight))
    if scene != 'dual' and (has_dual_cost or args.reward_profile in ('dual-unlabeled', 'v911_dual')
                            or getattr(args, 'spatial_interaction_crop', False)):
        raise ValueError('Dual constraints, interaction crop and dual rewards require a dual condition profile')
    fm_keys, fm_ref = [], None
    if args.region_fm_manifest is not None:
        if architecture not in ('native_full_v7', 'native_full_v91') or config.experiment_mode != 'standard':
            raise ValueError('RegionFM is an experimental Native V7/V9.1 standard-training option')
        fm_keys, fm_ref = bind_region_fm(args.region_fm_manifest, data, train_rows)
    if architecture == 'native_full_v91':
        eff_profile = getattr(args, 'policy_profile', None) or getattr(config, 'policy_profile', 'joint-heads')
        require_sft = bool(
            training and not getattr(args, 'allow_init_sft', False)
            and eff_profile not in ('geometry-only', 'hand-only')
        )
        saved, initialization, lineage = load_v91_sft_checkpoint(
            config.initialization, config_schema=config.schema, require_sft_trained=require_sft,
        )
    else:
        if training:
            saved, initialization, _ = load_committed(config.initialization, schema=config.schema)
        else:
            initialization = verify(config.initialization)
            saved = torch.load(initialization['path'], map_location='cpu', weights_only=True, mmap=True)
        if saved.get('architecture') != architecture or 'native_rl_state' in saved:
            raise ValueError(f'The KL reference must be an original {architecture} SFT checkpoint')
        state = saved.get('training_state', {})
        stage = state.get('config', {}).get('stage', {})
        lineage = {'stage': stage.get('stage_id'), 'stage_updates': state.get('stage_update'),
                   'global_updates': state.get('global_update'), 'parent': state.get('parent'), 'stage_origin': state.get('stage_origin')}
        if training and not state.get('stage_update', 0):
            raise ValueError('The committed SFT stage must have successful updates')
    _emit({'architecture': architecture, 'initialization': initialization, 'lineage': lineage}, stream=sys.stderr)
    evaluator_hashes = {str(path): file_sha(path) for path in evaluator_assets(args.models)}
    training_identity = None
    if args.adaface_model is not None:
        from src.evaluation.native_kprpe import KPRPEIdentityMetric, recognition_assets

        evaluator_hashes.update({str(path): file_sha(path) for path in
                                 recognition_assets(args.adaface_model, args.adaface_rpe_extension)})
        training_identity = KPRPEIdentityMetric(args.models, args.adaface_model, args.adaface_rpe_extension)
    appearance_metric = None
    if getattr(args, 'appearance_model', None) is not None:
        from .appearance import DINOv2AppearanceMetric, appearance_assets

        evaluator_hashes.update({str(path): file_sha(path) for path in appearance_assets(args.appearance_model)})
        appearance_metric = DINOv2AppearanceMetric(args.appearance_model, device=args.appearance_device)
    spatial = None
    if args.spatial_model is not None:
        spatial = resources.enter_context(SpatialWorker.from_args(args))
    worker = resources.enter_context(SDPoseWorker(args.pose_python, device=args.pose_device))
    bank_extra = {'appearance': appearance_metric} if appearance_metric is not None else {}
    val_bank = ImageRewardBank(args.models, pose=worker, spatial=spatial, **bank_extra)
    bank = (ImageRewardBank(args.models, pose=worker, spatial=spatial, identity=training_identity, **bank_extra)
            if training_identity is not None else val_bank)
    background_ref, background_entries = _background_records(args.background_index, train_rows + val_rows)
    targets, skipped, provenance = _targets(bank, data, train_rows + (val_rows if bank is val_bank else []), background_entries)
    if bank is not val_bank:
        val_targets, val_skipped, val_provenance = _targets(val_bank, data, val_rows, background_entries)
        targets.update(val_targets)
        skipped.extend(val_skipped)
        provenance.update(val_provenance)
    split_audit = _cross_split_audit(targets, train_rows, val_rows, provenance,
                                     strict_rgb=(config.experiment_mode == 'standard'))
    train_keys = [(r['source_id'], r['index']) for r in train_rows if (r['source_id'], r['index']) in targets]
    val_keys = [(r['source_id'], r['index']) for r in val_rows if (r['source_id'], r['index']) in targets][:args.val_limit]
    if len(train_keys) < args.groups_per_update or not val_keys:
        raise ValueError(f'Insufficient scorable Native tasks ({len(train_keys)} train, {len(val_keys)} eval): {skipped[:6]}')
    train_coverage = _eligibility_coverage(targets, train_keys, scene, has_spatial=(spatial is not None),
                                           has_appearance=(appearance_metric is not None))
    val_coverage = _eligibility_coverage(targets, val_keys, scene, has_spatial=(spatial is not None),
                                         has_appearance=(appearance_metric is not None))
    for reward_name, floor_attr in (('identity', 'min_identity_coverage'), ('binding', 'min_binding_coverage'),
                                    ('hands', 'min_hands_coverage'), ('background', 'min_background_coverage'),
                                    ('contact', 'min_contact_coverage')):
        floor = getattr(args, floor_attr, 0.)
        if floor > 0:
            observed = train_coverage.get(reward_name, {}).get('rate', 0.)
            if observed < floor:
                raise ValueError(f'Train {reward_name} eligibility coverage {observed:.3f} is below required {floor:.3f}')
    stratum_counts = Counter(_target_stratum(targets[k][0]) for k in train_keys)
    skipped_summary = _skipped_summary(skipped, {'train': len(train_rows), 'validation': len(val_rows)})
    interaction_crop = getattr(args, 'spatial_interaction_crop', False)
    reward_interaction = getattr(args, 'spatial_interaction_reward', False) or (architecture != 'native_full_v91')
    appearance_weight = getattr(args, 'appearance_weight', 0.)
    custom_weights = _parse_reward_weights_arg(getattr(args, 'reward_weights_json', None))
    contact_weight = getattr(args, 'contact_weight', None)
    person_count_rw = getattr(args, 'person_count_reward_weight', None)
    selection_weights = _reward_weights(scene, pose_only=args.pose_only, background_weight=args.background_weight,
                                        profile=args.reward_profile, appearance_weight=appearance_weight,
                                        custom_weights=custom_weights, contact_weight=contact_weight,
                                        person_count_weight=person_count_rw)
    weights = _reward_weights(scene, pose_only=args.pose_only, background_weight=args.background_weight,
                              profile=args.reward_profile, spatial_weight=args.spatial_weight,
                              appearance_weight=appearance_weight,
                              interaction_crop=(interaction_crop and reward_interaction),
                              custom_weights=custom_weights, contact_weight=contact_weight,
                              person_count_weight=person_count_rw)
    metadata = {'architecture': architecture, 'initialization': initialization, 'sft_lineage': lineage,
                'pose_backend': 'sdpose', 'pose_worker': worker.identity,
                'identity_backends': {'rollout': 'adaface_kprpe' if training_identity is not None else 'glintr100',
                                      'evaluation': 'glintr100'},
                'appearance_backend': {'model': str(args.appearance_model.resolve()), 'weight': appearance_weight}
                if getattr(args, 'appearance_model', None) is not None else None,
                'data_signature': data.signature, 'evaluator_sha256': evaluator_hashes, 'background_index': background_ref,
                'background_metric': BACKGROUND_METRIC, 'background_scale': BACKGROUND_SCALE,
                'hand_reward': HAND_REWARD,
                'spatial_worker': spatial.identity if spatial else None,
                'region_fm': {'manifest': fm_ref, 'eligible_pairs': len(fm_keys), 'weight': args.region_fm_weight,
                              'pairs_per_update': getattr(args, 'region_fm_pairs_per_update', 1),
                              'max_grad_ratio': getattr(args, 'region_fm_max_grad_ratio', None)},
                'test_tasks': sum(r['role'] == 'test' and r['eligible'] for r in data.records),
                'scene': scene, 'weights': weights, 'selection_weights': selection_weights,
                'train_tasks': len(train_keys), 'eval_tasks': len(val_keys),
                'eligibility_coverage': {'train': train_coverage, 'validation': val_coverage},
                'train_strata': dict(stratum_counts), 'cross_split_audit': split_audit,
                'skipped_summary': skipped_summary,
                'evaluation_kind': config.experiment_mode, 'skipped_targets': skipped,
                'route': getattr(route, 'name', None) or f'profile:{getattr(args, "policy_profile", None) or getattr(config, "policy_profile", "joint-heads")}',
                'eligible': [{'source': k[0], 'index': k[1], 'id_people': sum(x is not None for x in targets[k][0].identities),
                              'contacts': len(targets[k][0].contacts), 'background': targets[k][0].background_status,
                              'stratum': _target_stratum(targets[k][0]),
                              **({'contact_status': getattr(targets[k][0], 'contact_status', 'no_contact_evidence'),
                                  'contact_label_count': getattr(targets[k][0], 'contact_label_count', 0)} if scene == 'dual' else {}),
                              **({'spatial': targets[k][0].spatial.record()} if spatial else {}),
                              **provenance[k]} for k in train_keys + val_keys]}
    if args.action == 'check-data':
        _emit(metadata, ensure_ascii=False)
        return

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    _emit({'phase': 'load_policy', 'output': str(output), 'train': len(train_keys), 'eval': len(val_keys)})
    backend = backend_type(config, data, saved=saved, purpose='grad' if args.action == 'preflight' else 'train')
    del saved
    backend.runtime.eval()
    backend.pipe.transformer.eval()
    options, base = route_options(route, scene)
    profile_spec = None
    if architecture == 'native_full_v91':
        policy_profile = getattr(args, 'policy_profile', None) or getattr(config, 'policy_profile', 'joint-heads')
        branch_lrs = _parse_branch_lrs_arg(getattr(args, 'branch_lrs', None))
        lr_override = args.lr if getattr(args, 'lr_explicit', False) else None
        interaction_eligible = bool(scene == 'dual' and options.interaction and options.interaction_strength > 0 and base.interaction)
        profile_spec, active_names, active, frozen, optimizer = backend.configure_trainable_parameters(
            policy_profile,
            scene=scene,
            training=training,
            interaction_eligible=interaction_eligible,
            train_semantic_gate=getattr(args, 'train_semantic_gate', False),
            train_hand_gate=getattr(args, 'train_hand_gate', False),
            branch_lrs=branch_lrs,
            lr_override=lr_override,
        )
        parameter_summary = backend.catalog.branch_summary()
    else:
        groups = set()
        if options.body_strength > 0:
            groups.add('native_body')
        if route.poselink_strength > 0:
            groups.add('poselink_heads')
        if scene == 'dual' and options.interaction and options.interaction_strength > 0 and base.interaction:
            groups.add('interaction_heads')
        active_names = {row.name for row in backend.catalog.rows if row.role == 'head' and row.runtime_group in groups}
        if not active_names:
            raise ValueError('Native parameter catalog has no eligible heads')
        active = []
        for name, p in backend.catalog.parameters.items():
            selected = training and name in active_names
            p.requires_grad_(selected)
            if selected:
                active.append(p)
        active_ids = {id(p) for p in active}
        parameters = dict.fromkeys([*backend.catalog.parameters.values(), *backend.pipe.transformer.parameters()])
        frozen = [p for p in parameters if id(p) not in active_ids]
        backend.catalog.assert_flags(active_names if active else set())
        optimizer = torch.optim.AdamW(active, lr=args.lr, weight_decay=0.) if active else None
        parameter_summary = None
    frozen_snapshot = snapshot_frozen_parameters(backend.pipe.transformer.named_parameters()) if training else None
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    code_commit = git_commit_hash()
    identity = {**metadata, 'config_sha256': config.signature(), 'backend': backend.identity,
                'active_names': [name for name in backend.catalog.parameters if name in active_names],
                'policy_profile': None if profile_spec is None else profile_spec.name,
                'code_commit': code_commit,
                'sde_indices': list(args.sde_indices),
                'training_environment': environment(),
                'algorithm': {k: v for k, v in settings.items() if k not in
                              ('action', 'config', 'output', 'checkpoint', 'stop_after_updates', 'keep_replay',
                               'min_free_gib')}}
    metadata.update({'schema': 'native_rl_run_v3', 'identity': backend.identity,
                     'policy_profile': None if profile_spec is None else profile_spec.name,
                     'parameter_summary': parameter_summary,
                     'code_commit': code_commit,
                     'active_names': sorted(active_names) if active else [], 'resume_identity': identity,
                     'resume_from': resume_ref, 'settings': settings})
    write_json(output / 'run.json', metadata)
    selector = random.Random(config.seed)
    reference = FrozenReference(active)
    counters = RunCounters()
    pending = None
    last_checkpoint = resume_ref
    last_saved = None
    visual_candidates = []
    kl_streak = 0

    if resumed is not None:
        if resumed['architecture'] != architecture:
            raise ValueError('Native RL resume architecture differs')
        counters, pending = restore_checkpoint(resumed, backend.runtime, optimizer, selector, identity)
        selection = resumed['native_rl_state']['selection']
        baseline = selection['baseline']
        baseline_report = verify(selection['baseline_report'])
        visual_candidates = list(selection['visual_candidates'])
        gate = selection.get('ode_gate')
        if gate is not None and gate['passed']:
            visual_candidates.append({'checkpoint': resume_ref, 'report': gate['report']})
        best = resume_ref if selection['best_is_current'] else selection['best']
        if best is not None:
            verify(best)
        best_score = selection['best_score']
        regressions = selection['regressions']
        last_validated = selection['last_validated']
        kl_streak = selection.get('kl_streak', 0)
        if counters.optimizer_updates >= (args.stop_after_updates or args.updates):
            raise ValueError('Resume must target a later optimizer update')
        del resumed
    else:
        random.seed(config.seed)
        np.random.seed(config.seed % (2**32))
        torch.manual_seed(config.seed)
        baseline, baseline_rows = _evaluate(backend, data, route, val_bank, targets, val_keys, args, output / 'ode-sft')
        baseline_report = write_json(output / 'ode-sft.json',
                                     {'sft_reference': initialization, 'metrics': baseline, 'rows': baseline_rows})
        best, best_score, regressions, last_validated = None, _score(baseline, selection_weights), 0, 0

    if training and not args.pose_only and (
            'identity' not in baseline or not any(any(x is not None for x in targets[k][0].identities) for k in train_keys)):
        raise ValueError('Pose/ID training requires eligible faces in both training and held-out evaluation')

    def validate():
        nonlocal best_score, regressions, last_validated
        update = counters.optimizer_updates
        metrics, rows = _evaluate(backend, data, route, val_bank, targets, val_keys, args, output / f'ode-{update:06d}')
        regressed = _regressions(metrics, baseline, args)
        rejected = bool(regressed)
        report = {**counters.record(), 'metrics': metrics, 'regressed': rejected, 'regressed_metrics': regressed,
                  'sft_reference': initialization}
        report_ref = write_json(output / f'ode-{update:06d}.json', {**report, 'rows': rows})
        score = _score(metrics, selection_weights)
        improved = not rejected and score > best_score
        if improved:
            best_score = score
        regressions = regressions + 1 if rejected else 0
        last_validated = update
        return improved, regressions >= args.patience, {'passed': not rejected, 'report': report_ref}

    def save(pending_replay, *, improved=False, resumable=True, ode_gate=None):
        nonlocal best, last_checkpoint, last_saved
        selection = {'baseline': baseline, 'best': best, 'best_is_current': improved,
                     'best_score': best_score, 'regressions': regressions, 'last_validated': last_validated,
                     'kl_streak': kl_streak,
                     'baseline_report': baseline_report, 'visual_candidates': visual_candidates, 'ode_gate': ode_gate}
        payload = backend.runtime.checkpoint_payload(metadata={'native_rl': counters.record()})
        last_checkpoint = save_checkpoint(output, payload, optimizer, selector, counters, identity=identity,
                                          selection=selection, pending=pending_replay, resumable=resumable)
        last_saved = counters.record()
        if ode_gate is not None and ode_gate['passed']:
            visual_candidates.append({'checkpoint': last_checkpoint, 'report': ode_gate['report']})
        if improved:
            best = last_checkpoint

    attempt_limit = (args.max_rollout_batches or args.updates * 5) if training else 1
    stop = 'rollout_budget' if training else 'preflight'
    while pending is not None or counters.rollout_batches < attempt_limit:
        continuing = pending is not None
        min_free_gib = getattr(args, 'min_free_gib', 0.)
        if not continuing and training and min_free_gib > 0:
            free_gib = shutil.disk_usage(output).free / (2**30)
            if free_gib < min_free_gib:
                stop = 'storage_budget'
                if counters.optimizer_updates > 0 and counters.record() != last_saved:
                    save(None, improved=False, resumable=True, ode_gate=None)
                break
        event = {'batch': counters.rollout_batches + (not continuing), 'resumed_replay': continuing}
        suffix = '-continued' if continuing else ''
        directory = output / f"rollout-{event['batch']:06d}{suffix}"
        directory.mkdir()
        if continuing:
            keys, conditions, groups, means = _rebind_pending(pending, backend, route, args)
            cursor, epochs = pending['cursor'], pending['epochs']
            pending = None
        else:
            keys = _select_batch_keys(train_keys, targets, selector, args.groups_per_update,
                                      getattr(args, 'sampling_mode', 'uniform'))
            backend.pipe.vae.to(backend.device)
            sde_step = rollout_sde_step(args.sde_indices, counters.rollout_batches)
            rollout_args = argparse.Namespace(**{**vars(args), 'sde_step': sde_step})
            groups, adv, rollout_event = _collect_batch(
                backend, data, route, bank, targets, keys, rollout_args, selector, weights, directory)
            counters.rollout(sum(len(rows) for rows, _, _ in groups))
            conditions = [g['condition_sha256'] for g in rollout_event['groups']]
            write_json(directory / 'rollout.json', {**event, **counters.record(), **rollout_event})
            backend.pipe.vae.to('cpu')
            if not training or not torch.count_nonzero(adv):
                event['max_ratio_error'] = audit_replay(groups, noise_level=args.noise_level, tolerance=args.parity_tolerance)
                event['status'] = 'preflight_passed' if not training else 'zero_advantage'
                write_json(directory / 'replay.json', {**event, **counters.record()})
                continue
            means = fixed_reference_means(reference, groups, noise_level=args.noise_level)
            cursor, epochs = 0, counters.epochs(args.updates, args.replay_epochs)

        event['replay'] = []
        event['status'] = 'updated'
        replay_seconds, validation_seconds = 0., 0.
        batch_kl_exceeded = False
        for epoch in range(cursor, epochs):
            started = time.monotonic()
            fm = {}
            if fm_keys:
                next_update = counters.optimizer_updates
                fm_batch = region_fm_batch_keys(fm_keys, seed=config.seed, update=next_update,
                                                pairs_per_update=getattr(args, 'region_fm_pairs_per_update', 1))
                fm = {
                    'region_fm': [lambda key=k, slot=s, upd=next_update: region_fm_pair_loss(
                        backend, route, key, seed=config.seed, update=upd, slot=slot)
                        for s, k in enumerate(fm_batch)],
                    'region_fm_weight': args.region_fm_weight,
                    'region_fm_max_grad_ratio': getattr(args, 'region_fm_max_grad_ratio', None),
                }
            stats = update_policy(optimizer, groups, active, frozen, reference_means=means,
                                  noise_level=args.noise_level, clip=args.clip, beta=args.beta,
                                  tolerance=args.parity_tolerance, check_parity=(epoch == 0),
                                  frozen_named_parameters=backend.pipe.transformer.named_parameters() if frozen_snapshot is not None else None,
                                  frozen_snapshot=frozen_snapshot, **fm)
            replay_seconds += time.monotonic() - started
            counters.updated(sum(len(rows) for rows, _, _ in groups))
            update = counters.optimizer_updates
            max_kl = getattr(args, 'max_replay_kl', None)
            max_clip = getattr(args, 'max_replay_clip', None)
            kl_exceeded = max_kl is not None and stats['kl'] > max_kl
            clip_exceeded = max_clip is not None and stats['clip_fraction'] > max_clip
            early_stop_reason = 'kl_limit' if kl_exceeded else 'clip_saturation' if clip_exceeded else None
            if kl_exceeded:
                batch_kl_exceeded = True
                kl_streak += 1
            kl_patience = getattr(args, 'kl_stop_patience', None)
            kl_stop = bool(kl_exceeded and kl_patience is not None and kl_streak >= kl_patience)
            event['replay'].append({
                'epoch': epoch, 'optimizer_update': update, **stats,
                **({'replay_early_stop_reason': early_stop_reason} if early_stop_reason else {}),
            })
            if early_stop_reason:
                event['replay_early_stop_reason'] = early_stop_reason
            exhausted = counters.rollout_batches == attempt_limit and (epoch + 1 == epochs or early_stop_reason is not None)
            due = update % args.validate_every == 0 or update == args.updates or exhausted
            improved, regression_stop, ode_gate = False, False, None
            if due:
                started = time.monotonic()
                improved, regression_stop, ode_gate = validate()
                validation_seconds += time.monotonic() - started
            paused = update == args.stop_after_updates
            if due or paused or kl_stop or update % args.save_every == 0:
                can_resume = not regression_stop and not kl_stop and update < args.updates and not exhausted
                has_more_epochs = epoch + 1 < epochs and early_stop_reason is None
                remainder = _pending_batch(keys, conditions, groups, means, epoch + 1, epochs) if can_resume and has_more_epochs else None
                save(remainder, improved=improved, resumable=can_resume, ode_gate=ode_gate)
            if regression_stop or kl_stop or paused or update == args.updates:
                stop = 'ode_regression' if regression_stop else 'kl_instability' if kl_stop else 'paused' if paused else 'budget'
                break
            if early_stop_reason is not None:
                break
        if not batch_kl_exceeded:
            kl_streak = 0
        event.update(counters.record())
        event.update(replay_seconds=replay_seconds, evaluation_and_save_seconds=validation_seconds,
                     kl_streak=kl_streak, disk_free_gib=shutil.disk_usage(output).free / (2**30),
                     peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30)
        write_json(directory / 'replay.json', event)
        _emit({**counters.record(), 'status': stop if stop != 'rollout_budget' else 'updated'})
        if stop != 'rollout_budget':
            break

    if training and not counters.optimizer_updates and stop != 'storage_budget':
        stop = 'no_reward_signal'
    elif stop == 'rollout_budget' and counters.record() != last_saved:
        improved, regression_stop, ode_gate = (validate() if counters.optimizer_updates > last_validated
                                               else (False, False, None))
        if regression_stop:
            stop = 'ode_regression'
        save(None, improved=improved, resumable=False, ode_gate=ode_gate)
    result = {'stop': stop, **counters.record(), 'requested_updates': args.updates, 'best_rl': best,
              'checkpoint': last_checkpoint, 'selected': initialization if best is None else best, 'baseline': baseline,
              'disk_free_gib': shutil.disk_usage(output).free / (2**30),
              'visual_review': {'baseline_checkpoint': initialization, 'baseline_report': baseline_report,
                                'eligible': visual_candidates}}
    write_json(output / 'summary.json', result)
    _emit(result)
