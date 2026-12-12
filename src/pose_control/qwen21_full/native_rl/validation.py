"""Shared held-out regression criteria for Native RL."""

import math


def add_regression_arguments(parser):
    parser.add_argument('--pose-drop', type=float, default=.02)
    parser.add_argument('--id-drop', type=float, default=.02)
    parser.add_argument('--hands-drop', type=float, default=.02, help='Max held-out Hands or gesture reward drop')
    parser.add_argument('--two-person-drop', type=float, default=.02, help='Max held-out two-person detection rate drop')
    parser.add_argument('--background-drop', type=float, default=.02)
    parser.add_argument('--binding-drop', type=float, default=.02)
    parser.add_argument('--appearance-drop', type=float, default=.02, help='Max held-out per-person appearance drop')
    parser.add_argument('--worst-pose-drop', type=float, default=.03, help='Max held-out worst-person pose drop')
    parser.add_argument('--worst-id-drop', type=float, default=.03, help='Max held-out worst-person identity drop')
    parser.add_argument('--worst-hands-drop', type=float, default=.03, help='Max held-out worst-person hands drop')
    parser.add_argument('--swap-rate-rise', type=float, default=.02, help='Max held-out identity swap/collapse rate rise')
    parser.add_argument('--count-error-rise', type=float, default=.02, help='Max held-out person-count error rate rise')
    parser.add_argument('--severe-rate-rise', type=float, default=.03, help='Max held-out VLM severe defect rate rise')
    parser.add_argument('--patience', type=int, default=2, help='Stop after this many consecutive ODE regressions')


def regression_limits(args):
    limits = {
        'pose': args.pose_drop,
        'identity': args.id_drop,
        'hands': args.hands_drop,
        'hands_gesture': args.hands_drop,
        'two_person_detection_rate': args.two_person_drop,
        'worst_person_pose': getattr(args, 'worst_pose_drop', .03),
        'worst_person_identity': getattr(args, 'worst_id_drop', .03),
        'worst_person_hands': getattr(args, 'worst_hands_drop', .03),
        'appearance': getattr(args, 'appearance_drop', .02),
    }
    if getattr(args, 'spatial_model', None) is not None or getattr(args, 'reward_profile', None) == 'v911_dual':
        limits.update(background=args.background_drop, binding=args.binding_drop)
    return limits


def upper_regression_limits(args):
    swap_rise = getattr(args, 'swap_rate_rise', .02)
    count_rise = getattr(args, 'count_error_rise', .02)
    severe_rise = getattr(args, 'severe_rate_rise', .03)
    return {
        'id_swap_rate': swap_rise,
        'identity_collapse_rate': swap_rise,
        'person_count_error': count_rise,
        'spatial_severe_rate': severe_rise,
        'structure_severe_rate': severe_rise,
    }


def regressions(metrics, baseline, limits, *, upper_limits=None):
    failures = []
    for key, tolerance in limits.items():
        if key not in baseline:
            continue
        measured = metrics.get(key)
        if measured is None or not math.isfinite(measured) or measured < baseline[key] - tolerance:
            failures.append(key)
    for key, tolerance in (upper_limits or {}).items():
        if key not in baseline:
            continue
        measured = metrics.get(key)
        if measured is None or not math.isfinite(measured) or measured > baseline[key] + tolerance:
            failures.append(key)
    return failures
