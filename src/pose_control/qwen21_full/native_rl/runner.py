"""Grouped Native rollout, exact replay and selective policy updates."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math

import torch

from src.pose_control.rl_schedule import LEGACY_PRESETS, SDE_PRESETS

from .backend_protocol import PreparedCondition
from .objective import clipped_loss, transition
from .policy_profiles import (
    audit_frozen_parameters,
    collect_gradient_telemetry,
    collect_parameter_deltas,
    snapshot_branch_weights,
)


def add_sde_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--sde-step', type=int, help='Zero-based fixed stochastic step')
    group.add_argument('--sde-cycle', type=int, nargs='+', help='Cycle through internal stochastic steps by rollout batch')
    group.add_argument('--sde-preset', choices=tuple(SDE_PRESETS), help='Named SDE schedule preset (early/distributed/detail)')


def configure_sde(parser, args, *, steps, default):
    preset = getattr(args, 'sde_preset', None)
    if preset is not None:
        presets = LEGACY_PRESETS if steps == 10 else SDE_PRESETS
        indices = list(presets[preset])
    else:
        indices = args.sde_cycle or ([args.sde_step] if args.sde_step is not None else list(default))
    if len(indices) != len(set(indices)) or any(not 0 < index < steps - 1 for index in indices):
        parser.error('SDE schedule must contain distinct internal denoising steps')
    return indices


def rollout_sde_step(indices, completed_batches):
    return indices[completed_batches % len(indices)]


@dataclass
class RunCounters:
    optimizer_updates: int = 0
    rollout_batches: int = 0
    generated_images: int = 0
    replayed_transitions: int = 0

    def rollout(self, images):
        self.rollout_batches += 1
        self.generated_images += images

    def updated(self, transitions):
        self.optimizer_updates += 1
        self.replayed_transitions += transitions

    def epochs(self, optimizer_budget, replay_epochs):
        return min(replay_epochs, max(0, optimizer_budget - self.optimizer_updates))

    def record(self):
        return asdict(self)


@dataclass(frozen=True)
class Replay:
    state: torch.Tensor
    action: torch.Tensor
    old_log_prob: torch.Tensor
    timestep: float
    sigma: float
    next_sigma: float
    condition_fingerprint: str | None = None
    control_config_fingerprint: str | None = None
    person_binding: tuple | None = None
    faceid_cache_identity: dict | None = None
    hand_condition_identity: dict | None = None
    sde_config: dict | None = None
    sde_step: int | None = None


class NativeRollout:
    def __init__(self, backend, batch, pair=None, route=None, options=None, base_options=None, *,
                 steps, sde_step, noise_level):
        self.backend = backend
        self.pipe = backend.pipe
        self.runtime = backend.runtime
        self.device = backend.device
        self.steps, self.sde_step, self.noise_level = steps, sde_step, noise_level
        if isinstance(batch, PreparedCondition):
            self.condition = batch
            self.pair = batch.pair
            self.batch = batch.batch
            self.controls = None
        else:
            self.condition = None
            self.batch = {key: value for key, value in batch.items() if key not in ('tgt_image', 'training_supervision_v5')}
            self.pair = {key: value for key, value in pair.items() if key != 'target_latent'}
            self.controls = dict(options=options, base_options=base_options, poselink_strength=route.poselink_strength)

    def generate(self, seed, *, stochastic=False, observer=None, report=None):
        if self.condition is not None:
            return self.backend.generate(
                self.condition,
                seed=seed,
                steps=self.steps,
                stochastic=stochastic,
                sde_step=self.sde_step,
                noise_level=self.noise_level,
                observer=observer,
                report=report,
            )

        from ..native_v62.generation import generate_native

        replay = []
        generator = torch.Generator(device=self.device).manual_seed(seed ^ 0x53DE)

        def sde(i, t, state, velocity, sigma, next_sigma):
            if i != self.sde_step:
                return None
            sigma, next_sigma = float(sigma), float(next_sigma)
            action, old, _, _ = transition(state, velocity, sigma, next_sigma,
                                             noise_level=self.noise_level, generator=generator)
            if not old.isfinite().all():
                raise RuntimeError('Non-finite rollout likelihood')
            replay.append(Replay(state.detach(), action.detach(), old.detach(), float(t), sigma, next_sigma,
                                 sde_step=int(i),
                                 sde_config={'steps': int(self.steps), 'sde_step': int(i),
                                             'noise_level': float(self.noise_level)}))
            return action

        image = generate_native(self.pipe, self.runtime, self.batch, self.pair, seed=seed, steps=self.steps,
                                observer=observer, sampling_report=report, step_override=sde if stochastic else None,
                                **self.controls)
        if stochastic and len(replay) != 1:
            raise RuntimeError('Rollout must record exactly one Flow-SDE step')
        return image, replay[0] if replay else None

    def predict(self, row):
        if self.condition is not None:
            if row.condition_fingerprint is not None and row.condition_fingerprint != self.condition.condition_fingerprint:
                raise ValueError('Replay condition_fingerprint differs from bound PreparedCondition')
            if row.control_config_fingerprint is not None and row.control_config_fingerprint != self.condition.control_config_fingerprint:
                raise ValueError('Replay control_config_fingerprint differs from bound PreparedCondition')
            return self.backend.predict_velocity(self.condition, row.state, row.timestep)

        from ..native_v62.generation import native_velocity

        with native_velocity(self.pipe, self.runtime, self.batch, self.pair, **self.controls) as predict:
            return predict(row.state, row.timestep)


class FrozenReference:
    """Share frozen modules. Swap only selected tensors at no-grad boundaries."""

    def __init__(self, active, *, storage_device=None):
        self.parameters = tuple(active)
        self.weights = tuple(p.detach().to(device=storage_device, copy=True) for p in self.parameters)
        self.versions = tuple(w._version for w in self.weights)

    @contextmanager
    def use(self):
        if torch.is_grad_enabled():
            raise RuntimeError('SFT reference requires a no-grad boundary')
        if tuple(w._version for w in self.weights) != self.versions:
            raise RuntimeError('Frozen SFT reference changed')
        current = [p.detach().clone() for p in self.parameters]
        try:
            for param, ref in zip(self.parameters, self.weights):
                param.copy_(ref)
            yield
        finally:
            for param, value in zip(self.parameters, current):
                param.copy_(value)


@torch.no_grad()
def fixed_reference_means(reference, groups, *, noise_level):
    with reference.use():
        return {id(row): transition(row.state, predict(row), row.sigma, row.next_sigma,
                                    noise_level=noise_level, action=row.action)[2]
                for rows, _, predict in groups for row in rows}


def audit_replay(groups, *, noise_level=.7, tolerance=1e-4):
    with torch.no_grad():
        return max(_parity_error(transition(row.state, predict(row), row.sigma, row.next_sigma,
                                            noise_level=noise_level, action=row.action)[1], row.old_log_prob, tolerance)
                   for rows, _, predict in groups for row in rows)


def _parity_error(new, old, tolerance):
    error = float((new.detach().float() - old.float()).expm1().abs().max())
    if not error <= tolerance:
        raise RuntimeError(f'Replay parity failed: |ratio - 1| = {error:.6g}, tolerance = {tolerance:.6g}')
    return error


def restrict_optimizer(optimizer, active):
    """Keep the SFT moments and learning rates of parameters selected for RL."""
    selected = set(active)
    groups = []
    for group in optimizer.param_groups:
        indices = [i for i, p in enumerate(group['params']) if p in selected]
        if not indices:
            continue
        kept = {**group, 'params': [group['params'][i] for i in indices]}
        if 'names' in group:
            kept['names'] = [group['names'][i] for i in indices]
        groups.append(kept)
    if {p for group in groups for p in group['params']} != selected or not selected:
        raise ValueError('SFT optimizer is missing selected Native parameters')
    optimizer.param_groups[:] = groups
    for param in tuple(optimizer.state):
        if param not in selected:
            del optimizer.state[param]
    return optimizer


def _branch_grad_norms(optimizer) -> dict[str, float]:
    out: dict[str, float] = {}
    for group in optimizer.param_groups:
        branch = group.get('branch') or group.get('name', 'default')
        sq = sum(float(p.grad.detach().float().square().sum()) for p in group['params'] if p.grad is not None)
        out[branch] = math.sqrt(sq)
    return out


def update_policy(optimizer, groups, active, frozen, *, reference_means=None, noise_level=.7,
                  clip=.001, beta=.001, max_grad=1., tolerance=1e-4, check_parity=True,
                  region_fm=None, region_fm_weight=0., region_fm_max_grad_ratio=None,
                  branch_advantages=None, branch_weights=None,
                  frozen_named_parameters=None, frozen_snapshot=None,
                  track_branch_telemetry: bool = True):
    if beta and reference_means is None:
        raise ValueError('Nonzero KL beta requires the fixed SFT reference means')
    if region_fm_max_grad_ratio is not None and (not math.isfinite(region_fm_max_grad_ratio) or region_fm_max_grad_ratio <= 0):
        raise ValueError('RegionFM max gradient ratio must be finite and positive')
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
    active_ids = {id(p) for p in active}
    if (not active or any(not p.requires_grad for p in active) or optimizer_ids != active_ids or
            any(p.requires_grad or p.grad is not None for p in frozen)):
        raise RuntimeError('Optimizer and parameter freeze mask differ')
    frozen_versions = [p._version for p in frozen]
    count = sum(len(rows) for rows, _, _ in groups)
    if not count or any(len(rows) != len(adv) for rows, adv, _ in groups):
        raise ValueError('Replay candidates and advantages must agree')
    metrics = {'max_ratio_error': 0., 'policy_loss': 0., 'kl': 0., 'clip_fraction': 0.,
               'ratio_min': float('inf'), 'ratio_max': 0.}
    token_buckets = {}
    optimizer.zero_grad(set_to_none=True)
    try:
        if branch_advantages is not None:
            # P2 experimental: isolate per-branch PPO loss gradients across distinct optimizer parameter groups.
            accumulated_grads = {id(p): None for p in active}
            group_branches = {
                id(p): (group.get('branch') or group.get('name', 'default'))
                for group in optimizer.param_groups
                for p in group['params']
            }
            active_branches = sorted(set(group_branches.values()))
            for b_name in active_branches:
                b_adv_groups = branch_advantages.get(b_name)
                if b_adv_groups is None:
                    b_adv_groups = [adv for _, adv, _ in groups]
                b_weight = 1.0 if not branch_weights else float(branch_weights.get(b_name, 1.0))
                branch_params = [p for p in active if group_branches[id(p)] == b_name]
                if not branch_params or b_weight <= 0.0:
                    continue
                optimizer.zero_grad(set_to_none=True)
                for (rows, _, predict), b_adv in zip(groups, b_adv_groups, strict=True):
                    for row, value in zip(rows, b_adv, strict=True):
                        _, log_prob, mean, variance = transition(row.state, predict(row), row.sigma, row.next_sigma,
                                                                 noise_level=noise_level, action=row.action)
                        if check_parity:
                            err = _parity_error(log_prob, row.old_log_prob, tolerance)
                            metrics['max_ratio_error'] = max(metrics['max_ratio_error'], err)
                        reference = mean.detach() if reference_means is None else reference_means[id(row)]
                        loss, stats = clipped_loss(log_prob, row.old_log_prob, value.reshape(1).to(log_prob), mean,
                                                   reference, variance, clip=clip, beta=beta)
                        grads = torch.autograd.grad(b_weight * loss / count, branch_params, allow_unused=True)
                        for p, g in zip(branch_params, grads, strict=True):
                            if g is not None:
                                prev = accumulated_grads[id(p)]
                                accumulated_grads[id(p)] = g.detach().clone() if prev is None else (prev + g.detach())
                        if b_name == active_branches[0]:
                            for key in ('policy_loss', 'kl', 'clip_fraction'):
                                metrics[key] += stats[key] / count
                            metrics['ratio_min'] = min(metrics['ratio_min'], stats['ratio_min'])
                            metrics['ratio_max'] = max(metrics['ratio_max'], stats['ratio_max'])
                            bucket = token_buckets.setdefault(str(row.state.shape[-2]), {'transitions': 0, 'kl': 0., 'clip_fraction': 0.})
                            bucket['transitions'] += 1
                            bucket['kl'] += stats['kl']
                            bucket['clip_fraction'] += stats['clip_fraction']
            for p in active:
                p.grad = accumulated_grads[id(p)]
        else:
            for rows, adv, predict in groups:
                for row, value in zip(rows, adv):
                    _, log_prob, mean, variance = transition(row.state, predict(row), row.sigma, row.next_sigma,
                                                             noise_level=noise_level, action=row.action)
                    if check_parity:
                        err = _parity_error(log_prob, row.old_log_prob, tolerance)
                        metrics['max_ratio_error'] = max(metrics['max_ratio_error'], err)
                    reference = mean.detach() if reference_means is None else reference_means[id(row)]
                    loss, stats = clipped_loss(log_prob, row.old_log_prob, value.reshape(1).to(log_prob), mean,
                                               reference, variance, clip=clip, beta=beta)
                    (loss / count).backward()
                    for key in ('policy_loss', 'kl', 'clip_fraction'):
                        metrics[key] += stats[key] / count
                    metrics['ratio_min'] = min(metrics['ratio_min'], stats['ratio_min'])
                    metrics['ratio_max'] = max(metrics['ratio_max'], stats['ratio_max'])
                    bucket = token_buckets.setdefault(str(row.state.shape[-2]), {'transitions': 0, 'kl': 0., 'clip_fraction': 0.})
                    bucket['transitions'] += 1
                    bucket['kl'] += stats['kl']
                    bucket['clip_fraction'] += stats['clip_fraction']

        for bucket in token_buckets.values():
            for key in ('kl', 'clip_fraction'):
                bucket[key] /= bucket['transitions']
        metrics['latent_token_buckets'] = token_buckets
        if region_fm is not None:
            fm_fns = [region_fm] if callable(region_fm) else list(region_fm)
            if not fm_fns or any(not callable(fn) for fn in fm_fns):
                raise ValueError('RegionFM requires one or more callable micro-loss builders')
            rl_grads = [None if p.grad is None else p.grad.detach().clone() for p in active]
            rl_norm = math.sqrt(sum(float(g.float().square().sum()) for g in rl_grads if g is not None))
            for p in active:
                p.grad = None
            fm_loss_sum = 0.
            for fn in fm_fns:
                loss = fn()
                if loss.ndim or not torch.isfinite(loss) or not loss.requires_grad:
                    raise ValueError('RegionFM must produce a finite differentiable scalar')
                (region_fm_weight * loss / len(fm_fns)).backward()
                fm_loss_sum += float(loss.detach()) / len(fm_fns)
            fm_norm_sq = 0.
            dot = 0.
            for p, rl_g in zip(active, rl_grads):
                fm_g = p.grad
                if fm_g is not None:
                    fm_f = fm_g.detach().float()
                    fm_norm_sq += float(fm_f.square().sum())
                    if rl_g is not None:
                        dot += float((rl_g.float() * fm_f).sum())
            fm_norm = math.sqrt(fm_norm_sq)
            ratio = fm_norm / (rl_norm + 1e-12)
            cosine = (dot / (rl_norm * fm_norm)) if rl_norm > 1e-12 and fm_norm > 1e-12 else None
            fm_scale = 1.
            fm_clipped = False
            if region_fm_max_grad_ratio is not None and rl_norm > 1e-12 and fm_norm > region_fm_max_grad_ratio * rl_norm:
                fm_scale = (region_fm_max_grad_ratio * rl_norm) / fm_norm
                fm_clipped = True
            for p, rl_g in zip(active, rl_grads):
                if p.grad is not None and fm_clipped:
                    p.grad.mul_(fm_scale)
                if rl_g is not None:
                    if p.grad is None:
                        p.grad = rl_g
                    else:
                        p.grad.add_(rl_g)
            metrics.update(
                region_fm_loss=fm_loss_sum,
                region_fm_pairs=len(fm_fns),
                rl_grad_norm=rl_norm,
                region_fm_grad_norm=fm_norm,
                region_fm_grad_ratio=ratio,
                region_fm_grad_cosine=cosine,
                region_fm_grad_clipped=fm_clipped,
                region_fm_grad_scale=fm_scale,
            )
        if any(p.grad is not None or p._version != version for p, version in zip(frozen, frozen_versions)):
            raise RuntimeError('Frozen parameter mutated or received a gradient')
        if frozen_named_parameters is not None and frozen_snapshot is not None:
            metrics['frozen_audit'] = audit_frozen_parameters(frozen_named_parameters, frozen_snapshot)

        pre_clip_by_branch = _branch_grad_norms(optimizer) if track_branch_telemetry else None
        pre_weights = snapshot_branch_weights(optimizer) if track_branch_telemetry else None
        norm = float(torch.nn.utils.clip_grad_norm_(active, max_grad, error_if_nonfinite=True))
        if norm == 0:
            raise RuntimeError('Native policy received zero gradient from eligible rewards')
        if track_branch_telemetry:
            telemetry = collect_gradient_telemetry(optimizer, pre_clip_grads=pre_clip_by_branch)
            metrics.update(telemetry)
        optimizer.step()
        if track_branch_telemetry:
            metrics['parameter_delta_by_branch'] = collect_parameter_deltas(optimizer, pre_weights)
        return {**metrics, 'grad_norm': norm}
    finally:
        optimizer.zero_grad(set_to_none=True)
