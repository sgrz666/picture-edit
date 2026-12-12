"""Modular RL policy profiles, per-branch LR groups, and gradient/freeze audits."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import torch


POLICY_PROFILES = (
    'geometry-only',
    'hand-only',
    'faceid-only',
    'local-only',
    'joint-heads',
    'joint-heads-gated',
)

CANONICAL_BRANCHES = ('body', 'poselink', 'interaction', 'hand', 'faceid', 'semantic_gate')

DEFAULT_BRANCH_LRS = {
    'body': 5e-6,
    'poselink': 5e-6,
    'interaction': 5e-6,
    'hand': 1e-5,
    'faceid': 1e-5,
    'semantic_gate': 1e-6,
    'hand_gate': 1e-6,
}


@dataclass(frozen=True)
class PolicyProfileSpec:
    """Resolved parameter selection and per-branch learning rates for an RL run."""

    name: str
    branches: tuple[str, ...]
    train_semantic_gate: bool = False
    train_hand_gate: bool = False
    branch_lrs: dict[str, float] | None = None

    def lr_for(self, branch: str, *, fallback: float = 1e-5) -> float:
        if self.branch_lrs and branch in self.branch_lrs:
            return float(self.branch_lrs[branch])
        return float(DEFAULT_BRANCH_LRS.get(branch, fallback))


def resolve_policy_profile(
    profile: str,
    *,
    scene: str,
    interaction_eligible: bool = True,
    hand_enabled: bool = True,
    faceid_enabled: bool = True,
    train_semantic_gate: bool = False,
    train_hand_gate: bool = False,
    branch_lrs: dict[str, float] | None = None,
) -> PolicyProfileSpec:
    """Resolve explicit trainable branches for a V9.1/V9.1.1 RL policy profile."""
    if profile not in POLICY_PROFILES:
        raise ValueError(f'Unknown RL policy profile {profile!r}; expected one of {POLICY_PROFILES}')

    if profile == 'geometry-only':
        selected = ['body', 'poselink']
        if scene == 'dual' and interaction_eligible:
            selected.append('interaction')
    elif profile == 'hand-only':
        if not hand_enabled:
            raise ValueError('hand-only policy profile requires Contact Hand V3 enabled (hand_strength > 0)')
        selected = ['hand']
    elif profile == 'faceid-only':
        if not faceid_enabled:
            raise ValueError('faceid-only policy profile requires FaceID enabled (faceid_strength > 0)')
        selected = ['faceid']
        if train_semantic_gate:
            selected.append('semantic_gate')
    elif profile == 'local-only':
        selected = []
        if hand_enabled:
            selected.append('hand')
        if faceid_enabled:
            selected.append('faceid')
        if not selected:
            raise ValueError('local-only policy profile requires at least one of Contact Hand or FaceID enabled')
        if faceid_enabled and train_semantic_gate:
            selected.append('semantic_gate')
    elif profile in ('joint-heads', 'joint-heads-gated'):
        selected = ['body', 'poselink']
        if scene == 'dual' and interaction_eligible:
            selected.append('interaction')
        if hand_enabled:
            selected.append('hand')
        if faceid_enabled:
            selected.append('faceid')
        if profile == 'joint-heads-gated' or train_semantic_gate:
            if faceid_enabled:
                selected.append('semantic_gate')
        if profile == 'joint-heads-gated' and train_hand_gate and hand_enabled:
            selected.append('hand_gate')
    else:  # pragma: no cover - guarded above
        raise ValueError(profile)

    if branch_lrs:
        for k, v in branch_lrs.items():
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError(f'Branch LR for {k!r} must be finite and positive')

    return PolicyProfileSpec(
        name=profile,
        branches=tuple(dict.fromkeys(selected)),
        train_semantic_gate=('semantic_gate' in selected),
        train_hand_gate=('hand_gate' in selected),
        branch_lrs=dict(branch_lrs) if branch_lrs else None,
    )


def select_catalog_parameters(catalog, profile_spec: PolicyProfileSpec, *, training: bool = True, lr_override: float | None = None):
    """Select exact structural parameters from catalog and construct per-module param groups."""
    rows_by_branch: dict[str, list[Any]] = {}
    active_names: set[str] = set()
    active: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()

    for row in catalog.rows:
        branch = getattr(row, 'rl_branch', None)
        is_rl_trainable = bool(getattr(row, 'rl_head', False))
        if not is_rl_trainable or branch not in profile_spec.branches:
            continue
        p = catalog.parameters[row.name]
        if id(p) in seen_ids:
            raise ValueError(f'Duplicate parameter object in policy profile selection: {row.name}')
        seen_ids.add(id(p))
        active_names.add(row.name)
        rows_by_branch.setdefault(branch, []).append((row, p))

    if not active_names:
        raise ValueError(f'Policy profile {profile_spec.name!r} selected zero trainable parameters')

    for name, p in catalog.parameters.items():
        selected = training and (name in active_names)
        p.requires_grad_(selected)
        p.grad = None
        if selected:
            active.append(p)

    param_groups = []
    if training:
        for branch in profile_spec.branches:
            entries = rows_by_branch.get(branch, [])
            if not entries:
                continue
            lr = float(lr_override) if lr_override is not None else profile_spec.lr_for(branch)
            param_groups.append({
                'name': branch,
                'branch': branch,
                'names': [r.name for r, _ in entries],
                'params': [p for _, p in entries],
                'lr': lr,
                'weight_decay': 0.0,
            })

        opt_ids = {id(p) for g in param_groups for p in g['params']}
        if opt_ids != {id(p) for p in active}:
            raise RuntimeError('Optimizer param groups disagree with selected active parameters')

    return active_names, active, param_groups


def build_optimizer(param_groups: list[dict[str, Any]]):
    """Build AdamW optimizer with verified disjoint per-module groups."""
    if not param_groups:
        return None
    seen = set()
    for group in param_groups:
        for p in group['params']:
            if id(p) in seen:
                raise ValueError('Duplicate parameter across optimizer groups')
            if not p.requires_grad:
                raise ValueError('Frozen parameter included in optimizer group')
            seen.add(id(p))
    return torch.optim.AdamW(param_groups, weight_decay=0.0)


def tensor_checksum(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()[:16]


def snapshot_frozen_parameters(named_parameters) -> dict[str, str]:
    """Capture lightweight exact checksums for frozen parameters."""
    return {name: tensor_checksum(p) for name, p in named_parameters if not p.requires_grad}


def audit_frozen_parameters(named_parameters, snapshot: dict[str, str]) -> dict[str, Any]:
    """Assert zero drift and zero gradient leaks across every frozen parameter."""
    drifted = []
    grad_leaks = []
    checked = 0
    for name, p in named_parameters:
        if p.requires_grad:
            continue
        checked += 1
        if p.grad is not None and bool((p.grad != 0).any()):
            grad_leaks.append(name)
        expected = snapshot.get(name)
        if expected is not None and tensor_checksum(p) != expected:
            drifted.append(name)
    if drifted or grad_leaks:
        raise RuntimeError(f'Frozen parameter integrity failed (drifted={drifted[:4]}, grad_leaks={grad_leaks[:4]})')
    return {'checked_tensors': checked, 'drifted': drifted, 'grad_leaks': grad_leaks, 'ok': True}


def snapshot_branch_weights(optimizer) -> dict[str, dict[str, torch.Tensor]]:
    """Capture pre-step CPU copies or norms per optimizer group for delta telemetry."""
    state: dict[str, dict[str, torch.Tensor]] = {}
    for group in optimizer.param_groups:
        branch = group.get('branch') or group.get('name', 'default')
        state[branch] = {
            name: p.detach().float().cpu().clone()
            for name, p in zip(group.get('names', ()), group['params'], strict=False)
        }
    return state


def collect_gradient_telemetry(optimizer, *, pre_clip_grads: dict[str, list[float]] | None = None) -> dict[str, Any]:
    """Collect per-module gradient norms, nonzero fractions, and actual LRs before optimizer.step()."""
    grad_norms: dict[str, float] = {}
    nonzero_frac: dict[str, float] = {}
    lrs: dict[str, float] = {}
    param_counts: dict[str, int] = {}
    for group in optimizer.param_groups:
        branch = group.get('branch') or group.get('name', 'default')
        sq_sum = 0.0
        total_elems = 0
        nonzero_elems = 0
        for p in group['params']:
            total_elems += p.numel()
            if p.grad is not None:
                gf = p.grad.detach().float()
                sq_sum += float(gf.square().sum().item())
                nonzero_elems += int((gf != 0).sum().item())
        grad_norms[branch] = math.sqrt(sq_sum)
        nonzero_frac[branch] = (nonzero_elems / total_elems) if total_elems else 0.0
        lrs[branch] = float(group['lr'])
        param_counts[branch] = total_elems
    return {
        'grad_norm_by_branch': grad_norms,
        'nonzero_grad_fraction_by_branch': nonzero_frac,
        'lr_by_branch': lrs,
        'trainable_params_by_branch': param_counts,
        **({'pre_clip_grad_norm_by_branch': pre_clip_grads} if pre_clip_grads is not None else {}),
    }


def collect_parameter_deltas(optimizer, pre_weights: dict[str, dict[str, torch.Tensor]]) -> dict[str, dict[str, float]]:
    """Compute per-branch parameter L2 update magnitude and relative delta after optimizer.step()."""
    deltas: dict[str, dict[str, float]] = {}
    for group in optimizer.param_groups:
        branch = group.get('branch') or group.get('name', 'default')
        prev = pre_weights.get(branch, {})
        delta_sq = 0.0
        base_sq = 0.0
        for name, p in zip(group.get('names', ()), group['params'], strict=False):
            cur = p.detach().float().cpu()
            base_sq += float(cur.square().sum().item())
            if name in prev:
                diff = cur - prev[name]
                delta_sq += float(diff.square().sum().item())
        delta_l2 = math.sqrt(delta_sq)
        base_l2 = math.sqrt(base_sq)
        deltas[branch] = {
            'delta_l2': delta_l2,
            'relative_delta': delta_l2 / max(base_l2, 1e-12),
        }
    return deltas
