"""One audited local-only GRPO or NFT update. A batch has a single immutable source policy."""
from __future__ import annotations

import math
import torch

from .conditioning import predict_velocity
from .face_hand_credit import allocate, kind
from .flow_sde import token_replay_parity_error
from .gradient_audit import GradientAudit
from .sampler import replay_transition
from .spatial_loss import _clipped_policy, gaussian_reference_kl
from .spatial_nft import renoise, spatial_nft_loss, weighted_mean


def support(batch, arm, *, valid=None, allow_interaction_only=True):
    return allocate(
        batch.region_ids, batch.masks, batch.advantages, arm,
        protected=batch.severe_tokens, valid=valid, allow_interaction_only=allow_interaction_only,
    )


def eligible(batch, arm, *, shared, valid=None, allow_interaction_only=False):
    _, weights = support(batch, arm, valid=valid, allow_interaction_only=allow_interaction_only)
    active = {kind(name) for name, w in zip(batch.region_ids, weights.sum(0), strict=True) if w > 0}
    if shared:
        if not ("face" in active and "hand" in active):
            return False
        for peer in ("A", "B", "C", "D", "E"):
            _, pw = support(batch, peer, valid=valid, allow_interaction_only=allow_interaction_only)
            if not pw.any():
                return False
        return True
    return bool(active)


def _audit_slots(audit, names, slots, slot_weights, regularizer, count, *, has_preserve=True):
    group_members = {}
    for name, v, w in zip(names, slots.flatten(), slot_weights.flatten(), strict=True):
        if kind(name) in ("face", "hand", "interaction"):
            part = name.split(":")[-1]
            group_members.setdefault(part, []).append(name)
            if float(w) > 0 and v.requires_grad:
                audit.add(name, v / count)
            else:
                audit.add_zero(name)
    if has_preserve and torch.is_tensor(regularizer) and regularizer.requires_grad:
        audit.add("reference", regularizer / count)
    else:
        audit.add_zero("reference")
    return group_members


def _grpo(model, cond, rollout, masks, advantages, weights, valid, rl, reference):
    """Pure local clipped ratio. The original per-trajectory reference KL is retained."""
    if len(rollout.replay)!=1:
        raise ValueError("GRPO needs one sampled action")
    row, = rollout.replay
    def predict():
        return replay_transition(model,cond,row,rollout.policy_version,noise_level=rl.noise_level)
    with torch.no_grad(), reference.use():
        ref = predict()[1]
    logp, mean, var = predict()
    old = row.old_log_prob_tokens.to(logp)
    error = token_replay_parity_error(logp,old)
    if not math.isfinite(error) or error > rl.replay_tolerance:
        raise ValueError("First differentiable replay mismatch")
    ratios = weighted_mean((logp-old)[:,None], masks*valid[:,None]).clamp(-20,20).exp()
    slots = _clipped_policy(ratios,advantages,rl.clip) * weights
    reg = gaussian_reference_kl(mean,ref,var)*rl.beta_kl
    return slots,reg,(cond,rollout,mean.detach().cpu(),var),dict(step=row.step_index,parity=error)


def _nft(model, cond, rollout, masks, advantages, weights, valid, state, seed, beta, clip, preserve):
    device = cond.prompt_embeds.device
    clean, x, t, timestep, index = renoise(rollout,device,seed)
    xt = x.to(cond.reference_latents.dtype)
    with torch.no_grad(), state.old.use():
        old = predict_velocity(model,cond,xt,timestep).detach().clone()
    with torch.no_grad(), state.reference.use():
        ref = predict_velocity(model,cond,xt,timestep).detach().clone()
    current = predict_velocity(model,cond,xt,timestep)
    terms = spatial_nft_loss(current,old,ref,x,clean,t,masks,advantages,weights,valid,
                             beta=beta,clip=clip,preserve=preserve)
    diagnostics = dict(step=index,sigma=t,seed=seed,
                       old_mse=float((current.detach().float()-old.float()).square().mean()),
                       reference_mse=float((current.detach().float()-ref.float()).square().mean()),
                       positive=terms["positive"].detach().cpu().tolist(),
                       negative=terms["negative"].detach().cpu().tolist())
    return (terms["slots"], preserve*terms["preserve"],
            (cond,xt.cpu(),timestep,current.detach().cpu(),index), diagnostics)


@torch.no_grad()
def _check_update(model, records, arm, rl, limits, expected=8):
    if len(records) != expected:
        raise ValueError(f"Policy audit requires all {expected} candidates, got {len(records)}")
    values = []
    metric = "kl" if arm == "A" else "velocity_mse"
    for idx, rec in enumerate(records):
        if arm == "A":
            cond, x, arg, before = rec
            row, = x.replay
            _, mean, var = replay_transition(model, cond, row, x.policy_version, noise_level=rl.noise_level)
            if var != before:
                raise ValueError("Replay variance changed")
            value = float(gaussian_reference_kl(mean, arg.to(mean.device), var))
            cap = limits["kl_by_step"][str(row.step_index)]
            t_index = row.step_index
        else:
            if len(rec) == 5:
                cond, x, arg, before, t_index = rec
            else:
                cond, x, arg, before = rec
                t_index = None
            updated = predict_velocity(model, cond, x.to(cond.prompt_embeds.device), arg)
            value = float((updated.float() - before.to(updated.device).float()).square().mean())
            by_step = limits.get("velocity_mse_by_step")
            if isinstance(by_step, dict) and t_index is not None:
                if str(t_index) not in by_step:
                    raise ValueError(f"Missing calibrated velocity_mse_by_step for step {t_index}")
                cap = by_step[str(t_index)]
            else:
                cap = limits[metric]
        if not math.isfinite(value) or not 0 < cap < math.inf:
            raise ValueError("Nonfinite or uncalibrated policy audit")
        entry = {"candidate": idx, metric: value, "limit": cap}
        if t_index is not None:
            entry["t_index"] = int(t_index)
        values.append(entry)
    passed = all(r[metric] <= r["limit"] for r in values)
    return dict(accepted=passed, checks=values, max_shift=max(r[metric] for r in values),
                rejected_by=[] if passed else [metric])


def update(model, optimizer, state, batch, *, valid, arm, seed, rl, limits, beta=1., clip=1., preserve=1e-4,
           allow_interaction_only=False):
    """Accumulate one combined loss per image to bound peak memory. One AdamW proposal per group."""
    return _accumulate(model, optimizer, state, [(batch, valid)], arm, seed, rl, limits,
                       beta, clip, preserve, allow_interaction_only)


def update_grpo_groups(model, optimizer, state, groups, *, policy_version, rl, limits):
    """Six-arm control. Eight independent SDE groups, one proposal and a 64-row KL audit."""
    if len(groups) != 8 or len({b.condition.condition_sha256 for b, _ in groups}) != 8:
        raise ValueError("Spatial GRPO requires eight distinct prompts")
    rows = [r for b, _ in groups for r in b.rollouts]
    if len({r.seed for r in rows}) != 64 or any(
            r.policy_version != policy_version or len(r.replay) != 1 or r.replay[0].step_index not in (5, 9, 14)
            or len(r.schedule["timesteps"]) != 40 for r in rows):
        raise ValueError("Expected 64 unique, policy-bound 40-step SDE rollouts")
    try:
        return _accumulate(model, optimizer, state, groups, "A", 0, rl, limits, 1., 1., 0., False)
    finally:
        optimizer.zero_grad(set_to_none=True)


def _accumulate(model, optimizer, state, groups, arm, seed, rl, limits, beta, clip, preserve,
                allow_interaction_only):
    samples = []
    for batch, valid in groups:
        masks, weights = support(batch, arm, valid=valid, allow_interaction_only=allow_interaction_only)
        if (len(batch.rollouts) != 8 or len(weights) != 8 or not weights.any()
                or len({r.policy_version for r in batch.rollouts}) != 1):
            raise ValueError("Incomplete, inactive or mixed-policy group")
        samples.extend((batch, valid, masks, weights, i, r) for i, r in enumerate(batch.rollouts))
    count = len(samples)
    preserve = 0. if arm == "E" else preserve
    diagnostics, checks = [], []
    audit = GradientAudit(state.parameters)
    group_members = {}
    total = regularization = 0.
    optimizer.zero_grad(set_to_none=True)
    for batch, valid, masks, weights, i, r in samples:
        cond = batch.condition_for(i)
        cond.verify_frozen()
        if cond.condition_sha256 != r.condition_sha256:
            raise ValueError("Wrong candidate condition")
        device = cond.prompt_embeds.device
        args = (model, cond, r, masks[i:i + 1].to(device), batch.advantages[i:i + 1].to(device),
                weights[i:i + 1].to(device), valid.reshape(1, -1).to(device))
        if arm == "A":
            slots, reg, check, info = _grpo(*args, rl, state.reference)
            has_preserve = rl.beta_kl > 0
        else:
            slots, reg, check, info = _nft(*args, state, seed + i, beta, clip, preserve)
            has_preserve = preserve > 0
        checks.append(check)
        loss = (slots.sum() + reg) / count
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite update loss")
        gm = _audit_slots(audit, batch.region_ids, slots, weights[i:i + 1], reg, count, has_preserve=has_preserve)
        for part, members in gm.items():
            group_members.setdefault(part, set()).update(members)
        loss.backward()
        total += float(loss.detach())
        regularization += float(reg.detach()) / count
        diagnostics.append(dict(info, candidate=i, seed=r.seed, contributions=slots.detach().cpu().flatten().tolist(),
                                weights=weights[i].tolist(), mask_mass=masks[i].sum(-1).tolist()))
    for part, members in group_members.items():
        audit.derive_group(f"group/{part}", sorted(members))
    gradients = audit.report()
    local_grad_max = max((v for k, v in gradients["norms"].items() if k != "reference" and not k.startswith("group/")),
                         default=0.0)
    if not local_grad_max > 0:
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("No local face/hand gradient; refusing to step on preservation alone")
    norm = float(torch.nn.utils.clip_grad_norm_(state.parameters, rl.max_grad, error_if_nonfinite=True))
    if not norm > 0:
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("No gradient from valid local signals")
    # NVlabs decay schedule 1. The GRPO snapshot always follows the accepted current policy.
    decay = 0. if arm == "A" else min(.5, .001 * (state.updates + 1))
    outcome = state.propose(optimizer, lambda: _check_update(model, checks, arm, rl, limits, count), decay=decay)
    return dict(outcome, arm=arm, loss=total, preserve=regularization, gradient_norm=norm, gradients=gradients,
                step=state.updates, regions=list(batch.region_ids), transitions=diagnostics)
