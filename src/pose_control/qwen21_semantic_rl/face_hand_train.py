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


def _audit_slots(audit, names, slots, slot_weights, regularizer, count):
    by_group = {}
    for name, v, w in zip(names, slots.flatten(), slot_weights.flatten(), strict=True):
        if kind(name) in ("face", "hand", "interaction") and (float(w) > 0 or v.requires_grad):
            audit.add(name, v / count)
            part = name.split(":")[-1]
            by_group[part] = by_group.get(part, 0.0) + (v / count)
    for part, term in by_group.items():
        if torch.is_tensor(term) and term.requires_grad:
            audit.add(f"group/{part}", term)
    if torch.is_tensor(regularizer) and regularizer.requires_grad:
        audit.add("reference", regularizer / count)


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
            (cond,xt.cpu(),timestep,current.detach().cpu()), diagnostics)


@torch.no_grad()
def _check_update(model, records, arm, rl, limits):
    if len(records) != 8:
        raise ValueError(f"Policy audit requires all 8 candidates, got {len(records)}")
    values = []
    metric = "kl" if arm == "A" else "velocity_mse"
    for idx, (cond, x, arg, before) in enumerate(records):
        if arm == "A":
            row, = x.replay
            _, mean, var = replay_transition(model, cond, row, x.policy_version, noise_level=rl.noise_level)
            if var != before:
                raise ValueError("Replay variance changed")
            value = float(gaussian_reference_kl(mean, arg.to(mean.device), var))
            cap = limits["kl_by_step"][str(row.step_index)]
        else:
            updated = predict_velocity(model, cond, x.to(cond.prompt_embeds.device), arg)
            value = float((updated.float() - before.to(updated.device).float()).square().mean())
            cap = limits[metric]
        if not math.isfinite(value) or not 0 < cap < math.inf:
            raise ValueError("Nonfinite or uncalibrated policy audit")
        values.append({"candidate": idx, metric: value, "limit": cap})
    passed = all(r[metric] <= r["limit"] for r in values)
    return dict(accepted=passed, checks=values, max_shift=max(r[metric] for r in values),
                rejected_by=[] if passed else [metric])


def update(model, optimizer, state, batch, *, valid, arm, seed, rl, limits, beta=1., clip=1., preserve=1e-4,
           allow_interaction_only=False):
    """Accumulate one combined loss per image to bound peak memory. One AdamW proposal per group."""
    masks, weights = support(batch, arm, valid=valid, allow_interaction_only=allow_interaction_only)
    count = len(batch.rollouts)
    if count != 8 or len(weights) != count or not weights.any() or len({r.policy_version for r in batch.rollouts}) != 1:
        raise ValueError("Incomplete, inactive or mixed-policy group")
    preserve = 0. if arm == "E" else preserve
    diagnostics, checks = [], []
    audit = GradientAudit(state.parameters)
    total = regularization = 0.
    optimizer.zero_grad(set_to_none=True)
    for i, r in enumerate(batch.rollouts):
        cond = batch.condition_for(i)
        cond.verify_frozen()
        if cond.condition_sha256 != r.condition_sha256:
            raise ValueError("Wrong candidate condition")
        device = cond.prompt_embeds.device
        args = (model, cond, r, masks[i:i + 1].to(device), batch.advantages[i:i + 1].to(device),
                weights[i:i + 1].to(device), valid.reshape(1, -1).to(device))
        if arm == "A":
            slots, reg, check, info = _grpo(*args, rl, state.reference)
        else:
            slots, reg, check, info = _nft(*args, state, seed + i, beta, clip, preserve)
        checks.append(check)
        loss = (slots.sum() + reg) / count
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite update loss")
        _audit_slots(audit, batch.region_ids, slots, weights[i:i + 1], reg, count)
        loss.backward()
        total += float(loss.detach())
        regularization += float(reg.detach()) / count
        diagnostics.append(dict(info, candidate=i, contributions=slots.detach().cpu().flatten().tolist(),
                                weights=weights[i].tolist(), mask_mass=masks[i].sum(-1).tolist()))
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
    outcome = state.propose(optimizer, lambda: _check_update(model, checks, arm, rl, limits), decay=decay)
    return dict(outcome, arm=arm, loss=total, preserve=regularization, gradient_norm=norm, gradients=gradients,
                step=state.updates, regions=list(batch.region_ids), transitions=diagnostics)
