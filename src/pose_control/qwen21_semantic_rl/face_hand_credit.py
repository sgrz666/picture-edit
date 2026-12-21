"""Face/hand-only signals for the five-arm pilot. No whole-image advantage enters here."""
from __future__ import annotations

import math
import torch

from .advantage import regional_advantages

ATTRIBUTES = {
    "face": {"identity": .40, "structure": .25, "detail": .15, "cosine": .20},
    "hand": {"topology": .30, "wrist": .20, "shape": .20, "texture": .10, "gesture": .20},
    "interaction": {"contact": 1.},
}
ARMS = ("A", "B", "C", "D", "E")


def schedule():
    return ("near", "near", "full", "near", "near", "full", "near", "full", "near", "near")


def kind(name):
    part = name.split(":")[-1]
    if part in ("left_hand", "right_hand"):
        return "hand"
    return part


def fuse(channels, category, *, minimum=4, floor=.05):
    """Z-score each channel separately. Never promote a specialist to the sole judge."""
    shares = ATTRIBUTES[category]
    if set(channels) != set(shares):
        raise ValueError("Mismatched face/hand attributes")
    data = torch.stack([channels[k] for k in shares], dim=1).float()
    if torch.isinf(data).any():
        raise ValueError("Infinite local score")
    # Keep cosine std_floor on its original scale. Z scores are invariant to this mapping.
    z, stats = regional_advantages(data, min_valid=minimum, std_floor=floor)
    main = torch.zeros(len(data), dtype=torch.bool)
    mixed = torch.zeros(len(data))
    for col, (name, w) in enumerate(shares.items()):
        if not stats["active_regions"][col]:
            continue
        mixed += z[:,col] * w
        if name not in ("cosine", "gesture"):
            main |= data[:,col].isfinite()
    mixed = mixed.masked_fill(~main, 0.)
    return mixed, dict(stats, active=bool(mixed.abs().max() > 1e-6), names=list(shares))


def allocate(ids, masks, advantage, arm, *, protected=None):
    """Remove conflicts, partition overlapping support, then distribute each candidate's budget."""
    if arm not in ARMS or len(ids) != masks.shape[1] or advantage.shape != masks.shape[:2]:
        raise ValueError("Invalid arm or slot layout")
    if not advantage.isfinite().all() or not ((masks >= 0) & (masks <= 1)).all():
        raise ValueError("Nonfinite credit or invalid mask")
    categories = [kind(i) for i in ids]
    allowed = {"B": {"face"}, "C": {"hand","interaction"}}.get(arm, set(ATTRIBUTES))
    allowed_slots = torch.tensor([k in allowed for k in categories], device=masks.device)
    support = masks.float() * (allowed_slots & (advantage.abs() > 1e-6)).unsqueeze(-1)
    if protected is not None:
        support = support.masked_fill(protected[:, None, :] & (advantage > 0).unsqueeze(-1), 0.)
    pos = ((advantage > 0).unsqueeze(-1) & (support > 0)).any(1)
    neg = ((advantage < 0).unsqueeze(-1) & (support > 0)).any(1)
    support.masked_fill_((pos & neg)[:,None], 0.)
    support /= support.sum(1, keepdim=True).clamp_min(1.)
    weights = torch.zeros_like(advantage, dtype=torch.float32)
    for i, present in enumerate((support.sum(-1)>0).tolist()):
        slots = {k: [j for j,c in enumerate(categories) if c==k and present[j]] for k in ATTRIBUTES}
        face, hands, contact = slots.values()
        if face:
            budget = .5 if hands or contact else 1.
            weights[i,face] = budget / len(face)
        hand_budget = .5 if face else 1.
        if contact:
            fraction = .2 if hands else 1.
            weights[i,contact] = hand_budget * fraction / len(contact)
            hand_budget *= 1. - fraction
        owners = {ids[j].split(":")[0] for j in hands}
        for owner in owners:
            cols = [j for j in hands if ids[j].split(":")[0] == owner]
            weights[i,cols] = hand_budget / (len(owners)*len(cols))
    return support, weights


def channels_for_candidate(detail, targets, hw, region):
    from .study_pose import _match_people, _read_people
    from ..qwen21_full.region_rewards import pose_metrics
    people = _read_people(detail["pose_detections"]["people"], hw)
    matched, _ = _match_people(targets, people, math.hypot(*hw))
    evidence = detail["global_details"]
    result = {}
    for row in detail["critique"]["data"]["regions"]:
        name = row["region_id"]
        category = kind(name)
        if category not in ATTRIBUTES:
            continue
        scores = {}
        reason = detail["region_eligibility"].get(name)
        if reason == "missing_abnormal":
            scores = {k:0. for k in ATTRIBUTES[category]}
        elif row["evaluable"] and row["confidence"] >= region.min_confidence:
            for attr, val in (row.get("attributes") or {}).items():
                raw = (row.get("attributes_raw") or {}).get(attr)
                if raw and raw["confidence"] >= region.min_confidence:
                    scores[attr] = val
            if category in ("face","hand"):
                pid = row["person_id"]
                slot = int(pid[1:]) - 1
                if category == "face" and evidence["identity_states"].get(pid)=="observed":
                    cosine = evidence["id_cosine"][slot]
                    if cosine is not None and math.isfinite(cosine) and -1 <= cosine <= 1:
                        scores["cosine"] = (cosine+1.)/2.
                if category == "hand" and matched[slot] is not None:
                    target, pred = targets[slot], people[matched[slot]]
                    metrics = pose_metrics(target.wholebody,target.wholebody_valid,
                                           pred.wholebody,pred.wholebody_valid,hw)
                    scores["gesture"] = metrics[row["body_part"]]["gesture_reward"]
        result[name] = scores
    return result


def compile_credit(ids, raw_scores, details, targets, hw, region, severe, failed):
    rows = [channels_for_candidate(d, targets, hw, region) for d in details]
    advantage = torch.zeros_like(raw_scores)
    audit = {}
    for j, name in enumerate(ids):
        category = kind(name)
        if category not in ATTRIBUTES:
            continue
        columns = {}
        for attr in ATTRIBUTES[category]:
            values = [r.get(name,{}).get(attr) for r in rows]
            v = torch.tensor([math.nan if x is None else x for x in values])
            columns[attr] = v.masked_fill(~raw_scores[:,j].isfinite(), math.nan)
        a, stats = fuse(columns, category, minimum=region.min_valid, floor=region.std_floor)
        # Preserve absolute failures even when all examples in a group look poor.
        unsafe = severe[:,j] | failed | (raw_scores[:,j] <= .25)
        a = torch.where(unsafe,a.clamp_max(0),a)
        advantage[:,j] = a
        audit[name] = dict(stats, active=bool((a.abs()>1e-6).any()), advantages=a.tolist())
    return advantage, audit, rows
