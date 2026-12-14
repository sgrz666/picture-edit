"""Fixed local loss budgets. Missing categories never donate mass to other categories."""

import torch

PARTS = {
    "left_hand": "hand",
    "right_hand": "hand",
    "face": "face",
    "interaction": "interaction",
    "body_defect": "anatomy",
}


def key(name):
    owner, part = name.split(":", 1)
    return owner, PARTS.get(part)


def category_weights(areas, names, cfg):
    """Mean over present owners, then normalized area powers within each owner."""
    if areas.ndim != 2 or areas.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("Missing or duplicate region IDs for category weighting")
    result = torch.zeros_like(areas)
    buckets = {}
    for j, name in enumerate(names):
        person, category = key(name)
        if category:
            buckets.setdefault(category, {}).setdefault(person, []).append(j)
    present = areas > 0
    for category, owners in buckets.items():
        amount = cfg.category_weights[category]
        counts = sum(present[:, indices].any(-1).long() for indices in owners.values()).clamp_min(1)
        for indices in owners.values():
            if category == "anatomy":
                # Fixed target denominator. Two people with defects cost twice as much as one.
                result[:, indices] = present[:, indices].to(areas.dtype) * (amount / len(owners))
                continue
            local = areas[:, indices]
            power = torch.where(local > 0, (local + cfg.spatialflow_tau).pow(cfg.spatialflow_beta), 0.0)
            denom = power.sum(-1, keepdim=True)
            result[:, indices] = amount * power / torch.where(denom > 0, denom, 1.0) / counts[:, None]
    return result


def activate_cost(names, credits, advantage, stats, cfg):
    """Only verified defect masks from localized_body may bypass group variance filtering."""
    costs = torch.zeros_like(advantage, dtype=torch.bool)
    for j, name in enumerate(names):
        if key(name)[1] != "anatomy":
            continue
        if cfg.region.credit_protocol != "localized_body":
            raise ValueError("Uncalibrated body cost")
        for i, credit in enumerate(credits):
            if credit.reasons.get(name) == "localized_body_defect":
                if credit.scores[j] != 0 or not credit.masks[j].any():
                    raise ValueError("Missing localized anatomy evidence")
                costs[i, j] = True
        stats["active_regions"][j] = bool(costs[:, j].any())
        advantage[:, j] = -costs[:, j].to(advantage.dtype)
    stats["anatomy_cost"] = costs.tolist()


def hand_diagnostics(critiques):
    """Report evidence coverage and ties; never perturb scores to force variation."""
    from .judge.schema import HAND_WEIGHTS

    by_hand = {}
    for result in critiques:
        if result.status != "ok":
            continue
        for row in result.data["regions"]:
            if row.get("hand_attributes") is not None:
                by_hand.setdefault(row["region_id"], []).append(row)
    return {
        name: dict(
            scored=len(rows),
            verified_counts={k: sum(r["hand_attributes"][k] is not None for r in rows) for k in HAND_WEIGHTS},
            integer_levels=len({r["score"] for r in rows}),
            effective_levels=len({round(r["score_value"], 8) for r in rows}),
        )
        for name, rows in by_hand.items()
    }


def coverage(names, scores, masks, cfg):
    weights = category_weights(masks.sum(-1), names, cfg)
    summary = {}
    for category, budget in cfg.category_weights.items():
        ids = [i for i, n in enumerate(names) if key(n)[1] == category]
        valid = scores[:, ids].isfinite()
        used = weights[:, ids].sum(-1)
        summary[category] = dict(
            budget=budget,
            slots=len(ids),
            scored=int(valid.sum()),
            scored_candidates=int(valid.any(-1).sum()),
            active_candidates=int((used > 0).sum()),
            candidates=len(scores),
            mean_used_weight=float(used.mean()),
        )
    return dict(
        categories=summary,
        region_weights=weights.tolist(),
        unused_weight=(1 - weights.sum(-1)).clamp_min(0).tolist(),
    )
