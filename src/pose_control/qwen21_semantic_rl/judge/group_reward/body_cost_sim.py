"""Auditable offline simulation of localized body-defect cost on frozen group reviews.

Strictly read-only diagnostic tool: verifies saved artifact SHA256 bindings, never mutates
saved group files or model weights, and never bypasses independent group human calibration.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from ...category_credit import activate_cost, category_weights
from ...config import RLConfigSpec, RegionConfigSpec, sha256_bytes, sha256_json
from ...regions import _TOKEN_PX, body_defect_region
from ...spatial_loss import spatial_policy_loss
from ..schema import ANATOMY_ERRORS

BODY_COST_SIM_SCHEMA = "group_body_cost_offline_sim_v1"

_DEFAULT_CATEGORY_WEIGHTS = {
    "hand": 0.45,
    "face": 0.20,
    "interaction": 0.20,
    "anatomy": 0.15,
}


def _gradient_summary(grad: torch.Tensor, mask: torch.Tensor) -> dict[str, float | int | None]:
    inside = mask > 0
    outside = ~inside
    in_count = int(inside.sum().item())
    out_count = int(outside.sum().item())
    in_vals = grad[inside] if in_count else None
    out_vals = grad[outside] if out_count else None
    return {
        "defect_token_count": in_count,
        "defect_grad_sum": float(in_vals.sum().item()) if in_vals is not None else 0.0,
        "defect_grad_mean": float(in_vals.mean().item()) if in_vals is not None else None,
        "defect_reinforcing_tokens": int((in_vals < 0).sum().item()) if in_vals is not None else 0,
        "defect_penalizing_tokens": int((in_vals > 0).sum().item()) if in_vals is not None else 0,
        "outside_token_count": out_count,
        "outside_grad_sum": float(out_vals.sum().item()) if out_vals is not None else 0.0,
        "outside_grad_mean": float(out_vals.mean().item()) if out_vals is not None else None,
    }


def _body_errors_for_row(row: dict[str, Any], *, include_missing_abnormal_body: bool) -> list[str]:
    errors = [row["error_type"]]
    group_err = row.get("group_error_type")
    if isinstance(group_err, str) and group_err not in errors:
        errors.append(group_err)
    if (
        include_missing_abnormal_body
        and row.get("visibility") == "missing_abnormal"
        and not ANATOMY_ERRORS.intersection(errors)
    ):
        # Diagnostic mapping only: exposes body defects reported as generic `missing_abnormal`
        # instead of an explicit ANATOMY_ERRORS tag (e.g. `missing_leg`).
        errors.append("missing_leg")
    return errors


def simulate_localized_body_cost(
    group_dir: Path,
    *,
    region_cfg: RegionConfigSpec | None = None,
    rl_cfg: RLConfigSpec | None = None,
    global_advantages: Sequence[float] | None = None,
    anatomy_weight: float = 0.15,
    include_missing_abnormal_body: bool = False,
) -> dict[str, Any]:
    """Simulate localized body cost and token gradient signs on a frozen verified group.

    Parameters
    ----------
    group_dir:
        Path to a saved group directory containing `credit.json`, `credit.pt`,
        `private/candidate_mapping.json`, and `judge_results/metrics.json`.
    include_missing_abnormal_body:
        When False (default), enforces strict `ANATOMY_ERRORS` tags matching `regions.py`.
        When True, additionally maps body rows with `visibility == "missing_abnormal"` and
        a localized box so offline audits can quantify schema-tag gaps without altering
        production scoring rules.
    """
    gdir = Path(group_dir)
    credit_json_bytes = (gdir / "credit.json").read_bytes()
    credit_pt_bytes = (gdir / "credit.pt").read_bytes()
    metrics_bytes = (gdir / "judge_results" / "metrics.json").read_bytes()
    mapping_bytes = (gdir / "private" / "candidate_mapping.json").read_bytes()

    credit = json.loads(credit_json_bytes)
    metrics = json.loads(metrics_bytes)
    mapping = json.loads(mapping_bytes)

    if sha256_bytes(credit_pt_bytes) != credit["credit_sha256"]:
        raise ValueError("Saved credit.pt SHA256 mismatch")
    if (
        metrics.get("status") != "ok"
        or credit.get("policy_version") != metrics.get("policy_version")
        or credit.get("policy_version") != mapping.get("policy_version")
        or credit.get("group_id") != metrics.get("group_id")
    ):
        raise ValueError("Frozen group artifacts failed policy/status binding check")

    tensors = torch.load(BytesIO(credit_pt_bytes), map_location="cpu", weights_only=True)
    hw = tuple(credit["hw"])
    region_ids = list(credit["region_ids"])
    num_candidates = len(credit["candidates"])
    if num_candidates != tensors["masks"].shape[0]:
        raise ValueError("Candidate count mismatch between credit.json and credit.pt")

    base_region_cfg = replace(region_cfg or RegionConfigSpec(), credit_protocol="localized_body")
    base_rl_cfg = rl_cfg or RLConfigSpec()
    if global_advantages is None:
        g_adv = torch.zeros(num_candidates, dtype=torch.float32)
    else:
        if len(global_advantages) != num_candidates:
            raise ValueError("global_advantages length must match candidate count")
        g_adv = torch.tensor(list(global_advantages), dtype=torch.float32)

    base_masks = tensors["masks"].to(torch.float32)
    base_scores = tensors["scores"].to(torch.float32)
    base_adv = torch.tensor(credit["advantage"], dtype=torch.float32)
    base_severe = tensors.get("severe_regions")
    if base_severe is None:
        base_severe = torch.zeros_like(base_adv, dtype=torch.bool)
    base_protected = tensors.get("severe_tokens")
    if base_protected is None:
        base_protected = torch.zeros((num_candidates, base_masks.shape[-1]), dtype=torch.bool)

    sim_names = [
        rid + "_defect" if rid.endswith(":body") else rid
        for rid in region_ids
    ]
    sim_masks = base_masks.clone()
    sim_scores = base_scores.clone()
    sim_adv = base_adv.clone()
    sim_severe = base_severe.clone()
    sim_protected = base_protected.clone()

    cand_reasons: list[dict[str, str]] = []
    body_token_masks = torch.zeros((num_candidates, base_masks.shape[-1]), dtype=torch.float32)
    body_diagnostics: list[dict[str, Any]] = []

    anon_by_idx = {entry["true_index"]: cid for cid, entry in mapping["mapping"].items()}
    seed_by_idx = {entry["true_index"]: entry.get("seed") for entry in mapping["mapping"].values()}

    for i, cand in enumerate(credit["candidates"]):
        reasons = dict(cand["region_eligibility"])
        critique_data = (cand.get("critique") or {}).get("data") or {}
        row_by_id = {r["region_id"]: r for r in critique_data.get("regions", [])}
        ref_by_id = cand.get("reference_regions") or {}
        cand_body_rows: list[dict[str, Any]] = []

        for j, rid in enumerate(region_ids):
            if not rid.endswith(":body"):
                continue
            sim_rid = sim_names[j]
            row = row_by_id.get(rid)
            ref = ref_by_id.get(rid, {})
            pixels = np.zeros(hw, dtype=np.float32)
            if row is None or not row.get("evaluable"):
                score_val, reason = float("nan"), "anatomy_unassessable"
            elif row.get("error_type") == "none" and (row.get("score") is not None and row["score"] <= 1):
                score_val, reason = float("nan"), "anatomy_unassessable"
            else:
                errors = _body_errors_for_row(row, include_missing_abnormal_body=include_missing_abnormal_body)
                box = None if row.get("bbox_imputed_from_anchor") else row.get("bbox")
                score_val, reason = body_defect_region(ref, box, errors, pixels=pixels, cfg=base_region_cfg)

            tok_mask = F.avg_pool2d(torch.from_numpy(pixels)[None, None], _TOKEN_PX).flatten()
            sim_scores[i, j] = score_val
            reasons.pop(rid, None)
            reasons[sim_rid] = reason
            if reason == "localized_body_defect":
                sim_masks[i, j] = tok_mask
                sim_severe[i, j] = True
                sim_protected[i] = sim_protected[i] | (tok_mask > 0)
                body_token_masks[i] = torch.maximum(body_token_masks[i], tok_mask)
            else:
                sim_masks[i, j] = 0.0
            cand_body_rows.append(
                {
                    "region_id": sim_rid,
                    "raw_error_type": None if row is None else row.get("error_type"),
                    "group_error_type": None if row is None else row.get("group_error_type"),
                    "visibility": None if row is None else row.get("visibility"),
                    "bbox": None if row is None else row.get("bbox"),
                    "reason": reason,
                    "active_defect_tokens": int((tok_mask > 0).sum().item()),
                }
            )
        cand_reasons.append(reasons)
        body_diagnostics.append(
            {
                "candidate_index": i,
                "candidate_id": anon_by_idx.get(i, cand["candidate_id"]),
                "seed": cand.get("seed") if cand.get("seed") is not None else seed_by_idx.get(i),
                "global_advantage": float(g_adv[i].item()),
                "body_regions": cand_body_rows,
            }
        )

    sim_stats = {
        "active_regions": list(credit["region_statistics"]["active_regions"]),
    }

    class _CreditView:
        def __init__(self, masks, scores, reasons):
            self.masks = masks
            self.scores = scores
            self.reasons = reasons

    credit_views = [_CreditView(sim_masks[i], sim_scores[i], cand_reasons[i]) for i in range(num_candidates)]
    sim_cat_weights = dict(_DEFAULT_CATEGORY_WEIGHTS)
    if anatomy_weight != _DEFAULT_CATEGORY_WEIGHTS["anatomy"]:
        if not 0.0 < anatomy_weight < 1.0:
            raise ValueError("anatomy_weight must lie in (0, 1)")
        scale = (1.0 - anatomy_weight) / (1.0 - _DEFAULT_CATEGORY_WEIGHTS["anatomy"])
        for k in ("hand", "face", "interaction"):
            sim_cat_weights[k] = round(_DEFAULT_CATEGORY_WEIGHTS[k] * scale, 6)
        sim_cat_weights["anatomy"] = float(anatomy_weight)

    sim_rl_cfg = replace(base_rl_cfg, category_weights=sim_cat_weights)
    cfg_stub = type("_CfgStub", (), {"region": base_region_cfg, "rl": sim_rl_cfg})()
    activate_cost(sim_names, credit_views, sim_adv, sim_stats, cfg_stub)

    # Probe actual d(loss)/d(log_prob) under both current `separated` and simulated `localized_body`.
    delta_sep = torch.zeros((num_candidates, base_masks.shape[-1]), dtype=torch.float32, requires_grad=True)
    r_sep, g_sep = spatial_policy_loss(
        delta_sep,
        torch.zeros_like(delta_sep),
        base_masks,
        base_adv,
        g_adv,
        cfg=base_rl_cfg,
        severe_regions=base_severe,
        severe_tokens=base_protected,
        region_ids=tuple(region_ids),
    )
    (grad_sep,) = torch.autograd.grad(base_rl_cfg.lambda_region * r_sep + base_rl_cfg.lambda_global * g_sep, delta_sep)

    delta_sim = torch.zeros((num_candidates, sim_masks.shape[-1]), dtype=torch.float32, requires_grad=True)
    sim_loss_diag: dict[str, Any] = {}
    r_sim, g_sim = spatial_policy_loss(
        delta_sim,
        torch.zeros_like(delta_sim),
        sim_masks,
        sim_adv,
        g_adv,
        cfg=sim_rl_cfg,
        severe_regions=sim_severe,
        severe_tokens=sim_protected,
        region_ids=tuple(sim_names),
        diagnostics=sim_loss_diag,
    )
    (grad_sim,) = torch.autograd.grad(sim_rl_cfg.lambda_region * r_sim + sim_rl_cfg.lambda_global * g_sim, delta_sim)

    anatomy_costs = sim_loss_diag["anatomy_cost"].tolist()
    sim_cat_w = category_weights(sim_masks.sum(-1), sim_names, sim_rl_cfg)

    for i, entry in enumerate(body_diagnostics):
        dmask = body_token_masks[i]
        entry["simulated_anatomy_cost"] = float(anatomy_costs[i])
        entry["simulated_protected_tokens"] = int(sim_protected[i].sum().item())
        entry["baseline_protected_tokens"] = int(base_protected[i].sum().item())
        entry["baseline_separated_grad"] = _gradient_summary(grad_sep[i].detach(), dmask)
        entry["simulated_localized_body_grad"] = _gradient_summary(grad_sim[i].detach(), dmask)
        entry["simulated_anatomy_weight_sum"] = float(
            sum(sim_cat_w[i, j].item() for j, n in enumerate(sim_names) if n.endswith(":body_defect"))
        )

    payload = {
        "schema": BODY_COST_SIM_SCHEMA,
        "offline_simulation_only": True,
        "requires_independent_group_calibration": True,
        "include_missing_abnormal_body": bool(include_missing_abnormal_body),
        "group_id": credit["group_id"],
        "policy_version": credit["policy_version"],
        "credit_sha256": credit["credit_sha256"],
        "credit_json_sha256": sha256_bytes(credit_json_bytes),
        "metrics_sha256": sha256_bytes(metrics_bytes),
        "mapping_sha256": sha256_bytes(mapping_bytes),
        "category_weights": sim_cat_weights,
        "active_body_regions": [
            n for n, on in zip(sim_names, sim_stats["active_regions"], strict=True) if n.endswith(":body_defect") and on
        ],
        "candidates": body_diagnostics,
    }
    payload["report_sha256"] = sha256_json(payload)
    return payload
