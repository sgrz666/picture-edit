"""CPU arithmetic audit at the reported prompt/group counts. No Qwen weights or real rewards."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pose_control.qwen21_semantic_rl.edit_nft import EditRecipe, _candidate_loss, advantages, edit_loss
from src.pose_control.qwen21_semantic_rl.nft_regions import RegionScores, prepare_regions


def _audit_spatial_family(seed: int) -> dict:
    """Verify multi-prompt gradient accumulation equivalence for spatial, joint, and staged NFT."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    results = {}
    configs = {
        "spatial_pilot_8x8x4": EditRecipe.pilot("spatial"),
        "joint_pilot_8x8x4": EditRecipe.pilot("joint", global_share=0.35),
        "joint_staged_pilot_8x8x4": EditRecipe.pilot("joint", global_share=0.35, stage_weighting="phase_credit"),
    }
    sigmas = torch.linspace(1.0, 0.0, 41).tolist()
    region_ids = ("p1:face", "p1:right_hand")
    for label, cfg in configs.items():
        p_cnt, c_cnt, k = cfg.prompts, cfg.candidates, cfg.times
        scores_mat = torch.randn(p_cnt, c_cnt, generator=rng)
        adv_global = advantages(scores_mat)
        valid_1d = torch.tensor([1.0, 1.0, 0.5, 1.0, 1.0, 0.0])
        masks_base = torch.tensor([
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ])
        groups = []
        for pi in range(p_cnt):
            seeds = tuple(range(pi * c_cnt, (pi + 1) * c_cnt))
            reg_adv = torch.randn(c_cnt, 2, generator=rng)
            reg_adv[0] = torch.tensor([0.8, -0.8])
            rs = RegionScores(seeds, region_ids, masks_base.expand(c_cnt, -1, -1).clone(), reg_adv)
            prep = prepare_regions(rs, seeds, valid_1d, cfg.arm)
            clean = torch.randn(c_cnt, 6, 2, generator=rng)
            t_idx = [5, 15, 25, 35][:k]
            noises = [torch.randn(c_cnt, 6, 2, generator=rng) for _ in t_idx]
            groups.append((prep, clean, t_idx, noises))

        scale_dense = torch.tensor(0.23, requires_grad=True)
        scale_accum = torch.tensor(0.23, requires_grad=True)
        count = p_cnt * c_cnt * k
        dense_terms = []
        accum_loss = 0.0
        for pi, (prep, clean, t_idx, noises) in enumerate(groups):
            valid_2d = valid_1d.reshape(1, -1)
            for ci in range(c_cnt):
                local = (
                    prep.masks[ci:ci + 1],
                    prep.advantages[ci:ci + 1],
                    prep.weights[ci:ci + 1],
                    prep.reserved[ci:ci + 1],
                )
                g_adv = adv_global[pi, ci:ci + 1]
                for ti, eps in zip(t_idx, noises, strict=True):
                    t = sigmas[ti]
                    x = (1.0 - t) * clean[ci:ci + 1] + t * eps[ci:ci + 1]
                    old, ref = 0.17 * x, 0.12 * x
                    d_loss = _candidate_loss(
                        scale_dense * x, old, ref, x, clean[ci:ci + 1], t, g_adv, valid_2d, cfg, local,
                        sigmas=sigmas, region_ids=region_ids,
                    )
                    dense_terms.append(d_loss)
                    a_loss = _candidate_loss(
                        scale_accum * x, old, ref, x, clean[ci:ci + 1], t, g_adv, valid_2d, cfg, local,
                        sigmas=sigmas, region_ids=region_ids,
                    ) / count
                    a_loss.backward()
                    accum_loss += float(a_loss.detach())
        dense_total = torch.stack(dense_terms).mean()
        dense_grad = torch.autograd.grad(dense_total, scale_dense)[0]
        torch.testing.assert_close(scale_accum.grad, dense_grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(accum_loss, dense_total.item(), rtol=1e-6, atol=1e-7)
        results[label] = {
            "sample_time_pairs": count,
            "max_abs_loss_difference": abs(accum_loss - dense_total.item()),
            "max_abs_gradient_difference": abs(float(scale_accum.grad.item() - dense_grad.item())),
        }
    return results


def audit(seed=20261225):
    cfg = EditRecipe()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # Four scalar tokens per example keep the full-batch oracle small enough for a laptop.
    n = cfg.prompts * cfg.candidates
    k = cfg.times
    max_loss = max_grad = 0.
    for _ in range(cfg.updates):
        scores = torch.randn(cfg.prompts, cfg.candidates, generator=rng)
        adv = advantages(scores).flatten().repeat_interleave(k)
        positions = torch.rand((n, cfg.steps), generator=rng).argsort(1)[:, :k]
        t = (1. - positions.float() / cfg.steps).reshape(-1, 1, 1)
        clean = torch.randn(n, 4, 1, generator=rng).repeat_interleave(k, dim=0)
        x = (1-t) * clean + t * torch.randn(clean.shape, generator=rng)
        old, ref = .17 * x, .12 * x
        mask = torch.tensor([1., .75, .5, 0.]).expand(n*k, -1)
        scale = torch.tensor(.19, requires_grad=True)

        def part(s):
            return edit_loss(scale*x[s], old[s], ref[s], x[s], clean[s], t[s], adv[s], mask[s], cfg)

        dense = part(slice(None))
        expected = torch.autograd.grad(dense, scale)[0]
        # Accumulate by prompt, preserving the single global reward normalization.
        streamed = 0.
        width = cfg.candidates * k
        for begin in range(0, n*k, width):
            loss = part(slice(begin, begin+width)) / cfg.prompts
            loss.backward()
            streamed += float(loss.detach())
        torch.testing.assert_close(scale.grad, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(streamed, dense.item(), rtol=1e-6, atol=1e-7)
        max_loss = max(max_loss, abs(streamed - dense.item()))
        max_grad = max(max_grad, abs((scale.grad - expected).item()))
    return {"mode": "synthetic_cpu_arithmetic_only", "seed": seed, "recipe": asdict(cfg),
            "synthetic_endpoints": n * cfg.updates, "sample_time_pairs": n * k * cfg.updates,
            "max_abs_loss_difference": max_loss, "max_abs_gradient_difference": max_grad,
            "spatial_and_joint_checks": _audit_spatial_family(seed + 1)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), indent=2))
