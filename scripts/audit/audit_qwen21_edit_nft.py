"""CPU arithmetic audit at the reported prompt/group counts. No Qwen weights or real rewards."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pose_control.qwen21_semantic_rl.edit_nft import EditRecipe, advantages, edit_loss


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
            "max_abs_loss_difference": max_loss, "max_abs_gradient_difference": max_grad}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), indent=2))
