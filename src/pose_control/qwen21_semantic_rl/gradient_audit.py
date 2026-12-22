"""Opt-in LoRA gradient audit. The optimizer still sees only the original backward pass."""

from itertools import combinations
import math

import torch

from .spatial_loss import _clipped_policy


class GradientAudit:
    """Sum true weighted per-transition gradients on CPU before taking cosine similarities."""

    def __init__(self, parameters):
        self.parameters = tuple(parameters)
        self.sums = {}

    def add(self, name, loss):
        if not loss.requires_grad:
            return
        gradients = torch.autograd.grad(loss, self.parameters, retain_graph=True, allow_unused=True)
        total = self.sums.setdefault(name, [None] * len(gradients))
        for i, gradient in enumerate(gradients):
            if gradient is not None:
                value = gradient.detach().to(device="cpu", dtype=torch.float32)
                if total[i] is None:
                    total[i] = value.clone()
                else:
                    total[i].add_(value)

    def add_zero(self, name):
        self.sums.setdefault(name, [None] * len(self.parameters))

    def derive_group(self, group_name, member_names):
        total = [None] * len(self.parameters)
        for member in member_names:
            vecs = self.sums.get(member)
            if not vecs:
                continue
            for i, value in enumerate(vecs):
                if value is not None:
                    if total[i] is None:
                        total[i] = value.clone()
                    else:
                        total[i].add_(value)
        self.sums[group_name] = total

    def report(self):
        def dot(a, b):
            value = math.fsum(
                float(torch.dot(x.flatten(), y.flatten()))
                for x, y in zip(self.sums[a], self.sums[b], strict=True)
                if x is not None and y is not None
            )
            if not math.isfinite(value):
                raise RuntimeError("Nonfinite gradient diagnostic")
            return value

        norms = {name: math.sqrt(dot(name, name)) for name in self.sums}
        cosines = {}
        for a, b in combinations(norms, 2):
            cosine = None
            if min(norms[a], norms[b]) > 1e-12:
                cosine = max(-1.0, min(1.0, dot(a, b) / (norms[a] * norms[b])))
            cosines[f"{a} vs {b}"] = cosine
        return {"norms": norms, "cosines": cosines, "basis": "weighted_lora_loss_before_clip"}

    def transition(self, terms, batch, cfg, count):
        grouped = {}
        for name, value in zip(batch.region_ids, terms.contributions, strict=True):
            part = name.split(":")[-1]
            if part.endswith("_hand"):
                part = "hand"
            grouped[part] = grouped.get(part, 0.0) + value
        for part, value in grouped.items():
            self.add("regional/" + part, value * (cfg.lambda_region / count))
        self.add("global", terms.global_loss * (cfg.lambda_global / count))
        self.add("kl", terms.kl * (cfg.beta_kl / count))
        for name, values in batch.reward_probes.items():
            advantage = values[terms.candidate_index].to(terms.global_ratio)
            loss = _clipped_policy(terms.global_ratio, advantage, cfg.clip).mean()
            self.add("isolated/" + name, loss / count)
