"""Fixed-probe divergence for the high-dimensional reverse ODE."""

import numpy as np
import torch


def hutchinson_field(model, rng, sample_count, dim, probe_count=2):
    parameter = next(model.parameters())
    signs = 2 * rng.integers(0, 2, size=(probe_count, sample_count, dim)) - 1
    probes = torch.as_tensor(signs, dtype=parameter.dtype, device=parameter.device)

    def evaluate(x, t):
        with torch.enable_grad():
            position = torch.tensor(x, dtype=parameter.dtype, device=parameter.device, requires_grad=True)
            time = torch.full((len(position), 1), t, dtype=position.dtype, device=position.device)
            velocity = model(position, time)
            if velocity.shape != probes.shape[1:]:
                raise ValueError("Each trajectory must retain its own fixed probes")
            trace = torch.zeros(len(position), dtype=position.dtype, device=position.device)
            for index, probe in enumerate(probes):
                (vjp,) = torch.autograd.grad(
                    velocity, position, probe, retain_graph=index + 1 < len(probes),
                )
                trace += torch.sum(vjp * probe, dim=1)
        return velocity.detach().cpu().numpy(), (trace / len(probes)).cpu().numpy()

    return evaluate
