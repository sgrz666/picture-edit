"""The finite-pair conditional Flow Matching regressor."""

import numpy as np
import torch
from torch import nn


class VelocityMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, dim),
        )

    def forward(self, x, t):
        return self.net(torch.cat((x, t.reshape(-1, 1)), dim=1))


def fit_model(x0, x1, *, seed, steps, batch_size=256, learning_rate=0.001, device="cpu"):
    """Train on fixed target samples, with optional fresh Gaussian sources."""
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    device = torch.device(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    if x0 is None:
        source_gen = torch.Generator(device=device).manual_seed(seed ^ 0xB2D017)
    else:
        x0 = torch.as_tensor(x0, dtype=torch.float32, device=device)
    x1 = torch.as_tensor(x1, dtype=torch.float32, device=device)
    model = VelocityMLP(x1.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=learning_rate * 0.1,
    )
    losses = []
    history = []
    for step in range(1, steps + 1):
        idx = torch.randint(len(x1), (batch_size,), generator=gen, device=device)
        t = torch.rand(batch_size, 1, generator=gen, device=device)
        source = (torch.randn((batch_size, x1.shape[1]), generator=source_gen, device=device)
                  if x0 is None else x0[idx])
        target = x1[idx] - source
        xt = source + t * target
        residual = model(xt, t) - target
        loss = residual.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
        if step % 100 == 0 or step == steps:
            history.append({"step": step, "minibatch_raw_mse": float(np.mean(losses))})
            losses.clear()
    return model.eval(), history


def model_field(model, with_divergence=False):
    """Adapt a model to the batched NumPy ODE field; optionally return trace."""
    params = next(model.parameters())

    def evaluate(x, t):
        x = torch.as_tensor(np.ascontiguousarray(x), dtype=params.dtype, device=params.device)
        time = torch.full((len(x), 1), t, dtype=x.dtype, device=x.device)
        if not with_divergence:
            with torch.inference_mode():
                return model(x, time).cpu().numpy()
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            value = model(x, time)
            div = torch.zeros(len(x), dtype=x.dtype, device=x.device)
            for axis in range(x.shape[1]):
                (partial,) = torch.autograd.grad(
                    value[:, axis].sum(), x, retain_graph=axis + 1 < x.shape[1],
                )
                div += partial[:, axis]
        return value.detach().cpu().numpy(), div.detach().cpu().numpy()

    return evaluate
