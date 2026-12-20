"""Single-person residuals. No activation from Qwen enters StaticFaceID."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from third_party.faceid_v2.ip_face import ProjPlusModel
from third_party.faceid_v2.pulid import PerceiverAttentionCA
from ..native_faceid.attention import LowRankResidualHead
from ..native_faceid.contracts import DEFAULT_FACEID_LAYERS


@dataclass(frozen=True)
class Config:
    layers: tuple = DEFAULT_FACEID_LAYERS
    width: int = 512
    tokens: int = 16
    base: int = 4096
    rank: int = 64
    local_scale: float = 0.5
    gains: tuple = (1.0,) * 8
    sigma_min: float = 0.0
    sigma_max: float = 1.0

    def __post_init__(self):
        if (
            not self.layers
            or tuple(sorted(set(self.layers))) != self.layers
            or self.layers[0] < 0
            or len(self.gains) != len(self.layers)
            or self.width % 64
            or min(self.width, self.tokens, self.base, self.rank) <= 0
            or not 0 <= self.sigma_min < self.sigma_max <= 1
            or not all(math.isfinite(x) and x >= 0 for x in (*self.gains, self.local_scale))
        ):
            raise ValueError("Invalid static ID configuration")


@dataclass(frozen=True)
class Writes:
    indices: torch.Tensor
    deltas: tuple


class StaticFaceID(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        w = config.width
        self.fusion = ProjPlusModel(w, 512, 512, config.tokens)
        self.position = nn.Sequential(nn.Linear(10, w), nn.SiLU(), nn.Linear(w, w))
        self.spatial = PerceiverAttentionCA(dim=w, kv_dim=w, heads=w // 64, dim_head=64)
        self.project = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, config.base, bias=False))
        self.heads = nn.ModuleList(LowRankResidualHead(config.base, config.rank) for _ in config.layers)

    def forward(self, identity, local, mask, hw):
        if (
            identity.shape != (1, 512)
            or local.shape != (1, 49, 512)
            or mask.shape != (1, math.prod(hw))
            or len(hw) != 2
            or not all(torch.isfinite(t).all() for t in (identity, local, mask))
            or not ((mask >= 0) & (mask <= 1)).all()
        ):
            raise ValueError("Expected finite single-person ArcFace features and token coverage")
        idx = torch.where(mask[0] > 0)[0]
        if idx.numel() == 0:
            raise ValueError("Empty target face support")
        xy = torch.stack((idx % hw[1], idx // hw[1]), -1).float()
        span = xy.amax(0) - xy.amin(0) + 1
        xy = 2 * (xy - xy.amin(0) + 0.5) / span - 1
        p = math.pi * xy
        coords = torch.cat((xy, p.sin(), p.cos(), (2 * p).sin(), (2 * p).cos()), -1)
        tokens = self.fusion(identity.float(), local.float(), shortcut=True, scale=self.config.local_scale)
        spatial = self.spatial(tokens, self.position(coords)[None])
        features = self.project(spatial)
        soft = mask[:, idx, None].float()
        return Writes(idx, tuple(head(features) * soft * g for head, g in zip(self.heads, self.config.gains)))


class StaticWriter:
    """Only add to attention outputs. No Q/K capture, pre-hooks or dynamic scaling."""

    def __init__(self, model, cfg):
        if (
            not model.config.causal_condition
            or model.inner_dim != cfg.base
            or cfg.layers[-1] >= len(model.transformer_blocks)
            or any(
                hasattr(model, k)
                for k in (
                    "_static_writer",
                    "_native_v62_execution",
                    "native_faceid_adapter",
                    "contact_hand_adapter",
                )
            )
        ):
            raise ValueError("A clean causal Qwen transformer is required")
        self.config = cfg
        self.active = ContextVar("static_writes", default=None)
        self.handles = []
        model._static_writer = self
        for i, layer in enumerate(cfg.layers):
            self.handles.append(
                model.transformer_blocks[layer].attn.register_forward_hook(partial(self._inject, i))
            )

    def _inject(self, i, module, args, output):
        writes = self.active.get()
        if writes is None:
            return output
        return output.index_add(1, writes.indices, writes.deltas[i].to(output.dtype))

    @contextmanager
    def _scope(self, writes):
        token = self.active.set(writes)
        try:
            yield
        finally:
            self.active.reset(token)

    def bind(self, writes, target_positions, sigma, strength=1.0):
        if not math.isfinite(strength) or strength < 0 or not 0 <= sigma <= 1:
            raise ValueError("Bad strength or unnormalized sigma")
        if not strength or writes is None or not self.config.sigma_min <= sigma <= self.config.sigma_max:
            return self._scope(None)
        if len(writes.deltas) != len(self.handles):
            raise ValueError("Layer count differs")
        return self._scope(
            Writes(target_positions[writes.indices], tuple(d * strength for d in writes.deltas))
        )

    def checkpoint(self, block, *args):
        # Capture the immutable writes, not the mutable state at backward time.
        saved = self.active.get()

        def run(*inputs):
            with self._scope(saved):
                return block(*inputs)

        return checkpoint(run, *args, use_reentrant=False)
