"""Global-ID-conditioned Perceiver Identity Resampler (person-isolated, no cross-person attention)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import FaceIDConfig


class _PerceiverBlock(nn.Module):
    """Perceiver cross-attention + FFN block inspired by PuLID IDFormer & UniPortrait Resampler."""

    def __init__(self, width: int, heads: int, ff_mult: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.norm_ctx = nn.LayerNorm(width)
        self.norm_lat = nn.LayerNorm(width)
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_kv = nn.Linear(width, width * 2, bias=False)
        self.to_out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * ff_mult, bias=False),
            nn.GELU(),
            nn.Linear(width * ff_mult, width, bias=False),
        )

    def forward(self, context: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        # context: [N, L_ctx, W], latents: [N, L_q, W]
        ctx_n = self.norm_ctx(context)
        lat_n = self.norm_lat(latents)
        n, l_q, _ = lat_n.shape
        q = self.to_q(lat_n).view(n, l_q, self.heads, self.head_dim).transpose(1, 2)
        kv_in = torch.cat((ctx_n, lat_n), dim=1)
        k, v = self.to_kv(kv_in).chunk(2, dim=-1)
        k = k.view(n, -1, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(n, -1, self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attended = attended.transpose(1, 2).reshape(n, l_q, -1)
        latents = latents + self.to_out(attended)
        return latents + self.ff(latents)


class IdentityResampler(nn.Module):
    """Maps per-person (Global ID [512], Penultimate Local ID [L, 512]) -> [B, P, 32, 1024].

    Weights are shared across persons A/B, while computation is strictly person-isolated
    (flattened along batch axis B*P so person A and person B tokens never attend to each other).
    """

    def __init__(self, config: FaceIDConfig):
        super().__init__()
        self.config = config
        w = config.resampler_width
        self.base_queries = nn.Parameter(torch.randn(1, config.num_id_tokens, w) / math.sqrt(w))

        # Global ID modulates learnable identity queries (AdaLN-style scale/shift)
        self.global_query_mod = nn.Sequential(
            nn.LayerNorm(config.global_id_dim),
            nn.Linear(config.global_id_dim, w),
            nn.GELU(),
            nn.Linear(w, w * 2),
        )
        # Global ID also projects to compact global identity context tokens
        self.global_context_proj = nn.Sequential(
            nn.LayerNorm(config.global_id_dim),
            nn.Linear(config.global_id_dim, w),
            nn.GELU(),
            nn.Linear(w, w * config.num_global_context_tokens),
        )
        # Penultimate spatial identity features (e.g. 512x7x7 -> 49x512)
        self.local_proj = nn.Sequential(
            nn.LayerNorm(config.local_feature_dim),
            nn.Linear(config.local_feature_dim, w),
            nn.GELU(),
            nn.Linear(w, w),
            nn.LayerNorm(w),
        )
        self.blocks = nn.ModuleList(
            _PerceiverBlock(w, config.resampler_heads, config.resampler_ff_mult)
            for _ in range(config.resampler_depth)
        )
        self.out_norm = nn.LayerNorm(w)

    def forward(
        self,
        global_id: torch.Tensor,
        local_features: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (id_tokens [B, P, num_id_tokens, width], id_valid [B, P])."""
        if global_id.ndim != 3 or local_features.ndim != 4 or valid.ndim != 2:
            raise ValueError('IdentityResampler expects global_id [B,P,Dg], local [B,P,L,Dl], valid [B,P]')
        b, p, d_g = global_id.shape
        if d_g != self.config.global_id_dim or local_features.shape[-1] != self.config.local_feature_dim:
            raise ValueError('Input identity feature dimension differs from FaceIDConfig')
        if local_features.shape[:2] != (b, p) or valid.shape != (b, p):
            raise ValueError('Mismatched [B, P] batch/person dimensions in IdentityResampler')

        # Flatten (B, P) -> (B*P) so every person is processed with strict isolation.
        bp = b * p
        g_flat = global_id.float().reshape(bp, d_g)
        l_flat = local_features.float().reshape(bp, local_features.shape[2], self.config.local_feature_dim)
        v_flat = valid.reshape(bp)

        mod = self.global_query_mod(g_flat)
        scale, shift = mod.chunk(2, dim=-1)
        latents = self.base_queries.expand(bp, -1, -1) * (1.0 + scale[:, None, :]) + shift[:, None, :]

        global_ctx = self.global_context_proj(g_flat).reshape(bp, self.config.num_global_context_tokens, self.config.resampler_width)
        local_ctx = self.local_proj(l_flat)
        context = torch.cat((global_ctx, local_ctx), dim=1)

        for block in self.blocks:
            latents = block(context, latents)
        tokens = self.out_norm(latents) * v_flat[:, None, None].to(latents.dtype)
        return tokens.reshape(b, p, self.config.num_id_tokens, self.config.resampler_width), valid
