"""Native-width Identity Attention (pre-RoPE Query, RMSNorm K/V, low-rank zero-up head, Semantic Gate)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import FaceIDConfig, PreparedFaceIDMemory


def _build_head_norm(mode: str, head_dim: int) -> nn.Module:
    if mode == 'rms_norm':
        return nn.RMSNorm(head_dim)
    if mode == 'layer_norm':
        return nn.LayerNorm(head_dim)
    if mode == 'none':
        return nn.Identity()
    raise ValueError(f'Unsupported head norm mode: {mode!r}')


class SemanticActivationGate(nn.Module):
    """Lightweight Query-level Semantic Activation Gate (clean-room implementation).

    Computes g_sem = sigmoid(MLP(Q_summary, ID_summary, sigma, layer_embedding)) in (0, 1).
    No global image min-max normalization and no implicit sampler step counters.
    Initialized near 1.0 via positive output bias so zero-init output heads govern initial residual.
    """

    def __init__(self, config: FaceIDConfig):
        super().__init__()
        self.config = config
        h_dim = config.semantic_gate_hidden_dim
        self.q_proj = nn.Linear(config.head_dim, h_dim)
        self.id_proj = nn.Linear(config.resampler_width, h_dim)
        self.layer_embedding = nn.Embedding(len(config.layers), h_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(h_dim * 3 + 1),
            nn.Linear(h_dim * 3 + 1, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, 1),
        )
        # Keep initial gate smooth and close to 1.0 (sigmoid(init_bias) ~ 0.924) while preserving
        # non-zero step-1 gradient flow into q_proj, id_proj, and layer_embedding.
        nn.init.normal_(self.mlp[-1].weight, std=1e-3)
        nn.init.constant_(self.mlp[-1].bias, float(config.semantic_gate_init_bias))

    def forward(
        self,
        q_sparse: torch.Tensor,          # [R, H, D]
        id_summary: torch.Tensor,        # [W]
        sigma: torch.Tensor,             # scalar float in [0, 1]
        layer_index: int,
    ) -> torch.Tensor:
        r = q_sparse.shape[0]
        q_sum = self.q_proj(q_sparse.float().mean(dim=1))                              # [R, H_g]
        id_sum = self.id_proj(id_summary.float()).unsqueeze(0).expand(r, -1)           # [R, H_g]
        l_emb = self.layer_embedding.weight[layer_index].unsqueeze(0).expand(r, -1)    # [R, H_g]
        t_feat = sigma.float().reshape(1, 1).expand(r, 1)                              # [R, 1]
        logits = self.mlp(torch.cat((q_sum, id_sum, l_emb, t_feat), dim=-1))           # [R, 1]
        return torch.sigmoid(logits)


class LowRankResidualHead(nn.Module):
    """Low-rank output projection: base_width -> rank -> base_width.

    Down projection uses standard Kaiming/normal init; Up projection is strictly zero-initialized.
    Never zero-initializes both matrices (preserves non-zero step-1 gradient flow).
    """

    def __init__(self, width: int, rank: int):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(width))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class NativeFaceIDAttention(nn.Module):
    """Sparse person-isolated identity cross-attention at native Qwen Attention width (H=32, D=128)."""

    def __init__(self, config: FaceIDConfig):
        super().__init__()
        self.config = config
        n_layers = len(config.layers)
        if config.share_kv_across_layers:
            self.k_proj = nn.Linear(config.resampler_width, config.base_width, bias=False)
            self.v_proj = nn.Linear(config.resampler_width, config.base_width, bias=False)
            self.k_norm = _build_head_norm(config.k_norm_mode, config.head_dim)
            self.v_norm = _build_head_norm(config.v_norm_mode, config.head_dim)
        else:
            self.k_proj = nn.ModuleList(
                nn.Linear(config.resampler_width, config.base_width, bias=False) for _ in range(n_layers)
            )
            self.v_proj = nn.ModuleList(
                nn.Linear(config.resampler_width, config.base_width, bias=False) for _ in range(n_layers)
            )
            self.k_norm = nn.ModuleList(_build_head_norm(config.k_norm_mode, config.head_dim) for _ in range(n_layers))
            self.v_norm = nn.ModuleList(_build_head_norm(config.v_norm_mode, config.head_dim) for _ in range(n_layers))

        self.output_heads = nn.ModuleList(
            LowRankResidualHead(config.base_width, config.output_rank) for _ in range(n_layers)
        )
        self.semantic_gate = SemanticActivationGate(config) if config.semantic_gate_enabled else None

    def project_kv(
        self,
        id_tokens: torch.Tensor,         # [B, P, T, W]
        layer_index: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project resampled ID tokens -> normalized [B, P, H, T, D] K/V banks (no RoPE)."""
        b, p, t, _ = id_tokens.shape
        h, d = self.config.base_heads, self.config.head_dim
        if self.config.share_kv_across_layers:
            k = self.k_proj(id_tokens).view(b, p, t, h, d)
            v = self.v_proj(id_tokens).view(b, p, t, h, d)
            k = self.k_norm(k).transpose(2, 3)  # [B, P, H, T, D]
            v = self.v_norm(v).transpose(2, 3)  # [B, P, H, T, D]
        else:
            if layer_index is None:
                raise ValueError('layer_index required when share_kv_across_layers=False')
            k = self.k_proj[layer_index](id_tokens).view(b, p, t, h, d)
            v = self.v_proj[layer_index](id_tokens).view(b, p, t, h, d)
            k = self.k_norm[layer_index](k).transpose(2, 3)
            v = self.v_norm[layer_index](v).transpose(2, 3)
        return k, v

    def forward(
        self,
        q_native_pre_rope: torch.Tensor,   # [B, N, H, D] post-QK-Norm, pre-RoPE target Query
        memory: PreparedFaceIDMemory,
        layer_index: int,
        sigma: torch.Tensor,               # [B] normalized sigma in [0, 1]
        *,
        strength: float | torch.Tensor = 1.0,
        return_person_deltas: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        """Sparse per-person gather -> independent SDPA -> semantic gate -> scatter add."""
        if q_native_pre_rope.ndim != 4:
            raise ValueError('q_native_pre_rope must be [B, N, H, D]')
        b, n, h, d = q_native_pre_rope.shape
        if h != self.config.base_heads or d != self.config.head_dim:
            raise ValueError(f'Native Query heads/dim {(h, d)} disagrees with FaceIDConfig {(self.config.base_heads, self.config.head_dim)}')
        if memory.id_tokens.shape[0] != b or memory.routing.person_weights.shape[2] != n:
            raise ValueError('FaceID memory [B, N] disagrees with target pre-RoPE Query')

        device = q_native_pre_rope.device
        out = torch.zeros((b, n, self.config.base_width), device=device, dtype=torch.float32)
        strength_t = torch.as_tensor(strength, device=device, dtype=torch.float32)
        if strength_t.ndim == 0:
            strength_t = strength_t.expand(b)
        if not bool((strength_t > 0).any()):
            return out, {'skipped': True, 'person_stats': []}

        if memory.shared_k is not None and self.config.share_kv_across_layers:
            k_all, v_all = memory.shared_k, memory.shared_v
        else:
            k_all, v_all = self.project_kv(memory.id_tokens, layer_index=layer_index)

        p_count = memory.id_tokens.shape[1]
        head = self.output_heads[layer_index]
        person_stats = []
        person_deltas = {} if return_person_deltas else None

        for row in range(b):
            s_row = strength_t[row]
            if not bool(s_row > 0):
                continue
            sigma_row = sigma[row].float()
            q_row = q_native_pre_rope[row].float()  # [N, H, D]
            for person in range(p_count):
                is_valid = bool(memory.id_valid[row, person].item())
                qual = memory.quality[row, person].float()
                weights = memory.routing.person_weights[row, person].float()  # [N]
                roi = torch.where(weights > 0)[0]
                if not is_valid or float(qual.item()) <= 0.0 or roi.numel() == 0:
                    person_stats.append({
                        'row': row, 'person': person, 'active': False, 'roi_tokens': int(roi.numel()),
                        'valid': is_valid, 'quality': float(qual.item()),
                        'sem_gate_mean': 0.0, 'eff_gate_mean': 0.0, 'delta_rms': 0.0,
                    })
                    if return_person_deltas:
                        person_deltas[(row, person)] = torch.zeros((n, self.config.base_width), device=device, dtype=torch.float32)
                    continue

                # Sparse gather for person p ONLY (strictly isolated from other persons).
                q_p = q_row.index_select(0, roi)                                         # [R, H, D]
                q_sdpa = q_p.transpose(0, 1).unsqueeze(0)                                # [1, H, R, D]
                k_p = k_all[row, person].float().unsqueeze(0)                            # [1, H, T, D]
                v_p = v_all[row, person].float().unsqueeze(0)                            # [1, H, T, D]
                attn_p = F.scaled_dot_product_attention(q_sdpa, k_p, v_p, dropout_p=0.0) # [1, H, R, D]
                attn_flat = attn_p[0].transpose(0, 1).reshape(roi.numel(), self.config.base_width)
                proj_p = head(attn_flat)                                                 # [R, 4096]

                if self.semantic_gate is not None and self.config.semantic_gate_enabled:
                    g_sem = self.semantic_gate(q_p, memory.id_summary[row, person], sigma_row, layer_index)  # [R, 1]
                else:
                    g_sem = torch.ones((roi.numel(), 1), device=device, dtype=torch.float32)

                # G_i = valid_i * quality_i * (visibility * ownership * ambiguity) * semantic_gate_i
                w_roi = weights.index_select(0, roi).unsqueeze(-1)                       # [R, 1]
                eff_gate = qual * w_roi * g_sem                                          # [R, 1]
                delta_p = proj_p * eff_gate * s_row                                      # [R, 4096]

                out[row] = out[row].index_add(0, roi, delta_p)
                if return_person_deltas:
                    p_full = torch.zeros((n, self.config.base_width), device=device, dtype=torch.float32)
                    p_full = p_full.index_add(0, roi, delta_p)
                    person_deltas[(row, person)] = p_full

                with torch.no_grad():
                    person_stats.append({
                        'row': row, 'person': person, 'active': True, 'roi_tokens': int(roi.numel()),
                        'valid': True, 'quality': float(qual.item()),
                        'sem_gate_mean': float(g_sem.detach().mean().item()),
                        'sem_gate_min': float(g_sem.detach().min().item()),
                        'sem_gate_max': float(g_sem.detach().max().item()),
                        'eff_gate_mean': float((eff_gate * s_row).detach().mean().item()),
                        'eff_gate_max': float((eff_gate * s_row).detach().max().item()),
                        'delta_rms': float(delta_p.detach().square().mean().sqrt().item()),
                        'roi_indices': roi.detach(),
                        'delta_roi': delta_p.detach(),
                    })

        meta = {'skipped': False, 'person_stats': person_stats}
        if return_person_deltas:
            meta['person_deltas'] = person_deltas
        return out, meta
