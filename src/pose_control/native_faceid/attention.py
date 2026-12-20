"""Native-width sparse FaceID cross-attention with Multi-head Semantic Gate and Per-Person Cap."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .contracts import FaceIDConfig, PreparedFaceIDMemory


def _build_head_norm(mode: str, head_dim: int) -> nn.Module:
    if mode == 'rms_norm':
        return nn.RMSNorm(head_dim, eps=1e-6)
    if mode == 'layer_norm':
        return nn.LayerNorm(head_dim, eps=1e-6)
    if mode == 'none':
        return nn.Identity()
    raise ValueError(f'Unsupported head norm mode: {mode!r}')


class SemanticActivationGate(nn.Module):
    """Query-level semantic activation gate inspired by DynamicID's algorithmic concept (clean-room).

    Supports two active query summary modes (plus 'disabled' handled at Attention level):
    - 'head_mean' (V9.1 legacy): averages 32 heads -> [R, 128] -> Linear(128, hidden_dim)
    - 'native_lowrank' (V9.1.1 default): flattens full native Query [R, 4096] -> Linear(4096, rank) -> Linear(rank, hidden_dim)

    No global image min-max normalization and no implicit sampler step counters.
    Initialized near 1.0 via positive output bias so zero-init output heads govern initial residual.
    """

    def __init__(self, config: FaceIDConfig):
        super().__init__()
        if config.semantic_query_mode == 'disabled' or not config.semantic_gate_enabled:
            raise ValueError('SemanticActivationGate should not be instantiated when semantic gate is disabled')
        self.config = config
        self.query_mode = config.semantic_query_mode
        h_dim = config.semantic_gate_hidden_dim
        if self.query_mode == 'head_mean':
            self.q_proj = nn.Linear(config.head_dim, h_dim)
            self.q_down = None
            self.q_up = None
        elif self.query_mode == 'native_lowrank':
            self.q_proj = None
            self.q_down = nn.Linear(config.base_width, config.semantic_query_rank)
            self.q_up = nn.Linear(config.semantic_query_rank, h_dim)
        else:
            raise ValueError(f'Unsupported semantic_query_mode: {self.query_mode!r}')

        self.id_proj = nn.Linear(config.resampler_width, h_dim)
        self.layer_embedding = nn.Embedding(len(config.layers), h_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(h_dim * 3 + 1),
            nn.Linear(h_dim * 3 + 1, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, 1),
        )
        # Keep initial gate smooth and close to 1.0 (sigmoid(init_bias) ~ 0.924) while preserving
        # non-zero gradient flow once LowRankResidualHead.up becomes non-zero.
        nn.init.normal_(self.mlp[-1].weight, std=1e-3)
        nn.init.constant_(self.mlp[-1].bias, float(config.semantic_gate_init_bias))

    def _summarize_query(self, q_sparse: torch.Tensor) -> torch.Tensor:
        r = q_sparse.shape[0]
        if self.query_mode == 'head_mean':
            return self.q_proj(q_sparse.float().mean(dim=1))
        q_flat = q_sparse.float().reshape(r, self.config.base_width)
        return self.q_up(self.q_down(q_flat))

    def forward(
        self,
        q_sparse: torch.Tensor,          # [R, H, D]
        id_summary: torch.Tensor,        # [W]
        sigma: torch.Tensor,             # scalar float in [0, 1]
        layer_index: int,
    ) -> torch.Tensor:
        r = q_sparse.shape[0]
        q_sum = self._summarize_query(q_sparse)                                        # [R, H_g]
        id_sum = self.id_proj(id_summary.float()).unsqueeze(0).expand(r, -1)           # [R, H_g]
        l_emb = self.layer_embedding.weight[layer_index].unsqueeze(0).expand(r, -1)    # [R, H_g]
        t_feat = sigma.float().reshape(1, 1).expand(r, 1)                              # [R, 1]
        logits = self.mlp(torch.cat((q_sum, id_sum, l_emb, t_feat), dim=-1))           # [R, 1]
        return torch.sigmoid(logits)


class LowRankResidualHead(nn.Module):
    """Low-rank output projection: base_width -> rank -> base_width.

    Down projection uses standard normal init; Up projection is strictly zero-initialized.
    Never zero-initializes both matrices (preserves non-zero step-1 gradient flow on up.weight).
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
        gate_active = config.semantic_gate_enabled and config.semantic_query_mode != 'disabled'
        self.semantic_gate = SemanticActivationGate(config) if gate_active else None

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
        q_native_pre_rope: torch.Tensor | None,     # None requests isolated, identity-only queries
        memory: PreparedFaceIDMemory,
        layer_index: int,
        sigma: torch.Tensor,                        # [B] normalized sigma in [0, 1]
        *,
        strength: float | torch.Tensor = 1.0,
        return_person_deltas: bool = False,
        pre_attn_hidden: torch.Tensor | None = None,  # [B, N, 4096] reference hidden for per-person cap
        per_person_cap: float | None = None,
        cap_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, dict]:
        """Sparse per-person gather -> independent SDPA -> semantic gate -> optional per-person cap -> scatter add."""
        static = q_native_pre_rope is None
        if static:
            if pre_attn_hidden is not None:
                raise ValueError('Condition-only FaceID cannot use a Qwen cap reference')
            b, _, n = memory.routing.person_weights.shape
            h, d = self.config.base_heads, self.config.head_dim
        else:
            if q_native_pre_rope.ndim != 4:
                raise ValueError('q_native_pre_rope must be [B, N, H, D]')
            b, n, h, d = q_native_pre_rope.shape
        if h != self.config.base_heads or d != self.config.head_dim:
            raise ValueError(f'Native Query heads/dim {(h, d)} disagrees with FaceIDConfig {(self.config.base_heads, self.config.head_dim)}')
        if memory.id_tokens.shape[0] != b or memory.routing.person_weights.shape[2] != n:
            raise ValueError('FaceID memory [B, N] disagrees with target pre-RoPE Query')
        if per_person_cap is not None and not static:
            if pre_attn_hidden is None or pre_attn_hidden.shape != (b, n, self.config.base_width):
                raise ValueError('per_person_cap requires pre_attn_hidden [B, N, base_width] in qwen_pre_attention_hidden space')

        cap_space = 'absolute_rms' if static else 'qwen_pre_attention_hidden'
        device = memory.id_tokens.device if static else q_native_pre_rope.device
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
            q_row = None if static else q_native_pre_rope[row].float()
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
                        'cap_mode': 'per_person_roi_rms' if per_person_cap is not None else 'none',
                        'cap_reference_space': cap_space if per_person_cap is not None else None,
                        'cap_threshold': per_person_cap,
                        'pre_cap_rms': 0.0, 'post_cap_rms': 0.0,
                        'pre_cap_ratio': 0.0, 'post_cap_ratio': 0.0,
                        'cap_scale': 1.0, 'cap_triggered': False,
                    })
                    if return_person_deltas:
                        person_deltas[(row, person)] = torch.zeros((n, self.config.base_width), device=device, dtype=torch.float32)
                    continue

                # Sparse gather for person p ONLY (strictly isolated from other persons).
                k_p = k_all[row, person].float().unsqueeze(0)                            # [1, H, T, D]
                v_p = v_all[row, person].float().unsqueeze(0)                            # [1, H, T, D]
                if static:
                    # Pool within this person's bank only, even when two face ROIs overlap.
                    q_p = F.rms_norm(k_p[0].mean(dim=1), (d,), eps=1e-6).unsqueeze(0)
                else:
                    q_p = q_row.index_select(0, roi)
                q_sdpa = q_p.transpose(0, 1).unsqueeze(0)
                attn_p = F.scaled_dot_product_attention(q_sdpa, k_p, v_p, dropout_p=0.0) # [1, H, R, D]
                attn_flat = attn_p[0].transpose(0, 1).reshape(q_p.shape[0], self.config.base_width)
                proj_p = head(attn_flat)                                                 # [R, 4096]

                if self.semantic_gate is not None and self.config.semantic_gate_enabled:
                    g_sem = self.semantic_gate(q_p, memory.id_summary[row, person], sigma_row, layer_index)  # [R, 1]
                else:
                    g_sem = torch.ones((roi.numel(), 1), device=device, dtype=torch.float32)

                w_roi = weights.index_select(0, roi).unsqueeze(-1)                       # [R, 1]
                eff_gate = qual * w_roi * g_sem                                          # [R, 1]
                delta_p = proj_p * eff_gate * s_row                                      # [R, 4096]

                # Independent per-person RMS cap BEFORE Scatter Add (Person A cap NEVER alters Person B!)
                pre_cap_rms_t = delta_p.float().square().mean().sqrt()
                cap_scale_val = 1.0
                cap_triggered = False
                pre_ratio_val = 0.0
                post_ratio_val = 0.0
                if per_person_cap is not None:
                    if static:
                        ratio_t = pre_cap_rms_t
                    else:
                        h_p = pre_attn_hidden[row].float().index_select(0, roi)
                        ref_rms_t = h_p.square().mean().sqrt()
                        ratio_t = pre_cap_rms_t / (ref_rms_t + float(cap_eps))
                    scale_t = (float(per_person_cap) / (ratio_t + float(cap_eps))).clamp_max(1.0)
                    cap_scale_val = float(scale_t.detach().item())
                    pre_ratio_val = float(ratio_t.detach().item())
                    if cap_scale_val < 1.0 - 1e-6:
                        delta_p = delta_p * scale_t
                        cap_triggered = True
                    post_ratio_val = float((ratio_t * scale_t).detach().item())

                out[row] = out[row].index_add(0, roi, delta_p)
                if return_person_deltas:
                    p_full = torch.zeros((n, self.config.base_width), device=device, dtype=torch.float32)
                    p_full = p_full.index_add(0, roi, delta_p)
                    person_deltas[(row, person)] = p_full

                with torch.no_grad():
                    post_cap_rms_val = float(delta_p.detach().square().mean().sqrt().item())
                    person_stats.append({
                        'row': row, 'person': person, 'active': True, 'roi_tokens': int(roi.numel()),
                        'valid': True, 'quality': float(qual.item()),
                        'sem_gate_mean': float(g_sem.detach().mean().item()),
                        'sem_gate_min': float(g_sem.detach().min().item()),
                        'sem_gate_max': float(g_sem.detach().max().item()),
                        'eff_gate_mean': float((eff_gate * s_row).detach().mean().item()),
                        'eff_gate_max': float((eff_gate * s_row).detach().max().item()),
                        'delta_rms': post_cap_rms_val,
                        'cap_mode': 'per_person_roi_rms' if per_person_cap is not None else 'none',
                        'cap_reference_space': cap_space if per_person_cap is not None else None,
                        'cap_threshold': per_person_cap,
                        'pre_cap_rms': float(pre_cap_rms_t.detach().item()),
                        'post_cap_rms': post_cap_rms_val,
                        'pre_cap_ratio': pre_ratio_val,
                        'post_cap_ratio': post_ratio_val,
                        'cap_scale': cap_scale_val,
                        'cap_triggered': cap_triggered,
                        'roi_indices': roi.detach(),
                        'delta_roi': delta_p.detach(),
                    })

        meta = {'skipped': False, 'person_stats': person_stats}
        if return_person_deltas:
            meta['person_deltas'] = person_deltas
        return out, meta
