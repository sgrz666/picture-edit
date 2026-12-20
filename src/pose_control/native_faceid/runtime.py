"""NativeFaceIDAdapter runtime module combining IdentityResampler and NativeFaceIDAttention."""
from __future__ import annotations

import torch
from torch import nn

from .attention import NativeFaceIDAttention
from .contracts import FaceIDCondition, FaceIDConfig, PreparedFaceIDMemory
from .resampler import IdentityResampler


class NativeFaceIDAdapter(nn.Module):
    """Identity-only Face adapter for native-width Qwen Attention injection."""

    def __init__(self, config: FaceIDConfig | None = None):
        super().__init__()
        self.config = config or FaceIDConfig()
        self.resampler = IdentityResampler(self.config)
        self.attention = NativeFaceIDAttention(self.config)

    def prepare(self, condition: FaceIDCondition) -> PreparedFaceIDMemory:
        """Encode Source identity features into isolated per-person tokens and optional shared K/V."""
        condition.validate()
        feats = condition.features
        id_tokens, id_valid = self.resampler(feats.global_id, feats.local_features, feats.valid)
        id_summary = id_tokens.mean(dim=2)  # [B, P, W]
        shared_k, shared_v = (
            self.attention.project_kv(id_tokens)
            if self.config.share_kv_across_layers
            else (None, None)
        )
        return PreparedFaceIDMemory(
            id_tokens=id_tokens,
            id_summary=id_summary,
            id_valid=id_valid,
            quality=feats.quality.float(),
            routing=condition.routing,
            shared_k=shared_k,
            shared_v=shared_v,
            person_ids=feats.person_ids,
            source_sha256s=feats.source_sha256s,
        )

    def forward_attention(
        self,
        q_native_pre_rope: torch.Tensor | None,
        memory: PreparedFaceIDMemory,
        layer_index: int,
        sigma: torch.Tensor,
        *,
        strength: float | torch.Tensor = 1.0,
        return_person_deltas: bool = False,
        pre_attn_hidden: torch.Tensor | None = None,
        per_person_cap: float | None = None,
        cap_eps: float = 1e-6,
    ) -> tuple[torch.Tensor, dict]:
        return self.attention(
            q_native_pre_rope,
            memory,
            layer_index,
            sigma,
            strength=strength,
            return_person_deltas=return_person_deltas,
            pre_attn_hidden=pre_attn_hidden,
            per_person_cap=per_person_cap,
            cap_eps=cap_eps,
        )

    def parameter_report(self) -> dict:
        def _count(mod: nn.Module | None) -> int:
            return 0 if mod is None else sum(p.numel() for p in mod.parameters())

        resampler_params = _count(self.resampler)
        kv_params = (
            _count(self.attention.k_proj) + _count(self.attention.v_proj)
            + _count(self.attention.k_norm) + _count(self.attention.v_norm)
        )
        out_params = _count(self.attention.output_heads)
        gate_params = _count(self.attention.semantic_gate)
        total = _count(self)
        return {
            'total_parameters': total,
            'total_millions': round(total / 1e6, 3),
            'resampler_preset': self.config.resampler_preset_name,
            'semantic_query_mode': self.config.semantic_query_mode,
            'semantic_query_rank': self.config.semantic_query_rank,
            'resampler': resampler_params,
            'kv_projection_and_norm': kv_params,
            'low_rank_output_heads': out_params,
            'semantic_gate': gate_params,
            'config': self.config.to_dict(),
        }
