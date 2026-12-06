"""Contracts and validated tensor records for Native FaceID Adapter (NFI V9.1 / V9.1.1)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import torch

from .quality import QUALITY_MODES

FACEID_SCHEMA_V1 = 'native_faceid_v1'
FACEID_SCHEMA = 'native_faceid_v1_1'
SUPPORTED_FACEID_SCHEMAS = (FACEID_SCHEMA_V1, FACEID_SCHEMA)
FACEID_CACHE_SCHEMA_V1 = 'native_faceid_feature_cache_v1'
FACEID_CACHE_SCHEMA = 'native_faceid_feature_cache_v2'
DEFAULT_FACEID_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
K_NORM_MODES = ('rms_norm', 'layer_norm', 'none')
V_NORM_MODES = ('rms_norm', 'layer_norm', 'none')
SEMANTIC_QUERY_MODES = ('head_mean', 'native_lowrank', 'disabled')
RESAMPLER_PRESETS: dict[str, dict[str, int]] = {
    'full': {'resampler_width': 1024, 'resampler_depth': 4, 'resampler_heads': 16, 'num_id_tokens': 32},
    'medium': {'resampler_width': 768, 'resampler_depth': 3, 'resampler_heads': 12, 'num_id_tokens': 24},
    'lite': {'resampler_width': 512, 'resampler_depth': 2, 'resampler_heads': 8, 'num_id_tokens': 16},
}


@dataclass(frozen=True)
class FaceIDConfig:
    """Configuration for Identity-Only Native FaceID Adapter (NFI)."""

    global_id_dim: int = 512
    local_feature_dim: int = 512
    local_feature_tokens: int = 49
    num_id_tokens: int = 32
    num_global_context_tokens: int = 4
    resampler_width: int = 1024
    resampler_depth: int = 4
    resampler_heads: int = 16
    resampler_ff_mult: int = 4
    base_width: int = 4096
    base_heads: int = 32
    layers: tuple[int, ...] = DEFAULT_FACEID_LAYERS
    output_rank: int = 64
    share_kv_across_layers: bool = True
    k_norm_mode: str = 'rms_norm'
    v_norm_mode: str = 'rms_norm'
    semantic_gate_enabled: bool = True
    semantic_query_mode: str = 'native_lowrank'
    semantic_query_rank: int = 64
    semantic_gate_hidden_dim: int = 256
    semantic_gate_init_bias: float = 2.5
    quality_mode: str = 'detector_only'
    max_persons: int = 2
    ambiguity_threshold: float = 0.65
    mask_feather_kernel: int = 3

    def __post_init__(self):
        for name in (
            'global_id_dim', 'local_feature_dim', 'local_feature_tokens', 'num_id_tokens',
            'num_global_context_tokens', 'resampler_width', 'resampler_depth', 'resampler_heads',
            'resampler_ff_mult', 'base_width', 'base_heads', 'output_rank',
            'semantic_query_rank', 'semantic_gate_hidden_dim', 'max_persons',
        ):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f'FaceIDConfig.{name} must be a positive int')
        if self.resampler_width % self.resampler_heads != 0:
            raise ValueError('resampler_width must be divisible by resampler_heads')
        if self.base_width % self.base_heads != 0:
            raise ValueError('base_width must be divisible by base_heads')
        if not self.layers or tuple(sorted(set(self.layers))) != self.layers or any(type(x) is not int or x < 0 for x in self.layers):
            raise ValueError('layers must be a non-empty sorted tuple of unique nonnegative ints')
        if type(self.share_kv_across_layers) is not bool or type(self.semantic_gate_enabled) is not bool:
            raise ValueError('share_kv_across_layers and semantic_gate_enabled must be bool')
        if self.k_norm_mode not in K_NORM_MODES or self.v_norm_mode not in V_NORM_MODES:
            raise ValueError('Unsupported K/V norm mode')
        if self.semantic_query_mode not in SEMANTIC_QUERY_MODES:
            raise ValueError(f'Unsupported semantic_query_mode {self.semantic_query_mode!r}; expected {SEMANTIC_QUERY_MODES}')
        if self.quality_mode not in QUALITY_MODES:
            raise ValueError(f'Unsupported quality_mode {self.quality_mode!r}; expected {QUALITY_MODES}')
        if type(self.semantic_gate_init_bias) not in (int, float) or not math.isfinite(self.semantic_gate_init_bias):
            raise ValueError('semantic_gate_init_bias must be finite')
        if type(self.ambiguity_threshold) not in (int, float) or not (0.5 < self.ambiguity_threshold <= 1.0):
            raise ValueError('ambiguity_threshold must be in (0.5, 1.0]')
        if type(self.mask_feather_kernel) is not int or self.mask_feather_kernel not in (1, 3, 5):
            raise ValueError('mask_feather_kernel must be 1, 3, or 5')
        # Keep semantic_gate_enabled and semantic_query_mode=='disabled' mutually consistent.
        if not self.semantic_gate_enabled and self.semantic_query_mode != 'disabled':
            object.__setattr__(self, 'semantic_query_mode', 'disabled')
        elif self.semantic_query_mode == 'disabled' and self.semantic_gate_enabled:
            object.__setattr__(self, 'semantic_gate_enabled', False)

    @property
    def head_dim(self) -> int:
        return self.base_width // self.base_heads

    @property
    def resampler_head_dim(self) -> int:
        return self.resampler_width // self.resampler_heads

    @property
    def resampler_preset_name(self) -> str:
        for name, spec in RESAMPLER_PRESETS.items():
            if all(getattr(self, k) == v for k, v in spec.items()):
                return name
        return 'custom'

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw['schema'] = FACEID_SCHEMA
        raw['layers'] = list(self.layers)
        return raw

    @classmethod
    def from_resampler_preset(cls, preset: str, **overrides: Any) -> 'FaceIDConfig':
        key = preset.strip().lower()
        if key not in RESAMPLER_PRESETS:
            raise ValueError(f'Unknown resampler preset {preset!r}; expected one of {sorted(RESAMPLER_PRESETS)}')
        return cls(**{**RESAMPLER_PRESETS[key], **overrides})

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> 'FaceIDConfig':
        if not raw:
            return cls()
        data = dict(raw)
        schema = data.pop('schema', None)
        if schema is not None and schema not in SUPPORTED_FACEID_SCHEMAS:
            raise ValueError(f'Unsupported FaceIDConfig schema: {schema!r}')
        # Legacy V9.1 checkpoints (native_faceid_v1) used head_mean SemanticActivationGate.
        if schema == FACEID_SCHEMA_V1 and 'semantic_query_mode' not in data:
            gate_on = bool(data.get('semantic_gate_enabled', True))
            data['semantic_query_mode'] = 'head_mean' if gate_on else 'disabled'
        if 'layers' in data:
            data['layers'] = tuple(int(x) for x in data['layers'])
        return cls(**data)


@dataclass(frozen=True)
class SourceFaceFeatures:
    """Frozen multi-level Source identity features (never contains Target landmarks/RGB)."""

    global_id: torch.Tensor                        # [B, P, D_global]
    local_features: torch.Tensor                   # [B, P, L, D_local]
    valid: torch.Tensor                            # [B, P] bool
    quality: torch.Tensor                          # [B, P] float32 in [0, 1]
    person_ids: tuple[tuple[str | None, ...], ...] # [B][P]
    source_sha256s: tuple[tuple[str | None, ...], ...]
    metadata: tuple[dict[str, Any], ...]

    def validate(self) -> 'SourceFaceFeatures':
        if self.global_id.ndim != 3:
            raise ValueError('global_id must be [B, P, D_global]')
        b, p, _ = self.global_id.shape
        dev = self.global_id.device
        if self.local_features.ndim != 4 or self.local_features.shape[:2] != (b, p) or self.local_features.device != dev:
            raise ValueError('local_features must be [B, P, L, D_local] on the same device')
        if self.valid.shape != (b, p) or self.valid.dtype != torch.bool or self.valid.device != dev:
            raise ValueError('valid must be bool [B, P] on the same device')
        if self.quality.shape != (b, p) or not self.quality.is_floating_point() or self.quality.device != dev:
            raise ValueError('quality must be float [B, P] on the same device')
        if not torch.isfinite(self.global_id).all() or not torch.isfinite(self.local_features).all() or not torch.isfinite(self.quality).all():
            raise ValueError('Non-finite values in SourceFaceFeatures')
        if bool(((self.quality < 0) | (self.quality > 1)).any()):
            raise ValueError('quality must be in [0, 1]')
        if len(self.person_ids) != b or any(len(row) != p for row in self.person_ids):
            raise ValueError('person_ids shape differs from [B, P]')
        if len(self.source_sha256s) != b or any(len(row) != p for row in self.source_sha256s):
            raise ValueError('source_sha256s shape differs from [B, P]')
        if len(self.metadata) != b:
            raise ValueError('metadata length differs from batch size')
        for row_idx in range(b):
            active = [pid for pid, ok in zip(self.person_ids[row_idx], self.valid[row_idx].tolist()) if ok and pid]
            if len(active) != len(set(active)):
                raise ValueError('Duplicate active person_ids in SourceFaceFeatures')
        return self

    def to(self, device) -> 'SourceFaceFeatures':
        return SourceFaceFeatures(
            global_id=self.global_id.to(device),
            local_features=self.local_features.to(device),
            valid=self.valid.to(device),
            quality=self.quality.to(device),
            person_ids=self.person_ids,
            source_sha256s=self.source_sha256s,
            metadata=self.metadata,
        )


@dataclass(frozen=True)
class FaceIDRouting:
    """Person-bound spatial routing masks on the real target token grid (th, tw)."""

    person_weights: torch.Tensor                   # [B, P, N] final support-constrained inner-feathered weight
    visibility: torch.Tensor                       # [B, P, N] unoccluded visibility mask
    ownership: torch.Tensor                        # [B, P, N] resolved person ownership mask
    ambiguity_attenuation: torch.Tensor            # [B, P, N] conflict resolution mask (1 winner, 0 ambiguous/loser)
    token_hw: tuple[int, int]
    canvas_ids: tuple[str, ...]
    person_ids: tuple[tuple[str | None, ...], ...]

    def validate(self) -> 'FaceIDRouting':
        if self.person_weights.ndim != 3:
            raise ValueError('person_weights must be [B, P, N]')
        b, p, n = self.person_weights.shape
        th, tw = self.token_hw
        if type(th) is not int or type(tw) is not int or th <= 0 or tw <= 0 or th * tw != n:
            raise ValueError(f'Real token_hw {self.token_hw} disagrees with N={n}')
        dev = self.person_weights.device
        for name in ('person_weights', 'visibility', 'ownership', 'ambiguity_attenuation'):
            t = getattr(self, name)
            if t.shape != (b, p, n) or t.device != dev or not t.is_floating_point():
                raise ValueError(f'{name} must be float [B, P, N] on the same device')
            if not torch.isfinite(t).all() or bool(((t < -1e-6) | (t > 1.0 + 1e-6)).any()):
                raise ValueError(f'{name} must be finite in [0, 1]')
        if len(self.canvas_ids) != b or any(not isinstance(c, str) or not c for c in self.canvas_ids):
            raise ValueError('canvas_ids must be non-empty strings of length B')
        if len(self.person_ids) != b or any(len(row) != p for row in self.person_ids):
            raise ValueError('person_ids shape differs from [B, P]')
        return self

    def to(self, device) -> 'FaceIDRouting':
        return FaceIDRouting(
            person_weights=self.person_weights.to(device=device, dtype=torch.float32),
            visibility=self.visibility.to(device=device, dtype=torch.float32),
            ownership=self.ownership.to(device=device, dtype=torch.float32),
            ambiguity_attenuation=self.ambiguity_attenuation.to(device=device, dtype=torch.float32),
            token_hw=self.token_hw,
            canvas_ids=self.canvas_ids,
            person_ids=self.person_ids,
        )


@dataclass(frozen=True)
class FaceIDCondition:
    """Complete verified FaceID input binding Source features to Target person routing."""

    features: SourceFaceFeatures
    routing: FaceIDRouting

    def validate(self) -> 'FaceIDCondition':
        self.features.validate()
        self.routing.validate()
        if self.features.global_id.shape[:2] != self.routing.person_weights.shape[:2]:
            raise ValueError('SourceFaceFeatures and FaceIDRouting [B, P] differ')
        if self.features.person_ids != self.routing.person_ids:
            raise ValueError('SourceFaceFeatures and FaceIDRouting person_ids order differs')
        return self

    def to(self, device) -> 'FaceIDCondition':
        return FaceIDCondition(self.features.to(device), self.routing.to(device))


def collate_faceid_conditions(conditions: Sequence[FaceIDCondition]) -> FaceIDCondition:
    """Collate a non-empty sequence of validated FaceIDCondition records into a batch [B, P, ...].

    Supports heterogeneous P across single-person (P=1) and dual-person (P=2) samples by
    zero-padding shorter person dimensions with valid=False and person_id=None.
    """
    if not conditions:
        raise ValueError('Cannot collate an empty sequence of FaceIDCondition')
    validated = [c.validate() for c in conditions]
    first = validated[0]
    token_hw = first.routing.token_hw
    d_global = first.features.global_id.shape[-1]
    l_local, d_local = first.features.local_features.shape[-2:]
    dev = first.features.global_id.device
    max_p = max(c.features.global_id.shape[1] for c in validated)

    g_rows, l_rows, v_rows, q_rows = [], [], [], []
    pw_rows, vis_rows, own_rows, amb_rows = [], [], [], []
    person_ids_all: list[tuple[str | None, ...]] = []
    source_shas_all: list[tuple[str | None, ...]] = []
    canvas_ids_all: list[str] = []
    metas_all: list[dict[str, Any]] = []

    for cond in validated:
        f, r = cond.features, cond.routing
        if r.token_hw != token_hw:
            raise ValueError(f'Cannot collate FaceIDCondition with mismatched token_hw: {r.token_hw} vs {token_hw}')
        if f.global_id.shape[-1] != d_global or f.local_features.shape[-2:] != (l_local, d_local):
            raise ValueError('Cannot collate FaceIDCondition with mismatched feature dimensions')
        if f.global_id.device != dev:
            f = f.to(dev)
            r = r.to(dev)
        b_i, p_i, n = r.person_weights.shape
        pad_p = max_p - p_i
        if pad_p > 0:
            g_pad = torch.zeros((b_i, pad_p, d_global), device=dev, dtype=f.global_id.dtype)
            l_pad = torch.zeros((b_i, pad_p, l_local, d_local), device=dev, dtype=f.local_features.dtype)
            v_pad = torch.zeros((b_i, pad_p), device=dev, dtype=torch.bool)
            q_pad = torch.zeros((b_i, pad_p), device=dev, dtype=f.quality.dtype)
            m_pad = torch.zeros((b_i, pad_p, n), device=dev, dtype=r.person_weights.dtype)
            g_rows.append(torch.cat((f.global_id, g_pad), dim=1))
            l_rows.append(torch.cat((f.local_features, l_pad), dim=1))
            v_rows.append(torch.cat((f.valid, v_pad), dim=1))
            q_rows.append(torch.cat((f.quality, q_pad), dim=1))
            pw_rows.append(torch.cat((r.person_weights, m_pad), dim=1))
            vis_rows.append(torch.cat((r.visibility, m_pad), dim=1))
            own_rows.append(torch.cat((r.ownership, m_pad), dim=1))
            amb_rows.append(torch.cat((r.ambiguity_attenuation, m_pad), dim=1))
            person_ids_all.extend(row + (None,) * pad_p for row in f.person_ids)
            source_shas_all.extend(row + (None,) * pad_p for row in f.source_sha256s)
        else:
            g_rows.append(f.global_id)
            l_rows.append(f.local_features)
            v_rows.append(f.valid)
            q_rows.append(f.quality)
            pw_rows.append(r.person_weights)
            vis_rows.append(r.visibility)
            own_rows.append(r.ownership)
            amb_rows.append(r.ambiguity_attenuation)
            person_ids_all.extend(f.person_ids)
            source_shas_all.extend(f.source_sha256s)
        canvas_ids_all.extend(r.canvas_ids)
        metas_all.extend(f.metadata)

    features = SourceFaceFeatures(
        global_id=torch.cat(g_rows, dim=0),
        local_features=torch.cat(l_rows, dim=0),
        valid=torch.cat(v_rows, dim=0),
        quality=torch.cat(q_rows, dim=0),
        person_ids=tuple(person_ids_all),
        source_sha256s=tuple(source_shas_all),
        metadata=tuple(metas_all),
    )
    routing = FaceIDRouting(
        person_weights=torch.cat(pw_rows, dim=0),
        visibility=torch.cat(vis_rows, dim=0),
        ownership=torch.cat(own_rows, dim=0),
        ambiguity_attenuation=torch.cat(amb_rows, dim=0),
        token_hw=token_hw,
        canvas_ids=tuple(canvas_ids_all),
        person_ids=tuple(person_ids_all),
    )
    return FaceIDCondition(features=features, routing=routing).validate()


@dataclass(frozen=True)
class PreparedFaceIDMemory:
    """Resampled per-person identity tokens and optional shared K/V banks."""

    id_tokens: torch.Tensor                        # [B, P, num_id_tokens, resampler_width]
    id_summary: torch.Tensor                       # [B, P, resampler_width]
    id_valid: torch.Tensor                         # [B, P] bool
    quality: torch.Tensor                          # [B, P] float32
    routing: FaceIDRouting
    shared_k: torch.Tensor | None = None           # [B, P, H, num_id_tokens, D]
    shared_v: torch.Tensor | None = None           # [B, P, H, num_id_tokens, D]
    person_ids: tuple[tuple[str | None, ...], ...] = ()
    source_sha256s: tuple[tuple[str | None, ...], ...] = ()
