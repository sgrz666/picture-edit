"""Native FaceID Adapter (NFI): identity-only, person-isolated native-width Qwen FaceID."""

from .attention import LowRankResidualHead, NativeFaceIDAttention, SemanticActivationGate
from .contracts import (
    DEFAULT_FACEID_LAYERS,
    FACEID_CACHE_SCHEMA,
    FACEID_CACHE_SCHEMA_V1,
    FACEID_SCHEMA,
    FACEID_SCHEMA_V1,
    RESAMPLER_PRESETS,
    SEMANTIC_QUERY_MODES,
    FaceIDCondition,
    FaceIDConfig,
    FaceIDRouting,
    PreparedFaceIDMemory,
    SourceFaceFeatures,
    collate_faceid_conditions,
)
from .diagnostics import FaceIDDiagnostics
from .encoder import (
    MATCHING_VERSION,
    PREPROCESSING_VERSION,
    FaceIDFeatureCache,
    FrozenMultiLevelFaceIDEncoder,
    assign_person_bound_detections,
    build_dual_output_glintr100_bytes,
    roi_fingerprint,
    select_person_bound_detection,
)
from .integration import (
    FaceIDBinding,
    FaceIDExecution,
    UnifiedAttentionCapture,
    attach_unified_attention_hooks,
    bind_faceid_condition,
    install_faceid_adapter,
)
from .quality import (
    QUALITY_MODES,
    BaseFaceQualityEstimator,
    FaceQualityBreakdown,
    InterpretableFaceQualityEstimator,
)
from .resampler import IdentityResampler
from .routing import build_faceid_routing_from_masks, build_faceid_routing_from_native
from .runtime import NativeFaceIDAdapter

__all__ = [
    'FACEID_SCHEMA',
    'FACEID_SCHEMA_V1',
    'FACEID_CACHE_SCHEMA',
    'FACEID_CACHE_SCHEMA_V1',
    'DEFAULT_FACEID_LAYERS',
    'PREPROCESSING_VERSION',
    'MATCHING_VERSION',
    'SEMANTIC_QUERY_MODES',
    'RESAMPLER_PRESETS',
    'QUALITY_MODES',
    'FaceIDConfig',
    'SourceFaceFeatures',
    'FaceIDRouting',
    'FaceIDCondition',
    'PreparedFaceIDMemory',
    'collate_faceid_conditions',
    'FaceQualityBreakdown',
    'BaseFaceQualityEstimator',
    'InterpretableFaceQualityEstimator',
    'FrozenMultiLevelFaceIDEncoder',
    'FaceIDFeatureCache',
    'build_dual_output_glintr100_bytes',
    'assign_person_bound_detections',
    'select_person_bound_detection',
    'roi_fingerprint',
    'IdentityResampler',
    'SemanticActivationGate',
    'LowRankResidualHead',
    'NativeFaceIDAttention',
    'build_faceid_routing_from_native',
    'build_faceid_routing_from_masks',
    'NativeFaceIDAdapter',
    'FaceIDDiagnostics',
    'FaceIDBinding',
    'FaceIDExecution',
    'UnifiedAttentionCapture',
    'attach_unified_attention_hooks',
    'install_faceid_adapter',
    'bind_faceid_condition',
]
