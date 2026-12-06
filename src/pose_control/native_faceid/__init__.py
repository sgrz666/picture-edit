"""Native FaceID Adapter (NFI): identity-only, person-isolated native-width Qwen FaceID."""

from .attention import LowRankResidualHead, NativeFaceIDAttention, SemanticActivationGate
from .contracts import (
    DEFAULT_FACEID_LAYERS,
    FACEID_CACHE_SCHEMA,
    FACEID_SCHEMA,
    FaceIDCondition,
    FaceIDConfig,
    FaceIDRouting,
    PreparedFaceIDMemory,
    SourceFaceFeatures,
)
from .diagnostics import FaceIDDiagnostics
from .encoder import (
    PREPROCESSING_VERSION,
    FaceIDFeatureCache,
    FrozenMultiLevelFaceIDEncoder,
    build_dual_output_glintr100_bytes,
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
from .resampler import IdentityResampler
from .routing import build_faceid_routing_from_masks, build_faceid_routing_from_native
from .runtime import NativeFaceIDAdapter

__all__ = [
    'FACEID_SCHEMA',
    'FACEID_CACHE_SCHEMA',
    'DEFAULT_FACEID_LAYERS',
    'PREPROCESSING_VERSION',
    'FaceIDConfig',
    'SourceFaceFeatures',
    'FaceIDRouting',
    'FaceIDCondition',
    'PreparedFaceIDMemory',
    'FrozenMultiLevelFaceIDEncoder',
    'FaceIDFeatureCache',
    'build_dual_output_glintr100_bytes',
    'select_person_bound_detection',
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
