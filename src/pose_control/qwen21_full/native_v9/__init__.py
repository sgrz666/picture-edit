"""Native Full V9: unified temporal, spatial, and residual-magnitude decoupled control."""

from .contracts import (
    ARCHITECTURE,
    CAPPABLE_BRANCHES,
    COORDINATED_BRANCHES,
    COORDINATOR_SCHEMA,
    ControlConfigV9,
    ResidualCapConfigV9,
    SpatialDecouplingConfigV9,
)
from .coordinator import (
    CoordinatedStrengthView,
    DenoiseControlCoordinator,
    SpatialMasksV9,
    extract_spatial_masks,
)
from .diagnostics import DiagnosticsV9
from .integration import bind_native_full_v9, install_native_full_v9
from .runtime import NativeFullRuntimeV9

__all__ = [
    'ARCHITECTURE',
    'COORDINATOR_SCHEMA',
    'COORDINATED_BRANCHES',
    'CAPPABLE_BRANCHES',
    'ControlConfigV9',
    'SpatialDecouplingConfigV9',
    'ResidualCapConfigV9',
    'SpatialMasksV9',
    'CoordinatedStrengthView',
    'DenoiseControlCoordinator',
    'extract_spatial_masks',
    'DiagnosticsV9',
    'NativeFullRuntimeV9',
    'install_native_full_v9',
    'bind_native_full_v9',
]
