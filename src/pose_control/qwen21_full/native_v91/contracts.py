"""Native Full V9.1 contracts: Identity-Only FaceID integrated into V9 Coordinator."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any

from ..native_v5.strength import Schedule
from ..native_v9.contracts import (
    ControlConfigV9,
    ResidualCapConfigV9,
    SpatialDecouplingConfigV9,
    _schedule_from_dict,
    _schedule_to_dict,
)

ARCHITECTURE = 'native_full_v91'
COORDINATOR_SCHEMA_V91 = 'native_v91_decoupled_control_v1'
RESIDUAL_SOURCE = 'condition_only_v1'
RETIRED_LEGACY_FACE_PREFIXES = ('face_preparer.', 'face_controller.', 'detail_bridge.')
RETIRED_LEGACY_HAND_PREFIXES = ('hand_preparer.', 'hand_controller.')
FACEID_PREFIX = 'faceid_adapter.'
COORDINATED_BRANCHES_V91 = ('body', 'interaction', 'poselink', 'contact_hand', 'face_id')
FACEID_CAP_MODES = ('per_person_roi_rms', 'joint_roi_rms')


def _pw(*knots: tuple[float, float]) -> dict[str, Any]:
    return {
        'curve': 'piecewise',
        'start': 0.0,
        'end': 1.0,
        'first': float(knots[0][1]),
        'last': float(knots[-1][1]),
        'knots': [[float(x), float(y)] for x, y in knots],
    }


def _check_nonnegative_finite(name: str, value: Any) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a finite nonnegative number')


DEFAULT_BODY_SCHEDULE_V91 = _pw((0.0, 1.0), (0.45, 1.0), (0.75, 0.55), (1.0, 0.20))
DEFAULT_POSELINK_SCHEDULE_V91 = _pw((0.0, 1.0), (0.40, 1.0), (0.70, 0.45), (1.0, 0.15))
DEFAULT_FACEID_SCHEDULE_V91 = _pw((0.00, 0.20), (0.25, 0.60), (0.50, 1.00), (0.75, 1.00), (1.00, 0.80))


@dataclass(frozen=True)
class ControlConfigV91:
    """Unified V9.1 control config: E1 pose decay + independent Hand + Identity-Only FaceID.

    Legacy Face/Detail branches are permanently disabled in V9.1; beta_face spatial attenuation
    defaults to OFF because new FaceID does not control head geometry; face_id_residual_cap is
    configured independently in Attention space (never reusing legacy Face's 0.035 block cap).
    """

    preset: str = 'v91_default'
    pose_gain: float = 1.0
    hand_gain: float = 1.0
    face_id_gain: float = 1.0
    interaction_gain: float = 1.0
    schedules: tuple[tuple[str, dict[str, Any]], ...] = (
        ('body', DEFAULT_BODY_SCHEDULE_V91),
        ('poselink', DEFAULT_POSELINK_SCHEDULE_V91),
        ('face_id', DEFAULT_FACEID_SCHEDULE_V91),
    )
    spatial: SpatialDecouplingConfigV9 = SpatialDecouplingConfigV9(
        enabled=False,
        beta_hand=Schedule('constant', 0.0, 1.0, 0.0, 0.0),
        beta_face=Schedule('constant', 0.0, 1.0, 0.0, 0.0),
    )
    residual_cap: ResidualCapConfigV9 = ResidualCapConfigV9()
    face_id_residual_cap: float | None = None
    face_id_residual_cap_eps: float = 1e-6
    face_id_cap_mode: str = 'per_person_roi_rms'

    def __post_init__(self):
        if not isinstance(self.preset, str) or not self.preset:
            raise ValueError('ControlConfigV91.preset must be a non-empty string')
        for name in ('pose_gain', 'hand_gain', 'face_id_gain', 'interaction_gain'):
            _check_nonnegative_finite(name, getattr(self, name))
        seen = set()
        for branch, raw in self.schedules:
            if branch not in COORDINATED_BRANCHES_V91:
                raise ValueError(f'Unknown V9.1 coordinated branch: {branch!r}')
            if branch in seen:
                raise ValueError(f'Duplicate V9.1 schedule for branch: {branch!r}')
            seen.add(branch)
            _schedule_from_dict(raw)
        if not isinstance(self.spatial, SpatialDecouplingConfigV9):
            raise ValueError('ControlConfigV91.spatial must be SpatialDecouplingConfigV9')
        if not isinstance(self.residual_cap, ResidualCapConfigV9):
            raise ValueError('ControlConfigV91.residual_cap must be ResidualCapConfigV9')
        if self.face_id_residual_cap is not None:
            if type(self.face_id_residual_cap) not in (int, float) or not math.isfinite(self.face_id_residual_cap) or self.face_id_residual_cap <= 0:
                raise ValueError('face_id_residual_cap must be finite positive or None')
        if type(self.face_id_residual_cap_eps) not in (int, float) or not math.isfinite(self.face_id_residual_cap_eps) or self.face_id_residual_cap_eps <= 0:
            raise ValueError('face_id_residual_cap_eps must be finite positive')
        if self.face_id_cap_mode not in FACEID_CAP_MODES:
            raise ValueError(f'Unsupported face_id_cap_mode {self.face_id_cap_mode!r}; expected {FACEID_CAP_MODES}')

    def resolved_schedules(self) -> dict[str, Schedule]:
        result = {b: Schedule() for b in COORDINATED_BRANCHES_V91}
        for branch, raw in self.schedules:
            result[branch] = _schedule_from_dict(raw)
        return result

    def to_v9_block_config(self, *, force_beta_face_off: bool = False) -> ControlConfigV9:
        """Convert non-FaceID branches into a V9 ControlConfigV9 for shared BlockMixin execution."""
        block_schedules = tuple(
            (b, _schedule_to_dict(_schedule_from_dict(raw)))
            for b, raw in self.schedules
            if b != 'face_id'
        )
        spatial = self.spatial
        if force_beta_face_off and spatial.enabled:
            spatial = replace(spatial, beta_face=Schedule('constant', 0.0, 1.0, 0.0, 0.0))
        return ControlConfigV9(
            preset=self.preset,
            pose_gain=self.pose_gain,
            hand_gain=self.hand_gain,
            face_gain=0.0,  # Legacy Face permanently zeroed in V9.1
            interaction_gain=self.interaction_gain,
            schedules=block_schedules,
            spatial=spatial,
            residual_cap=self.residual_cap,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema': COORDINATOR_SCHEMA_V91,
            'residual_source': RESIDUAL_SOURCE,
            'preset': self.preset,
            'pose_gain': float(self.pose_gain),
            'hand_gain': float(self.hand_gain),
            'face_id_gain': float(self.face_id_gain),
            'interaction_gain': float(self.interaction_gain),
            'schedules': [[b, _schedule_to_dict(_schedule_from_dict(raw))] for b, raw in self.schedules],
            'spatial': self.spatial.to_dict(),
            'residual_cap': self.residual_cap.to_dict(),
            'face_id_residual_cap': None if self.face_id_residual_cap is None else float(self.face_id_residual_cap),
            'face_id_residual_cap_eps': float(self.face_id_residual_cap_eps),
            'face_id_cap_mode': self.face_id_cap_mode,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> 'ControlConfigV91':
        if not raw:
            return cls.v91_default()
        schema = raw.get('schema')
        if schema is not None and schema != COORDINATOR_SCHEMA_V91:
            raise ValueError(f'Unsupported V9.1 control schema: {schema!r}')
        if raw.get('residual_source', RESIDUAL_SOURCE) != RESIDUAL_SOURCE:
            raise ValueError('Unsupported V9.1 residual_source')
        raw_schedules = raw.get('schedules', ())
        if isinstance(raw_schedules, dict):
            schedules = tuple((str(k), _schedule_to_dict(_schedule_from_dict(v))) for k, v in raw_schedules.items())
        else:
            schedules = tuple((str(k), _schedule_to_dict(_schedule_from_dict(v))) for k, v in raw_schedules)
        return cls(
            preset=str(raw.get('preset', 'custom')),
            pose_gain=float(raw.get('pose_gain', 1.0)),
            hand_gain=float(raw.get('hand_gain', 1.0)),
            face_id_gain=float(raw.get('face_id_gain', 1.0)),
            interaction_gain=float(raw.get('interaction_gain', 1.0)),
            schedules=schedules,
            spatial=SpatialDecouplingConfigV9.from_dict(raw.get('spatial')),
            residual_cap=ResidualCapConfigV9.from_dict(raw.get('residual_cap')),
            face_id_residual_cap=None if raw.get('face_id_residual_cap') is None else float(raw['face_id_residual_cap']),
            face_id_residual_cap_eps=float(raw.get('face_id_residual_cap_eps', 1e-6)),
            face_id_cap_mode=str(raw.get('face_id_cap_mode', 'per_person_roi_rms')),
        )

    @classmethod
    def v91_default(cls) -> 'ControlConfigV91':
        """Default V9.1: E1 Body+PoseLink late decay, piecewise FaceID, beta_face OFF."""
        return cls(preset='v91_default')

    @classmethod
    def v91_zero_faceid(cls) -> 'ControlConfigV91':
        """V9.1 with FaceID disabled (face_id_gain=0) and E1 pose decay."""
        return replace(cls.v91_default(), preset='v91_zero_faceid', face_id_gain=0.0)

    @classmethod
    def v91_e0_compat(cls) -> 'ControlConfigV91':
        """Keep V9 E0 constant Pose/Hand schedules with condition-only residuals."""
        return cls(
            preset='v91_e0_compat',
            pose_gain=1.0,
            hand_gain=1.0,
            face_id_gain=1.0,
            interaction_gain=1.0,
            schedules=(('face_id', DEFAULT_FACEID_SCHEDULE_V91),),
        )

    @classmethod
    def v91_hand_spatial(cls) -> 'ControlConfigV91':
        """V9.1 default + Hand-only spatial handover (beta_face remains OFF)."""
        return replace(
            cls.v91_default(),
            preset='v91_hand_spatial',
            spatial=SpatialDecouplingConfigV9(
                enabled=True,
                beta_hand=Schedule('cosine', 0.25, 1.0, 0.0, 0.70),
                beta_face=Schedule('constant', 0.0, 1.0, 0.0, 0.0),
                min_pose_retention=0.25,
                preserve_contact_floor=0.50,
                mask_blur_kernel=3,
            ),
        )

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> 'ControlConfigV91':
        presets = {
            'v91_default': cls.v91_default,
            'default': cls.v91_default,
            'v91_zero_faceid': cls.v91_zero_faceid,
            'v91_e0_compat': cls.v91_e0_compat,
            'v91_hand_spatial': cls.v91_hand_spatial,
        }
        key = name.strip().lower()
        if key not in presets:
            raise ValueError(f'Unknown V9.1 preset: {name!r}; expected one of {sorted(presets)}')
        cfg = presets[key]()
        return replace(cfg, **overrides) if overrides else cfg
