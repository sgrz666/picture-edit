"""Native V9 decoupled temporal, spatial, and residual-magnitude control contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any

from ..native_v5.strength import Schedule

ARCHITECTURE = 'native_full_v9'
COORDINATOR_SCHEMA = 'native_v9_decoupled_control_v1'
COORDINATED_BRANCHES = (
    'body',
    'interaction',
    'poselink',
    'face_geometry',
    'face_identity',
    'face_texture',
    'detail',
    'contact_hand',
)
CAPPABLE_BRANCHES = ('body', 'interaction', 'poselink', 'face', 'contact_hand')
CAP_MODES = ('active_roi_rms', 'per_token_norm')


def _schedule_to_dict(schedule: Schedule) -> dict[str, Any]:
    raw = asdict(schedule)
    raw['knots'] = [list(pair) for pair in raw.get('knots', ())]
    return raw


def _schedule_from_dict(raw: dict[str, Any] | Schedule) -> Schedule:
    if isinstance(raw, Schedule):
        return raw
    if not isinstance(raw, dict):
        raise ValueError('Schedule specification must be a dict or Schedule')
    knots = tuple(tuple(float(v) for v in pair) for pair in raw.get('knots', ()))
    return Schedule(
        curve=str(raw.get('curve', 'constant')),
        start=float(raw.get('start', 0.0)),
        end=float(raw.get('end', 1.0)),
        first=float(raw.get('first', 1.0)),
        last=float(raw.get('last', 1.0)),
        knots=knots,
    )


def _check_nonnegative_finite(name: str, value: Any) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be a finite nonnegative number')


def _check_unit_float(name: str, value: Any) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f'{name} must be finite in [0, 1]')


@dataclass(frozen=True)
class SpatialDecouplingConfigV9:
    """Dynamic soft spatial attenuation for Pose (Body + PoseLink) over Face/Hand."""

    enabled: bool = False
    beta_hand: Schedule = Schedule('constant', 0.0, 1.0, 0.0, 0.0)
    beta_face: Schedule = Schedule('constant', 0.0, 1.0, 0.0, 0.0)
    apply_to_body: bool = True
    apply_to_poselink: bool = True
    attenuate_interaction: bool = False
    min_pose_retention: float = 0.25
    preserve_contact_floor: float = 0.50
    mask_blur_kernel: int = 3

    def __post_init__(self):
        for flag in ('enabled', 'apply_to_body', 'apply_to_poselink', 'attenuate_interaction'):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f'SpatialDecouplingConfigV9.{flag} must be bool')
        if not isinstance(self.beta_hand, Schedule) or not isinstance(self.beta_face, Schedule):
            raise ValueError('beta_hand and beta_face must be Schedule instances')
        _check_unit_float('min_pose_retention', self.min_pose_retention)
        _check_unit_float('preserve_contact_floor', self.preserve_contact_floor)
        if type(self.mask_blur_kernel) is not int or self.mask_blur_kernel not in (1, 3, 5):
            raise ValueError('mask_blur_kernel must be 1, 3, or 5')

    def to_dict(self) -> dict[str, Any]:
        return {
            'enabled': self.enabled,
            'beta_hand': _schedule_to_dict(self.beta_hand),
            'beta_face': _schedule_to_dict(self.beta_face),
            'apply_to_body': self.apply_to_body,
            'apply_to_poselink': self.apply_to_poselink,
            'attenuate_interaction': self.attenuate_interaction,
            'min_pose_retention': float(self.min_pose_retention),
            'preserve_contact_floor': float(self.preserve_contact_floor),
            'mask_blur_kernel': int(self.mask_blur_kernel),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> 'SpatialDecouplingConfigV9':
        if not raw:
            return cls()
        return cls(
            enabled=bool(raw.get('enabled', False)),
            beta_hand=_schedule_from_dict(raw.get('beta_hand', {'curve': 'constant', 'first': 0.0, 'last': 0.0})),
            beta_face=_schedule_from_dict(raw.get('beta_face', {'curve': 'constant', 'first': 0.0, 'last': 0.0})),
            apply_to_body=bool(raw.get('apply_to_body', True)),
            apply_to_poselink=bool(raw.get('apply_to_poselink', True)),
            attenuate_interaction=bool(raw.get('attenuate_interaction', False)),
            min_pose_retention=float(raw.get('min_pose_retention', 0.25)),
            preserve_contact_floor=float(raw.get('preserve_contact_floor', 0.50)),
            mask_blur_kernel=int(raw.get('mask_blur_kernel', 3)),
        )


@dataclass(frozen=True)
class ResidualCapConfigV9:
    """Relative residual RMS / token-norm constraint per branch."""

    enabled: bool = False
    mode: str = 'active_roi_rms'
    soft: bool = False
    caps: tuple[tuple[str, float], ...] = ()
    eps: float = 1e-6

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.soft) is not bool:
            raise ValueError('ResidualCapConfigV9 enabled/soft must be bool')
        if self.mode not in CAP_MODES:
            raise ValueError(f'Unknown residual cap mode: {self.mode}')
        if type(self.eps) not in (int, float) or not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError('ResidualCapConfigV9.eps must be finite positive')
        seen = set()
        for branch, cap in self.caps:
            if branch not in CAPPABLE_BRANCHES:
                raise ValueError(f'Unknown cappable branch: {branch}')
            if branch in seen:
                raise ValueError(f'Duplicate cap entry for branch: {branch}')
            seen.add(branch)
            if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
                raise ValueError(f'Residual cap for {branch} must be finite positive')

    def cap_for(self, branch: str) -> float | None:
        if not self.enabled:
            return None
        for name, value in self.caps:
            if name == branch:
                return float(value)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            'enabled': self.enabled,
            'mode': self.mode,
            'soft': self.soft,
            'caps': [[name, float(val)] for name, val in self.caps],
            'eps': float(self.eps),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> 'ResidualCapConfigV9':
        if not raw:
            return cls()
        raw_caps = raw.get('caps', ())
        if isinstance(raw_caps, dict):
            caps = tuple((str(k), float(v)) for k, v in raw_caps.items())
        else:
            caps = tuple((str(k), float(v)) for k, v in raw_caps)
        return cls(
            enabled=bool(raw.get('enabled', False)),
            mode=str(raw.get('mode', 'active_roi_rms')),
            soft=bool(raw.get('soft', False)),
            caps=caps,
            eps=float(raw.get('eps', 1e-6)),
        )


def _pw(*knots: tuple[float, float]) -> dict[str, Any]:
    return {'curve': 'piecewise', 'start': 0.0, 'end': 1.0, 'first': knots[0][1], 'last': knots[-1][1],
            'knots': [[float(x), float(y)] for x, y in knots]}


@dataclass(frozen=True)
class ControlConfigV9:
    """Unified V9 temporal, spatial, and residual-magnitude control configuration."""

    preset: str = 'e0_baseline'
    pose_gain: float = 1.0
    hand_gain: float = 1.0
    face_gain: float = 1.0
    interaction_gain: float = 1.0
    schedules: tuple[tuple[str, dict[str, Any]], ...] = ()
    spatial: SpatialDecouplingConfigV9 = SpatialDecouplingConfigV9()
    residual_cap: ResidualCapConfigV9 = ResidualCapConfigV9()

    def __post_init__(self):
        if not isinstance(self.preset, str) or not self.preset:
            raise ValueError('ControlConfigV9.preset must be a non-empty string')
        for name in ('pose_gain', 'hand_gain', 'face_gain', 'interaction_gain'):
            _check_nonnegative_finite(name, getattr(self, name))
        seen = set()
        for branch, raw in self.schedules:
            if branch not in COORDINATED_BRANCHES:
                raise ValueError(f'Unknown coordinated branch: {branch}')
            if branch in seen:
                raise ValueError(f'Duplicate schedule for branch: {branch}')
            seen.add(branch)
            _schedule_from_dict(raw)
        if not isinstance(self.spatial, SpatialDecouplingConfigV9):
            raise ValueError('ControlConfigV9.spatial must be SpatialDecouplingConfigV9')
        if not isinstance(self.residual_cap, ResidualCapConfigV9):
            raise ValueError('ControlConfigV9.residual_cap must be ResidualCapConfigV9')

    def resolved_schedules(self) -> dict[str, Schedule]:
        result = {b: Schedule() for b in COORDINATED_BRANCHES}
        for branch, raw in self.schedules:
            result[branch] = _schedule_from_dict(raw)
        return result

    def is_identity(self) -> bool:
        if any(getattr(self, g) != 1.0 for g in ('pose_gain', 'hand_gain', 'face_gain', 'interaction_gain')):
            return False
        if self.spatial.enabled or self.residual_cap.enabled:
            return False
        for sched in self.resolved_schedules().values():
            if sched.curve != 'constant' or sched.start != 0.0 or sched.end != 1.0 or sched.first != 1.0:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema': COORDINATOR_SCHEMA,
            'preset': self.preset,
            'pose_gain': float(self.pose_gain),
            'hand_gain': float(self.hand_gain),
            'face_gain': float(self.face_gain),
            'interaction_gain': float(self.interaction_gain),
            'schedules': [[b, _schedule_to_dict(_schedule_from_dict(raw))] for b, raw in self.schedules],
            'spatial': self.spatial.to_dict(),
            'residual_cap': self.residual_cap.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> 'ControlConfigV9':
        if not raw:
            return cls.e0_baseline()
        schema = raw.get('schema')
        if schema is not None and schema != COORDINATOR_SCHEMA:
            raise ValueError(f'Unsupported V9 control schema: {schema}')
        raw_schedules = raw.get('schedules', ())
        if isinstance(raw_schedules, dict):
            schedules = tuple((str(k), _schedule_to_dict(_schedule_from_dict(v))) for k, v in raw_schedules.items())
        else:
            schedules = tuple((str(k), _schedule_to_dict(_schedule_from_dict(v))) for k, v in raw_schedules)
        return cls(
            preset=str(raw.get('preset', 'custom')),
            pose_gain=float(raw.get('pose_gain', 1.0)),
            hand_gain=float(raw.get('hand_gain', 1.0)),
            face_gain=float(raw.get('face_gain', 1.0)),
            interaction_gain=float(raw.get('interaction_gain', 1.0)),
            schedules=schedules,
            spatial=SpatialDecouplingConfigV9.from_dict(raw.get('spatial')),
            residual_cap=ResidualCapConfigV9.from_dict(raw.get('residual_cap')),
        )

    @classmethod
    def e0_baseline(cls) -> 'ControlConfigV9':
        """E0: Original V8 behavior (bit-for-bit identical)."""
        return cls(preset='e0_baseline')

    @classmethod
    def e1_pose_late_decay(cls) -> 'ControlConfigV9':
        """E1: Body + PoseLink late denoising decay to test over-constrained global pose."""
        return cls(
            preset='e1_pose_late_decay',
            schedules=(
                ('body', _pw((0.0, 1.0), (0.45, 1.0), (0.75, 0.55), (1.0, 0.20))),
                ('poselink', _pw((0.0, 1.0), (0.40, 1.0), (0.70, 0.45), (1.0, 0.15))),
            ),
        )

    @classmethod
    def e2_face_late_boost(cls) -> 'ControlConfigV9':
        """E2: E1 + Face sub-branch coarse-to-fine temporal decoupling and late detail boost."""
        return cls(
            preset='e2_face_late_boost',
            schedules=(
                ('body', _pw((0.0, 1.0), (0.45, 1.0), (0.75, 0.55), (1.0, 0.20))),
                ('poselink', _pw((0.0, 1.0), (0.40, 1.0), (0.70, 0.45), (1.0, 0.15))),
                ('face_geometry', _pw((0.0, 0.85), (0.35, 1.05), (0.70, 0.85), (1.0, 0.50))),
                ('face_identity', _pw((0.0, 0.50), (0.35, 0.95), (0.70, 1.15), (1.0, 1.25))),
                ('face_texture', _pw((0.0, 0.30), (0.40, 0.80), (0.75, 1.20), (1.0, 1.35))),
                ('detail', _pw((0.0, 0.20), (0.45, 0.70), (0.75, 1.20), (1.0, 1.35))),
            ),
        )

    @classmethod
    def e3_hand_schedule(cls) -> 'ControlConfigV9':
        """E3: E1 + external Contact Hand V3 schedule (preserving internal TypedDenoiseGate)."""
        return cls(
            preset='e3_hand_schedule',
            schedules=(
                ('body', _pw((0.0, 1.0), (0.45, 1.0), (0.75, 0.55), (1.0, 0.20))),
                ('poselink', _pw((0.0, 1.0), (0.40, 1.0), (0.70, 0.45), (1.0, 0.15))),
                ('contact_hand', _pw((0.0, 0.75), (0.25, 1.15), (0.65, 1.30), (1.0, 1.15))),
            ),
        )

    @classmethod
    def e4_spatial_decoupled(cls) -> 'ControlConfigV9':
        """E4: E2 + E3 + dynamic soft spatial control handover over visible Hand/Face masks."""
        return cls(
            preset='e4_spatial_decoupled',
            schedules=(
                ('body', _pw((0.0, 1.0), (0.45, 1.0), (0.75, 0.55), (1.0, 0.20))),
                ('poselink', _pw((0.0, 1.0), (0.40, 1.0), (0.70, 0.45), (1.0, 0.15))),
                ('face_geometry', _pw((0.0, 0.85), (0.35, 1.05), (0.70, 0.85), (1.0, 0.50))),
                ('face_identity', _pw((0.0, 0.50), (0.35, 0.95), (0.70, 1.15), (1.0, 1.25))),
                ('face_texture', _pw((0.0, 0.30), (0.40, 0.80), (0.75, 1.20), (1.0, 1.35))),
                ('detail', _pw((0.0, 0.20), (0.45, 0.70), (0.75, 1.20), (1.0, 1.35))),
                ('contact_hand', _pw((0.0, 0.75), (0.25, 1.15), (0.65, 1.30), (1.0, 1.15))),
            ),
            spatial=SpatialDecouplingConfigV9(
                enabled=True,
                beta_hand=Schedule('cosine', 0.25, 1.0, 0.0, 0.70),
                beta_face=Schedule('cosine', 0.30, 1.0, 0.0, 0.70),
                apply_to_body=True,
                apply_to_poselink=True,
                attenuate_interaction=False,
                min_pose_retention=0.25,
                preserve_contact_floor=0.50,
                mask_blur_kernel=3,
            ),
        )

    @classmethod
    def e5_residual_capped(cls, caps: tuple[tuple[str, float], ...] | None = None) -> 'ControlConfigV9':
        """E5: E4 + relative residual magnitude constraint (caps calibratable from diagnostics)."""
        base = cls.e4_spatial_decoupled()
        default_caps = (
            ('body', 0.025),
            ('poselink', 0.032),
            ('face', 0.035),
            ('contact_hand', 2.00),
        )
        return replace(
            base,
            preset='e5_residual_capped',
            residual_cap=ResidualCapConfigV9(
                enabled=True,
                mode='active_roi_rms',
                soft=False,
                caps=default_caps if caps is None else tuple(caps),
            ),
        )

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> 'ControlConfigV9':
        presets = {
            'e0_baseline': cls.e0_baseline,
            'e0': cls.e0_baseline,
            'e1_pose_late_decay': cls.e1_pose_late_decay,
            'e1': cls.e1_pose_late_decay,
            'e2_face_late_boost': cls.e2_face_late_boost,
            'e2': cls.e2_face_late_boost,
            'e3_hand_schedule': cls.e3_hand_schedule,
            'e3': cls.e3_hand_schedule,
            'e4_spatial_decoupled': cls.e4_spatial_decoupled,
            'e4': cls.e4_spatial_decoupled,
            'e5_residual_capped': cls.e5_residual_capped,
            'e5': cls.e5_residual_capped,
        }
        key = name.strip().lower()
        if key not in presets:
            raise ValueError(f'Unknown V9 preset: {name!r}; expected one of {sorted(presets)}')
        cfg = presets[key]()
        return replace(cfg, **overrides) if overrides else cfg
