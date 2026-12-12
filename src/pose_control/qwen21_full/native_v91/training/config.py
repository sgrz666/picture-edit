"""Configuration schema for Native V9.1 / V9.1.1 training and RL."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar
import math

from ....native_faceid.contracts import FaceIDConfig
from ...native_v62.training.config import absolute_path, construct, reference_syntax, stage_preset
from ...native_v7.losses import PaperLossConfig
from ...native_v7.training import TrainingConfigV7
from ..contracts import ControlConfigV91

SCHEMA = 'native_v91_training_v1'
DEFAULT_ANTELOPE_DIR = '/data/shangguanrz/pic-edit-models/repo-models/antelopev2'


@dataclass(frozen=True)
class TrainingConfigV91(TrainingConfigV7):
    expected_schema: ClassVar[str] = SCHEMA
    schema: str = SCHEMA
    antelope_dir: str = DEFAULT_ANTELOPE_DIR
    faceid_cache_dir: str | None = None
    contact_hand_strength: float = 0.25
    faceid_strength: float = 1.0
    control_config_v91: ControlConfigV91 = field(default_factory=ControlConfigV91.v91_default)
    faceid_config: FaceIDConfig | None = None
    policy_profile: str = 'joint-heads'

    def __post_init__(self):
        if isinstance(self.control_config_v91, dict):
            object.__setattr__(self, 'control_config_v91', ControlConfigV91.from_dict(self.control_config_v91))
        if not isinstance(self.control_config_v91, ControlConfigV91):
            raise ValueError('Explicit ControlConfigV91 required')
        if isinstance(self.faceid_config, dict):
            object.__setattr__(self, 'faceid_config', FaceIDConfig.from_dict(self.faceid_config))
        if self.faceid_config is not None and not isinstance(self.faceid_config, FaceIDConfig):
            raise ValueError('Explicit FaceIDConfig or None required')
        if not self.antelope_dir or not absolute_path(self.antelope_dir):
            raise ValueError('Absolute antelope_dir required for Native V9.1 FaceID')
        if self.faceid_cache_dir is not None and not absolute_path(self.faceid_cache_dir):
            raise ValueError('Absolute faceid_cache_dir required when provided')
        for name in ('contact_hand_strength', 'faceid_strength'):
            val = getattr(self, name)
            if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not isinstance(self.policy_profile, str) or not self.policy_profile:
            raise ValueError('Non-empty policy_profile required')
        super().__post_init__()

    def record(self):
        result = super().record()
        result['control_config_v91'] = self.control_config_v91.to_dict()
        result['faceid_config'] = None if self.faceid_config is None else self.faceid_config.to_dict()
        return result

    @classmethod
    def from_dict(cls, raw):
        raw = dict(raw)
        if 'control_config_v91' in raw and isinstance(raw['control_config_v91'], dict):
            raw['control_config_v91'] = ControlConfigV91.from_dict(raw['control_config_v91'])
        if 'faceid_config' in raw and isinstance(raw['faceid_config'], dict):
            raw['faceid_config'] = FaceIDConfig.from_dict(raw['faceid_config'])
        return super().from_dict(raw)

    @classmethod
    def from_v7_config(
        cls,
        v7_cfg: TrainingConfigV7 | dict[str, Any],
        *,
        initialization: dict[str, Any],
        antelope_dir: str = DEFAULT_ANTELOPE_DIR,
        faceid_cache_dir: str | None = None,
        contact_hand_strength: float = 0.25,
        faceid_strength: float = 1.0,
        control_config_v91: ControlConfigV91 | None = None,
        faceid_config: FaceIDConfig | None = None,
        policy_profile: str = 'joint-heads',
    ) -> 'TrainingConfigV91':
        """Adapt a V7 dataset/cache manifest into a V9.1/V9.1.1 configuration."""
        base_dict = v7_cfg.record() if isinstance(v7_cfg, TrainingConfigV7) else dict(v7_cfg)
        base_dict['schema'] = SCHEMA
        base_dict['initialization'] = dict(initialization)
        base_dict['antelope_dir'] = str(antelope_dir)
        base_dict['faceid_cache_dir'] = None if faceid_cache_dir is None else str(faceid_cache_dir)
        base_dict['contact_hand_strength'] = float(contact_hand_strength)
        base_dict['faceid_strength'] = float(faceid_strength)
        base_dict['control_config_v91'] = (control_config_v91 or ControlConfigV91.v91_default()).to_dict()
        base_dict['faceid_config'] = None if faceid_config is None else faceid_config.to_dict()
        base_dict['policy_profile'] = policy_profile
        # Remove retired/optional V7-only RL overrides when adapting for RL
        if 'paper_loss' in base_dict and isinstance(base_dict['paper_loss'], dict):
            base_dict['paper_loss'] = {'person_fm': 0.0, 'contact_fm': 0.0, 'identity_contrastive': 0.0,
                                       'temperature': base_dict['paper_loss'].get('temperature', 0.07)}
        base_dict.pop('preservation', None)
        base_dict.pop('preservation_index', None)
        return cls.from_dict(base_dict)
