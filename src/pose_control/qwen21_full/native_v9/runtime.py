"""Native Full V9 runtime: V8 modules unified under DenoiseControlCoordinator."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch
from torch import nn

from ..native_depth_runtime import _check_state
from ..native_v5.contracts import NativeControlOptionsV5
from ..native_v8.runtime import ARCHITECTURE as V8_ARCH, NativeFullRuntimeV8
from .contracts import ARCHITECTURE, COORDINATOR_SCHEMA, ControlConfigV9
from .coordinator import DenoiseControlCoordinator


class NativeFullRuntimeV9(NativeFullRuntimeV8):
    def __init__(
        self,
        base=None,
        config=None,
        *,
        contact_config=None,
        base_sha,
        profile='frozen',
        control_config: ControlConfigV9 | None = None,
        **kwargs,
    ):
        self.control_config = control_config or ControlConfigV9.e0_baseline()
        if not isinstance(self.control_config, ControlConfigV9):
            raise TypeError('control_config must be a ControlConfigV9')
        super().__init__(base, config, contact_config=contact_config, base_sha=base_sha, profile=profile, **kwargs)
        self.coordinator = DenoiseControlCoordinator(self.control_config)

    def set_control_config(self, control_config: ControlConfigV9) -> 'NativeFullRuntimeV9':
        """Switch V9 control schedules/spatial/caps without mutating any learned weights."""
        if not isinstance(control_config, ControlConfigV9):
            raise TypeError('ControlConfigV9 required')
        self.control_config = control_config
        self.coordinator.set_config(control_config)
        return self

    def get_extra_state(self):
        header = super().get_extra_state()
        return {
            **header,
            'architecture': ARCHITECTURE,
            'coordinator_schema': COORDINATOR_SCHEMA,
            'control_config_v9': self.control_config.to_dict(),
        }

    def encode(self, batch, *, options=None, **kwargs):
        options = options or NativeControlOptionsV5(hand=False)
        if options.hand:
            raise ValueError('V9 requires hand=False for Native block controls; bind Contact Hand separately')
        prepared = super().encode(batch, options=options, **kwargs)
        metadata = tuple({**row, 'architecture': ARCHITECTURE} for row in prepared.metadata)
        return replace(prepared, core=replace(prepared.core, metadata=metadata), metadata=metadata).validate()

    def checkpoint_payload(self, *, metadata):
        return {**super().checkpoint_payload(metadata=metadata), 'architecture': ARCHITECTURE}

    @classmethod
    def _checkpoint_arguments(cls, cfg):
        return {
            **super()._checkpoint_arguments(cfg),
            'control_config': ControlConfigV9.from_dict(cfg.get('control_config_v9')),
        }

    @classmethod
    def from_checkpoint(cls, saved):
        if saved.get('architecture') != ARCHITECTURE:
            raise ValueError('V9 exact rebuild requires a Native V9 checkpoint')
        return cls._rebuild_checkpoint(saved)

    @classmethod
    def from_v8_runtime(
        cls,
        previous: NativeFullRuntimeV8,
        *,
        control_config: ControlConfigV9 | None = None,
    ) -> 'NativeFullRuntimeV9':
        """Wrap an already loaded V8 runtime into V9 with zero weight copy or mutation."""
        if not isinstance(previous, NativeFullRuntimeV8):
            raise TypeError('NativeFullRuntimeV8 required')
        cfg = control_config or ControlConfigV9.e0_baseline()
        if not isinstance(cfg, ControlConfigV9):
            raise TypeError('ControlConfigV9 required')
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        for attr in (
            'config', 'bps_convention', 'face_parameter_basis', 'pose_config',
            'qwen_base_sha', 'profile', 'trainability', 'inheritance_report',
            'source_provenance', 'local_provenance', 'detail_provenance',
        ):
            if hasattr(previous, attr):
                setattr(result, attr, deepcopy(getattr(previous, attr)))
        for mod_name in (
            'base', 'interaction_head', 'strength', 'face_preparer', 'face_controller',
            'hand_preparer', 'hand_controller', 'detail_bridge', 'poselink', 'contact_hand_adapter',
        ):
            if hasattr(previous, mod_name):
                setattr(result, mod_name, getattr(previous, mod_name))
        result.control_config = cfg
        result.coordinator = DenoiseControlCoordinator(cfg)
        return result

    @classmethod
    def from_v8_checkpoint(
        cls,
        saved,
        *,
        control_config: ControlConfigV9 | None = None,
    ) -> 'NativeFullRuntimeV9':
        """Strictly load a V8 checkpoint into NativeFullRuntimeV9 with verified tensor equality."""
        if saved.get('architecture') != V8_ARCH:
            raise ValueError('from_v8_checkpoint requires a Native V8 checkpoint')
        previous = NativeFullRuntimeV8.from_checkpoint(saved)
        result = cls.from_v8_runtime(previous, control_config=control_config)
        # Verify zero tensor drift vs saved V8 state_dict.
        v9_state = result.state_dict()
        v8_state = saved['state_dict']
        for key, value in v8_state.items():
            if key == '_extra_state':
                continue
            if key not in v9_state:
                raise ValueError('V8 tensor missing in V9 runtime: ' + key)
            if torch.is_tensor(value) and not torch.equal(v9_state[key].cpu(), value.cpu()):
                raise ValueError('V8->V9 tensor mismatch: ' + key)
        return result

    @classmethod
    def from_any_checkpoint(
        cls,
        saved,
        *,
        control_config: ControlConfigV9 | None = None,
    ) -> 'NativeFullRuntimeV9':
        """Load either a Native V9 or Native V8 checkpoint cleanly."""
        arch = saved.get('architecture')
        if arch == ARCHITECTURE:
            rt = cls.from_checkpoint(saved)
            return rt.set_control_config(control_config) if control_config is not None else rt
        if arch == V8_ARCH:
            return cls.from_v8_checkpoint(saved, control_config=control_config)
        raise ValueError(f'Expected native_full_v8 or native_full_v9 checkpoint, got {arch!r}')
