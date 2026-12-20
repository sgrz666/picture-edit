"""Native Full V9.1 runtime: V8/V9 Body+PoseLink+Hand + Identity-Only NativeFaceIDAdapter."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import warnings

import torch
from torch import nn

from ...contact_hand_adapter.model import AdapterConfig
from ...native_faceid.contracts import FACEID_SCHEMA, FACEID_SCHEMA_V1, FaceIDConfig
from ...native_faceid.runtime import NativeFaceIDAdapter
from ..native_depth_runtime import _check_state
from ..native_dual_runtime import ARCHITECTURE as BASE_ARCH, NativeDualRuntime
from ..native_v5.contracts import NativeConfigV5, NativeControlOptionsV5
from ..native_v8.runtime import ARCHITECTURE as V8_ARCH, NativeFullRuntimeV8
from ..native_v9.runtime import ARCHITECTURE as V9_ARCH, NativeFullRuntimeV9
from .contracts import (
    ARCHITECTURE,
    COORDINATOR_SCHEMA_V91,
    FACEID_PREFIX,
    RETIRED_LEGACY_FACE_PREFIXES,
    RETIRED_LEGACY_HAND_PREFIXES,
    RESIDUAL_SOURCE,
    ControlConfigV91,
)
from .coordinator import DenoiseControlCoordinatorV91

_LEGACY_RETIRED_PROFILES = frozenset({
    'face-heads', 'face-full', 'detail-heads', 'detail-full', 'hand-heads', 'hand-full',
})
_V91_CUSTOM_PROFILES = frozenset({'faceid-only', 'faceid-heads'})


class NativeFullRuntimeV91(NativeFullRuntimeV8):
    """Native Full V9.1: retires legacy Face/Detail modules and integrates Identity-Only FaceID."""

    _legacy_hand = False
    _legacy_face = False

    def __init__(
        self,
        base=None,
        config=None,
        *,
        contact_config=None,
        faceid_config: FaceIDConfig | None = None,
        control_config: ControlConfigV91 | None = None,
        base_sha: str,
        profile: str = 'frozen',
        **kwargs,
    ):
        config = config or NativeConfigV5()
        contact_config = contact_config or AdapterConfig()
        self.faceid_config = faceid_config or FaceIDConfig(base_width=config.hidden_dim)
        self.control_config = control_config or ControlConfigV91.v91_default()
        if not isinstance(self.faceid_config, FaceIDConfig):
            raise TypeError('faceid_config must be FaceIDConfig')
        if not isinstance(self.control_config, ControlConfigV91):
            raise TypeError('control_config must be ControlConfigV91')
        if self.faceid_config.base_width != config.hidden_dim or self.faceid_config.layers[-1] >= config.num_layers:
            raise ValueError('FaceIDConfig width or injection layers disagree with Qwen/Native config')

        super().__init__(base, config, contact_config=contact_config, base_sha=base_sha, profile='frozen', **kwargs)
        # Retire all legacy Face, Detail, and Hand modules from the V9.1 active graph.
        self.face_preparer = None
        self.face_controller = None
        self.detail_bridge = None
        self.hand_preparer = None
        self.hand_controller = None

        self.faceid_adapter = NativeFaceIDAdapter(self.faceid_config)
        self.coordinator = DenoiseControlCoordinatorV91(self.control_config)
        self.set_trainability(profile)

    def _additional_parameter_group(self, name: str) -> str:
        if name.startswith(FACEID_PREFIX):
            rel = name[len(FACEID_PREFIX):]
            if rel.startswith('attention.output_heads.'):
                return 'face_id_heads'
            if rel.startswith('attention.semantic_gate.'):
                return 'face_id_gate'
            return 'face_id_core'
        return super()._additional_parameter_group(name)

    def set_trainability(self, profile: str = 'frozen', *, overrides: dict[str, bool] | None = None):
        if profile in _LEGACY_RETIRED_PROFILES:
            raise ValueError(f'V9.1 retired legacy profile {profile!r}; use faceid-only/faceid-heads or explicit overrides')
        if profile in _V91_CUSTOM_PROFILES:
            existing = set(self.named_parameter_groups())
            base_overrides = {
                k: True
                for k in (('face_id_heads', 'face_id_gate', 'face_id_core') if profile == 'faceid-only' else ('face_id_heads', 'face_id_gate'))
                if k in existing
            }
            merged = {**base_overrides, **(overrides or {})}
            super().set_trainability('frozen', overrides=merged)
            self.profile = profile
            return self
        return super().set_trainability(profile, overrides=overrides)

    def set_control_config(self, control_config: ControlConfigV91) -> 'NativeFullRuntimeV91':
        if not isinstance(control_config, ControlConfigV91):
            raise TypeError('ControlConfigV91 required')
        self.control_config = control_config
        self.coordinator.set_config(control_config)
        return self

    def set_ablation(self, **switches):
        """Apply V7 PoseLink inference switches cleanly even with legacy face_controller retired."""
        allowed = {'mask_pose_fusion', 'spatial_rope', 'geometry_contact', 'identity_modulation'}
        unknown = set(switches) - allowed
        if unknown:
            raise ValueError('Unknown V7/V9.1 ablation switches: ' + ', '.join(sorted(unknown)))
        config = replace(self.pose_config, **switches)
        self.pose_config = config
        self.poselink.config = config
        return self

    def get_extra_state(self):
        header = super().get_extra_state()
        header.pop('face_tokens', None)
        return {
            **header,
            'architecture': ARCHITECTURE,
            'faceid_schema': FACEID_SCHEMA,
            'faceid_config': self.faceid_config.to_dict(),
            'coordinator_schema': COORDINATOR_SCHEMA_V91,
            'control_config_v91': self.control_config.to_dict(),
            'legacy_face_policy': 'retired_disabled',
            'detail_region_policy': 'disabled_in_v91',
        }

    def encode(self, batch, *, options=None, **kwargs):
        options = options or NativeControlOptionsV5(face=False, hand=False, detail=False)
        if options.face or options.detail or options.hand:
            raise ValueError('V9.1 forbids activating legacy face, detail, or hand block controls simultaneously with FaceID')
        prepared = super().encode(batch, options=options, **kwargs)
        metadata = tuple({**row, 'architecture': ARCHITECTURE} for row in prepared.metadata)
        return replace(prepared, core=replace(prepared.core, metadata=metadata), metadata=metadata).validate()

    def checkpoint_payload(self, *, metadata):
        return {**super().checkpoint_payload(metadata=metadata), 'architecture': ARCHITECTURE}

    def parameter_summary(self) -> dict:
        groups = self.named_parameter_groups()
        by_group = {
            k: {
                'tensors': len(rows),
                'parameters': sum(p.numel() for _, p in rows),
                'trainable': sum(p.numel() for _, p in rows if p.requires_grad),
            }
            for k, rows in sorted(groups.items())
            if rows
        }
        total = sum(p.numel() for p in self.parameters())
        faceid_total = sum(p.numel() for p in self.faceid_adapter.parameters())
        inherited_total = total - faceid_total
        return {
            'architecture': ARCHITECTURE,
            'total_parameters': total,
            'total_millions': round(total / 1e6, 3),
            'inherited_parameters': inherited_total,
            'inherited_millions': round(inherited_total / 1e6, 3),
            'new_faceid_parameters': faceid_total,
            'new_faceid_millions': round(faceid_total / 1e6, 3),
            'faceid_breakdown': self.faceid_adapter.parameter_report(),
            'groups': by_group,
        }

    @classmethod
    def _checkpoint_arguments(cls, cfg):
        return {
            **super()._checkpoint_arguments(cfg),
            'faceid_config': FaceIDConfig.from_dict(cfg.get('faceid_config')),
            'control_config': ControlConfigV91.from_dict(cfg.get('control_config_v91')),
        }

    @classmethod
    def _verify_header_match(cls, saved_cfg: dict, rebuilt_cfg: dict) -> None:
        """Strictly match V9.1.1 headers exactly; allow explicit V9.1 -> V9.1.1 schema compatibility."""
        if rebuilt_cfg == saved_cfg:
            return
        normalized = deepcopy(saved_cfg)
        # Only the known pre-static header may omit the residual source.
        if 'control_config_v91' in normalized:
            normalized['control_config_v91'].setdefault('residual_source', RESIDUAL_SOURCE)
        # Allow reading historical V9.1 checkpoints (schema native_faceid_v1) without mutating their weights.
        if saved_cfg.get('faceid_schema') == FACEID_SCHEMA_V1 and saved_cfg.get('faceid_config', {}).get('schema') == FACEID_SCHEMA_V1:
            normalized['faceid_schema'] = FACEID_SCHEMA
            normalized['faceid_config'] = FaceIDConfig.from_dict(saved_cfg['faceid_config']).to_dict()
            normalized['control_config_v91'] = ControlConfigV91.from_dict(saved_cfg.get('control_config_v91')).to_dict()
        if rebuilt_cfg != normalized:
            raise ValueError('Native V9.1/V9.1.1 strict architecture/schema header differs')

    @classmethod
    def _rebuild_checkpoint(cls, saved):
        cfg, state = saved['runtime_config'], saved['state_dict']
        base = NativeDualRuntime.from_checkpoint({
            'architecture': BASE_ARCH,
            'runtime_config': cfg['base'],
            'state_dict': {k[5:]: v for k, v in state.items() if k.startswith('base.')},
            'trainability': saved['base_trainability'],
            'metadata': deepcopy(saved.get('metadata', {}).get('base_provenance', {})),
        })
        result = cls(
            base,
            NativeConfigV5.from_dict(cfg['config']),
            profile=saved['profile'],
            **cls._checkpoint_arguments(cfg),
        )
        result.set_trainability(saved['profile'], overrides=saved['trainability'])
        cls._verify_header_match(cfg, result.get_extra_state())
        if state.get('_extra_state') != cfg:
            raise ValueError('Native V9.1 checkpoint runtime_config and state header differ')
        if 'residual_source' not in cfg.get('control_config_v91', {}):
            warnings.warn(
                f'Loading pre-static V9.1 weights for {RESIDUAL_SOURCE}. '
                'Predictions differ from the original Qwen-hidden architecture.',
                stacklevel=2,
            )
        load_state = {**state, '_extra_state': result.get_extra_state()}
        _check_state(load_state, result.state_dict())
        result.load_state_dict(load_state, strict=True)
        meta = saved.get('metadata', {})
        result.inheritance_report = deepcopy(meta.get('inheritance', {}))
        for dest, key in (
            ('source_provenance', 'appearance_sources'),
            ('local_provenance', 'local_sources'),
            ('detail_provenance', 'detail_sources'),
        ):
            setattr(result, dest, deepcopy(meta.get(key, {})))
        return result

    @classmethod
    def from_checkpoint(cls, saved):
        if saved.get('architecture') != ARCHITECTURE:
            raise ValueError('V9.1 exact rebuild requires a Native V9.1 checkpoint')
        return cls._rebuild_checkpoint(saved)

    @classmethod
    def from_v91_checkpoint(
        cls,
        saved,
        *,
        faceid_config: FaceIDConfig | None = None,
        control_config: ControlConfigV91 | None = None,
        profile: str = 'frozen',
    ) -> 'NativeFullRuntimeV91':
        """Strictly migrate a Native V9.1 checkpoint -> V9.1.1 with explicit 4-way tensor accounting.

        - Inherits every unchanged tensor bit-for-bit (Body, PoseLink, Interaction, Contact Hand V3,
          and all unchanged FaceID tensors such as Resampler, K/V, Low-Rank Output Heads, Gate MLP).
        - Explicitly accounts for replaced/new/retired keys (e.g., head_mean q_proj -> native_lowrank
          q_down/q_up, or Resampler preset swap). Never uses strict=False or silent missing keys.
        """
        if saved.get('architecture') != ARCHITECTURE:
            raise ValueError(f'from_v91_checkpoint requires a native_full_v91 checkpoint, got {saved.get("architecture")!r}')
        previous = cls.from_checkpoint(saved)
        if faceid_config is None:
            prev_dict = previous.faceid_config.to_dict()
            prev_dict['semantic_query_mode'] = 'native_lowrank'
            prev_dict['semantic_gate_enabled'] = True
            prev_dict['semantic_query_rank'] = 64
            cfg_faceid = FaceIDConfig.from_dict(prev_dict)
        else:
            cfg_faceid = faceid_config
        cfg_ctrl = control_config or ControlConfigV91.from_dict(previous.control_config.to_dict())

        result = cls(
            previous.base,
            previous.config,
            contact_config=previous.contact_hand_adapter.config,
            faceid_config=cfg_faceid,
            control_config=cfg_ctrl,
            base_sha=previous.qwen_base_sha,
            profile='frozen',
            bps_convention=previous.bps_convention,
            face_parameter_basis=previous.face_parameter_basis,
            pose_config=previous.pose_config,
        )
        old_state = previous.state_dict()
        new_state = result.state_dict()

        inherited: dict[str, torch.Tensor] = {}
        replaced_keys: list[str] = []
        new_keys: list[str] = []
        retired_keys: list[str] = []

        # Explicitly categorize every key across old_state and new_state (ZERO silent missing keys!)
        for key, new_val in new_state.items():
            if key == '_extra_state':
                continue
            if not key.startswith(FACEID_PREFIX):
                if key not in old_state:
                    raise ValueError(f'Non-FaceID tensor missing in V9.1 parent checkpoint: {key}')
                old_val = old_state[key]
                if torch.is_tensor(new_val) and (old_val.shape != new_val.shape or old_val.dtype != new_val.dtype):
                    raise ValueError(f'Non-FaceID tensor shape/dtype mismatch during V9.1->V9.1.1 migration: {key}')
                inherited[key] = old_val.clone() if torch.is_tensor(old_val) else deepcopy(old_val)
                continue

            # FaceID tensor: inherit if identical key/shape/dtype exists in parent; else track explicitly!
            if key in old_state:
                old_val = old_state[key]
                if torch.is_tensor(new_val) and torch.is_tensor(old_val) and old_val.shape == new_val.shape and old_val.dtype == new_val.dtype:
                    inherited[key] = old_val.clone()
                else:
                    replaced_keys.append(key)
            else:
                new_keys.append(key)

        for key in old_state:
            if key == '_extra_state':
                continue
            if key not in new_state:
                if not key.startswith(FACEID_PREFIX):
                    raise ValueError(f'Unexpected retired non-FaceID tensor during V9.1->V9.1.1 migration: {key}')
                retired_keys.append(key)

        # Verify every new/replaced/retired FaceID key is legitimately explained by declared config deltas.
        gate_changed = (
            previous.faceid_config.semantic_query_mode != cfg_faceid.semantic_query_mode
            or previous.faceid_config.semantic_query_rank != cfg_faceid.semantic_query_rank
            or previous.faceid_config.semantic_gate_hidden_dim != cfg_faceid.semantic_gate_hidden_dim
        )
        resampler_changed = any(
            getattr(previous.faceid_config, f) != getattr(cfg_faceid, f)
            for f in ('resampler_width', 'resampler_depth', 'resampler_heads', 'num_id_tokens')
        )
        kv_changed = (
            previous.faceid_config.share_kv_across_layers != cfg_faceid.share_kv_across_layers
            or previous.faceid_config.layers != cfg_faceid.layers
            or previous.faceid_config.output_rank != cfg_faceid.output_rank
        )
        for k in sorted(set(new_keys) | set(replaced_keys) | set(retired_keys)):
            rel = k[len(FACEID_PREFIX):]
            if rel.startswith('attention.semantic_gate.'):
                if not (gate_changed or resampler_changed or kv_changed):
                    raise ValueError(f'Unexplained semantic_gate key delta during migration: {k}')
            elif rel.startswith('resampler.') or rel.startswith(('attention.k_proj', 'attention.v_proj', 'attention.k_norm', 'attention.v_norm')):
                if not (resampler_changed or kv_changed):
                    raise ValueError(f'Unexplained resampler/kv key delta during migration: {k}')
            elif rel.startswith('attention.output_heads.'):
                if not kv_changed:
                    raise ValueError(f'Unexplained output_heads key delta during migration: {k}')
            else:
                raise ValueError(f'Unexplained FaceID key delta during migration: {k}')

        merged = {
            '_extra_state': new_state['_extra_state'],
            **inherited,
            **{k: new_state[k] for k in replaced_keys},
            **{k: new_state[k] for k in new_keys},
        }
        _check_state(merged, new_state)
        result.load_state_dict(merged, strict=True)

        # Strict bit-for-bit verification of every inherited tensor against V9.1 parent.
        reloaded = result.state_dict()
        for key, expected in inherited.items():
            if torch.is_tensor(expected) and not torch.equal(reloaded[key].cpu(), expected.cpu()):
                raise RuntimeError('Inherited tensor drift detected in V9.1->V9.1.1 migration: ' + key)

        def _count_params(state_map, keys):
            return sum(state_map[k].numel() for k in keys if torch.is_tensor(state_map[k]))

        result.inheritance_report = {
            'migration_kind': 'v91_to_v911',
            'source_architecture': ARCHITECTURE,
            'source_faceid_schema': saved['runtime_config'].get('faceid_schema'),
            'target_faceid_schema': FACEID_SCHEMA,
            'parent_inheritance': deepcopy(previous.inheritance_report),
            'inherited_tensors': sum(1 for v in inherited.values() if torch.is_tensor(v)),
            'inherited_parameters': sum(v.numel() for v in inherited.values() if torch.is_tensor(v)),
            'replaced_tensors': len(replaced_keys),
            'replaced_parameters': _count_params(reloaded, replaced_keys),
            'replaced_keys': sorted(replaced_keys),
            'new_tensors': len(new_keys),
            'new_parameters': _count_params(reloaded, new_keys),
            'new_keys': sorted(new_keys),
            'retired_tensors': len(retired_keys),
            'retired_parameters': _count_params(old_state, retired_keys),
            'retired_keys': sorted(retired_keys),
            'legacy_face_active': False,
            'optimizer_inherited': False,
            'rng_inherited': False,
            'strict_tensor_verified': True,
        }
        for name in ('source_provenance', 'local_provenance', 'detail_provenance'):
            setattr(result, name, deepcopy(getattr(previous, name)))
        result.set_trainability(profile)
        return result

    @classmethod
    def from_v8_or_v9_checkpoint(
        cls,
        saved,
        *,
        faceid_config: FaceIDConfig | None = None,
        control_config: ControlConfigV91 | None = None,
        profile: str = 'frozen',
    ) -> 'NativeFullRuntimeV91':
        """Migrate V8 or V9 checkpoint -> V9.1: inherit Body/PoseLink/Interaction/Hand strictly, retire legacy Face, init new FaceID."""
        arch = saved.get('architecture')
        if arch not in (V8_ARCH, V9_ARCH):
            raise ValueError(f'V9.1 migration requires a native_full_v8 or native_full_v9 checkpoint, got {arch!r}')
        previous = NativeFullRuntimeV9.from_any_checkpoint(saved)
        cfg_faceid = faceid_config or FaceIDConfig(base_width=previous.config.hidden_dim)
        cfg_ctrl = control_config or ControlConfigV91.v91_default()

        result = cls(
            previous.base,
            previous.config,
            contact_config=previous.contact_hand_adapter.config,
            faceid_config=cfg_faceid,
            control_config=cfg_ctrl,
            base_sha=previous.qwen_base_sha,
            profile='frozen',
            bps_convention=previous.bps_convention,
            face_parameter_basis=previous.face_parameter_basis,
            pose_config=previous.pose_config,
        )
        old_state = previous.state_dict()
        new_state = result.state_dict()

        retired_prefixes = RETIRED_LEGACY_FACE_PREFIXES + RETIRED_LEGACY_HAND_PREFIXES
        inherited = {}
        retired_face_keys = []
        for key, value in old_state.items():
            if key == '_extra_state':
                continue
            if key.startswith(retired_prefixes):
                retired_face_keys.append(key)
                continue
            if key not in new_state:
                raise ValueError('Inherited V8/V9 tensor has no V9.1 destination: ' + key)
            inherited[key] = value.clone() if torch.is_tensor(value) else deepcopy(value)

        new_faceid_keys = sorted(k for k in new_state if k.startswith(FACEID_PREFIX))
        merged = {'_extra_state': new_state['_extra_state'], **inherited, **{k: new_state[k] for k in new_faceid_keys}}
        _check_state(merged, new_state)
        result.load_state_dict(merged, strict=True)

        # Strict bit-for-bit verification of every inherited tensor against parent.
        reloaded = result.state_dict()
        for key, expected in inherited.items():
            if torch.is_tensor(expected) and not torch.equal(reloaded[key].cpu(), expected.cpu()):
                raise RuntimeError('Inherited tensor drift detected: ' + key)

        inherited_tensor_count = sum(1 for v in inherited.values() if torch.is_tensor(v))
        inherited_param_count = sum(v.numel() for k, v in inherited.items() if torch.is_tensor(v))
        retired_tensor_count = sum(1 for k in retired_face_keys if torch.is_tensor(old_state[k]))
        retired_param_count = sum(old_state[k].numel() for k in retired_face_keys if torch.is_tensor(old_state[k]))
        new_tensor_count = sum(1 for k in new_faceid_keys if torch.is_tensor(reloaded[k]))
        new_param_count = sum(reloaded[k].numel() for k in new_faceid_keys if torch.is_tensor(reloaded[k]))

        result.inheritance_report = {
            'source_architecture': arch,
            'parent_inheritance': deepcopy(previous.inheritance_report),
            'inherited_tensors': inherited_tensor_count,
            'inherited_parameters': inherited_param_count,
            'retired_legacy_face_tensors': retired_tensor_count,
            'retired_legacy_face_parameters': retired_param_count,
            'retired_legacy_face_keys': sorted(retired_face_keys),
            'new_faceid_tensors': new_tensor_count,
            'new_faceid_parameters': new_param_count,
            'new_faceid_keys': new_faceid_keys,
            'legacy_face_active': False,
            'optimizer_inherited': False,
            'rng_inherited': False,
            'strict_tensor_verified': True,
        }
        for name in ('source_provenance', 'local_provenance', 'detail_provenance'):
            setattr(result, name, deepcopy(getattr(previous, name)))
        result.set_trainability(profile)
        return result

    @classmethod
    def from_v7_checkpoint(cls, saved, adapter, *, base_sha):
        raise ValueError('V9.1 initialization requires a V8 or V9 checkpoint via from_v8_or_v9_checkpoint')
