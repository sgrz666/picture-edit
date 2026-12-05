"""Native V7 body and face control with an independently inherited Contact Hand V3."""

from copy import deepcopy
from dataclasses import asdict, replace

import torch

from ...contact_hand_adapter.model import AdapterConfig, ContactHandAdapter
from ...contact_hand_adapter.runtime import CHECKPOINT_SCHEMA, _check_sha
from ..native_depth_runtime import _check_state
from ..native_v5.contracts import NativeConfigV5, NativeControlOptionsV5
from ..native_v7.runtime import NativeFullRuntimeV7


ARCHITECTURE = 'native_full_v8'
RETIRED_PREFIXES = ('hand_preparer.', 'hand_controller.')
CONTACT_PREFIX = 'contact_hand_adapter.'


class NativeFullRuntimeV8(NativeFullRuntimeV7):
    _legacy_hand = False

    def __init__(self, base=None, config=None, *, contact_config=None, base_sha, profile='frozen', **kwargs):
        config = config or NativeConfigV5()
        contact_config = contact_config or AdapterConfig()
        _check_sha(base_sha)
        if (contact_config.architecture_version != 3 or contact_config.gate_mode != 'typed'
                or contact_config.hand_lora_rank or contact_config.base_width != config.hidden_dim
                or contact_config.layers[-1] >= config.num_layers):
            raise ValueError('V8 requires a LoRA-free, Typed Gate Contact Hand V3 matched to Qwen')
        if not config.verification_only and contact_config.layers != AdapterConfig().layers:
            raise ValueError('V8 production preserves the eight Contact Hand V3 injection layers')
        super().__init__(base, config, profile='frozen', **kwargs)
        self.contact_hand_adapter = ContactHandAdapter(contact_config)
        self.qwen_base_sha = base_sha
        self.set_trainability(profile)

    def _additional_parameter_group(self, name):
        if name.startswith(CONTACT_PREFIX):
            return 'contact_hand'
        return super()._additional_parameter_group(name)

    def set_trainability(self, profile='frozen', *, overrides=None):
        if profile in ('hand-heads', 'hand-full'):
            raise ValueError('V8 Contact Hand requires an explicit contact_hand group override')
        return super().set_trainability(profile, overrides=overrides)

    def get_extra_state(self):
        header = super().get_extra_state()
        header.pop('hand_tokens')
        return {**header, 'architecture': ARCHITECTURE, 'hand_schema': CHECKPOINT_SCHEMA,
                'contact_hand_config': asdict(self.contact_hand_adapter.config),
                'qwen_base_sha': self.qwen_base_sha, 'detail_region_policy': 'face_only'}

    def encode(self, batch, *, options=None, **kwargs):
        options = options or NativeControlOptionsV5(hand=False)
        if options.hand:
            raise ValueError('V8 requires hand=False for Native block controls; bind Contact Hand separately')
        prepared = super().encode(batch, options=options, **kwargs)
        metadata = tuple({**row, 'architecture': ARCHITECTURE} for row in prepared.metadata)
        return replace(prepared, core=replace(prepared.core, metadata=metadata), metadata=metadata).validate()

    def checkpoint_payload(self, *, metadata):
        return {**super().checkpoint_payload(metadata=metadata), 'architecture': ARCHITECTURE}

    @classmethod
    def _checkpoint_arguments(cls, cfg):
        contact_config = cfg['contact_hand_config']
        return {**super()._checkpoint_arguments(cfg), 'base_sha': cfg['qwen_base_sha'],
                'contact_config': AdapterConfig(**{**contact_config, 'layers': tuple(contact_config['layers'])})}

    @classmethod
    def from_checkpoint(cls, saved):
        if saved.get('architecture') != ARCHITECTURE:
            raise ValueError('V8 exact rebuild requires a Native V8 checkpoint')
        return cls._rebuild_checkpoint(saved)

    @classmethod
    def from_v7_checkpoint(cls, saved, adapter, *, base_sha):
        if not isinstance(adapter, ContactHandAdapter):
            raise TypeError('Expected a strictly loaded Contact Hand V3')
        previous = NativeFullRuntimeV7.from_checkpoint(saved)
        result = cls(previous.base, previous.config, contact_config=adapter.config, base_sha=base_sha,
                     bps_convention=previous.bps_convention, face_parameter_basis=previous.face_parameter_basis,
                     pose_config=previous.pose_config)
        old = previous.state_dict()
        state = result.state_dict()
        inherited = {key: value for key, value in old.items() if key != '_extra_state'
                     and not key.startswith(RETIRED_PREFIXES)}
        contact = {CONTACT_PREFIX + key: value for key, value in adapter.state_dict().items()}
        selected = {'_extra_state': state['_extra_state'], **inherited, **contact}
        _check_state(selected, state)
        result.load_state_dict(selected, strict=True)
        result.inheritance_report = dict(native_parent=deepcopy(previous.inheritance_report),
            native_tensors=sum(torch.is_tensor(value) for value in inherited.values()),
            contact_hand_tensors=len(contact), retired_v7_keys=sorted(key for key in old if key.startswith(RETIRED_PREFIXES)),
            optimizer_inherited=False, rng_inherited=False)
        for name in ('source_provenance', 'local_provenance', 'detail_provenance'):
            setattr(result, name, deepcopy(getattr(previous, name)))
        return result

    @classmethod
    def from_v62_checkpoint(cls, saved, **kwargs):
        raise ValueError('V8 initialization requires a V7 parent and a Contact Hand V3 checkpoint')
