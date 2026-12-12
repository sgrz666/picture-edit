"""Tests for NativeBackendV91, NativeRLBackendProtocol, V9.1/V9.1.1 compat, and ODE parity."""
from __future__ import annotations

from copy import deepcopy
from functools import partial
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.native_faceid.contracts import FACEID_SCHEMA, FACEID_SCHEMA_V1
from src.pose_control.qwen21_full.native_rl.backend_protocol import NativeRLBackendProtocol, PreparedCondition
from src.pose_control.qwen21_full.native_rl.cli import _backend_for, _settings
from src.pose_control.qwen21_full.native_v5.contracts import NativeControlOptionsV5
from src.pose_control.qwen21_full.native_v62.generation import generate_native
from src.pose_control.qwen21_full.native_v62.training.config import stage_preset
from src.pose_control.qwen21_full.native_v91 import (
    ARCHITECTURE,
    ControlConfigV91,
    NativeFullRuntimeV91,
    bind_native_full_v91,
)
from src.pose_control.qwen21_full.native_v91.training import (
    DataPlanV91,
    NativeBackendV91,
    ParameterCatalogV91,
    TrainingConfigV91,
)
from tests.test_native_v62_integration import installed as installed62
from tests.test_native_v7_integration import installed
from tests.test_native_v91 import _faceid_condition_for_case, _make_v9_and_v91, _v91_data_case


def _build_real_v91_runtime(*, semantic_query_mode: str = 'native_lowrank'):
    from src.pose_control.qwen21_full.native_body import NativeBodyConfig, Qwen21NativeBody
    from src.pose_control.qwen21_full.native_dual_runtime import NativeDualRuntime
    from src.pose_control.qwen21_full.native_v5.contracts import NativeConfigV5
    from src.pose_control.qwen21_full.native_v7.runtime import NativeFullRuntimeV7
    from src.pose_control.qwen21_full.native_v8.runtime import NativeFullRuntimeV8
    from tests.test_native_faceid import _small_faceid_config
    from tests.test_native_v8 import hand_adapter

    layers = tuple(range(6))
    native_cfg = NativeConfigV5(verification_only=True, hidden_dim=32, num_layers=6, injection_layers=layers)
    body = Qwen21NativeBody(NativeBodyConfig(hidden_dim=32, num_layers=6, injection_layers=layers))
    v7 = NativeFullRuntimeV7(NativeDualRuntime(body=body), native_cfg, profile='frozen')
    v8 = NativeFullRuntimeV8.from_v7_checkpoint(v7.checkpoint_payload(metadata={}), hand_adapter(), base_sha='a' * 64)
    fcfg = _small_faceid_config(semantic_query_mode=semantic_query_mode)
    return NativeFullRuntimeV91.from_v8_or_v9_checkpoint(
        v8.checkpoint_payload(metadata={}),
        faceid_config=fcfg,
        control_config=ControlConfigV91.v91_default(),
        profile='frozen',
    )


def _attach_catalog_base_groups(runtime):
    """Add named_parameter_groups() on minimal installed62 test stubs whose base is bare nn.Module."""
    if not hasattr(runtime.base, 'named_parameter_groups'):
        def _groups():
            grouped: dict[str, list] = {}
            for name, p in runtime.base.named_parameters():
                key = 'native_body' if name.startswith('body.') else 'inactive'
                grouped.setdefault(key, []).append((name, p))
            return grouped

        runtime.base.named_parameter_groups = _groups
    return runtime


def _make_dummy_pipe(model, runtime, control, *, device):
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline

    class Decoder(torch.nn.Linear):
        config = SimpleNamespace(latents_mean=[0.0] * 64, latents_std=[1.0] * 64)

        @property
        def dtype(self):
            return self.weight.dtype

        def decode(self, latent, **kwargs):
            return (latent[:, :3].clamp(-1, 1),)

    def postprocess(value, **kwargs):
        rgb = ((value[0].permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).astype(np.uint8)
        return [Image.fromarray(rgb)]

    model.to(device)
    runtime.to(device)
    return SimpleNamespace(
        transformer=model,
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True),
        vae=Decoder(1, 1),
        image_processor=SimpleNamespace(postprocess=postprocess),
        vae_scale_factor=16,
        _pack_latents=QwenImage21Pipeline._pack_latents,
        _unpack_latents=QwenImage21Pipeline._unpack_latents,
    )


def test_backend_protocol_and_config_routing(tmp_path):
    cfg = TrainingConfigV91(
        stage=stage_preset('S3'),
        initialization={'path': '/data/v911.pt', 'sha256': '0' * 64},
        antelope_dir='/data/antelopev2',
    )
    cfg_path = tmp_path / 'v91_cfg.json'
    cfg_path.write_text(json.dumps(cfg.record()), encoding='utf8')
    parsed, route = _settings(SimpleNamespace(config=cfg_path, action='check-data', route=None))
    assert isinstance(parsed, TrainingConfigV91)
    assert _backend_for(parsed) == (DataPlanV91, NativeBackendV91, ARCHITECTURE)
    assert route.loss.identity == 0.0


def test_v91_and_v911_checkpoint_compatibility():
    v911_rt = _build_real_v91_runtime(semantic_query_mode='native_lowrank')
    payload_v911 = v911_rt.checkpoint_payload(metadata={'test': True})
    rebuilt_v911 = NativeFullRuntimeV91.from_checkpoint(payload_v911)
    assert rebuilt_v911.faceid_config.semantic_query_mode == 'native_lowrank'
    assert payload_v911['runtime_config']['faceid_schema'] == FACEID_SCHEMA

    # Historical V9.1 checkpoint (semantic_query_mode='head_mean' + schema='native_faceid_v1')
    v91_legacy_rt = _build_real_v91_runtime(semantic_query_mode='head_mean')
    legacy_payload = v91_legacy_rt.checkpoint_payload(metadata={'legacy': True})
    legacy_payload['runtime_config']['faceid_schema'] = FACEID_SCHEMA_V1
    legacy_payload['runtime_config']['faceid_config']['schema'] = FACEID_SCHEMA_V1
    legacy_payload['state_dict']['_extra_state'] = deepcopy(legacy_payload['runtime_config'])
    rebuilt_v91 = NativeFullRuntimeV91.from_checkpoint(legacy_payload)
    assert rebuilt_v91.faceid_config.semantic_query_mode == 'head_mean'


def test_v911_backend_ode_matches_direct_inference_and_rejects_legacy_controls(installed, monkeypatch):
    roles = ('source', 'combined_pose', 'person_0_pose', 'person_1_pose')
    _, _, model, runtime, _ = _make_v9_and_v91(
        installed, control_config_v91=ControlConfigV91.v91_default(), activate_hand=True, activate_faceid=True
    )
    data = _v91_data_case(roles)
    control, opts, inputs, hand = data
    faceid = _faceid_condition_for_case(roles, control=control)

    device = torch.device('cpu')
    pipe = _make_dummy_pipe(model, runtime, control, device=device)
    prepared = control.to(device=device)
    monkeypatch.setattr(runtime, 'encode', lambda *a, **k: prepared)

    pair = {
        'qwen_condition_profile': 'dual_4ref',
        'reference_latents': inputs['hidden_states'][:, :32],
        'reference_roles': roles,
        'reference_canvas_ids': control.pose.canvas_ids * len(roles),
        'target_canvas_id': control.pose.canvas_ids[0],
        'target_token_hw': (2, 4),
        'source_token_hw': (2, 4),
        'reference_token_hws': ((2, 4),) * len(roles),
        'source_latent': inputs['hidden_states'][:, :8],
        'img_mask': inputs['img_mask'],
        'prompt_embeds': inputs['encoder_hidden_states'],
        'prompt_mask': inputs['encoder_hidden_states_mask'],
        'condition_sha256': 'c' * 64,
    }
    batch = {
        'local_condition_v4': SimpleNamespace(metadata=[{'target_canvas_id': control.pose.canvas_ids[0]}]),
        'valid_image_mask': control.spatial.valid_pixels,
    }
    base = SimpleNamespace(identity=False)

    backend = NativeBackendV91.__new__(NativeBackendV91)
    backend.device = device
    backend.pipe = pipe
    backend.runtime = _attach_catalog_base_groups(runtime)
    backend.catalog = ParameterCatalogV91(runtime)
    backend.config = SimpleNamespace(generation_seed=42)
    backend._condition_cache = {}
    assert isinstance(backend, NativeRLBackendProtocol)

    cond = PreparedCondition(
        key=('train', 0),
        pair_id='pair_0',
        profile='dual_4ref',
        scene_kind='dual',
        sample={},
        batch=batch,
        pair=pair,
        options=opts,
        base_options=base,
        poselink_strength=1.0,
        condition_fingerprint='cond_fp',
        control_config_fingerprint='ctrl_fp',
        person_binding=((0, 'p0', 0), (1, 'p1', 1)),
        hand_condition=hand,
        hand_hashes=(),
        hand_support=None,
        hand_strength=0.25,
        faceid_condition=faceid,
        faceid_strength=1.0,
        control_config=runtime.control_config,
    )

    img_backend, replay = backend.generate(cond, seed=7, steps=4, stochastic=False)
    assert replay is None

    binder = partial(
        bind_native_full_v91,
        hand_condition=hand,
        faceid_condition=faceid,
        hand_strength=0.25,
        faceid_strength=1.0,
        control_config=runtime.control_config,
    )
    img_direct = generate_native(
        pipe, runtime, batch, pair, options=opts, base_options=base, seed=7, steps=4,
        poselink_strength=1.0, bind_control=binder,
    )
    assert np.array_equal(np.asarray(img_backend), np.asarray(img_direct))

    # Activating legacy face/hand/detail controls on V9.1 runtime must raise ValueError
    with pytest.raises(ValueError, match='retired|forbids'):
        with bind_native_full_v91(
            model, prepared, hand, faceid,
            options=NativeControlOptionsV5(face=True),
            valid_mask=control.pose.coverage,
            reference_roles=roles,
            reference_canvas_ids=control.pose.canvas_ids * len(roles),
        ):
            pass
