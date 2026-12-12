"""Unified Native V9.1 / V9.1.1 RL backend implementing NativeRLBackendProtocol."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
import inspect
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from ....contact_hand_adapter.runtime import base_fingerprint
from ....native_faceid.contracts import FACEID_SCHEMA, FACEID_SCHEMA_V1
from ....native_faceid.diagnostics import FaceIDDiagnostics
from ....native_faceid.encoder import FaceIDFeatureCache, FrozenMultiLevelFaceIDEncoder
from ...qwen_runtime import transformer_inputs
from ...native_full_data import identity_from_reference_v4
from ...native_rl.backend_protocol import NativeRLBackendProtocol, PreparedCondition
from ...native_rl.policy_profiles import (
    build_optimizer,
    resolve_policy_profile,
    select_catalog_parameters,
)
from ...native_rl.runner import FrozenReference, Replay
from ...native_rl.objective import transition
from ...native_v62.generation import generate_native, native_velocity
from ...native_v62.training.backend import asset_identity, code_identity
from ...native_v62.training.io import file_sha, verify
from ...native_v9.diagnostics import DiagnosticsV9
from ..contracts import ARCHITECTURE, ControlConfigV91
from ..integration import bind_native_full_v91, install_native_full_v91
from ..runtime import NativeFullRuntimeV91
from .catalog import ParameterCatalogV91
from .conditioning import prepare_v91_condition


@contextmanager
def _combined_diagnostics(v9_obs: DiagnosticsV9 | None, fid_obs: FaceIDDiagnostics | None):
    with ExitStack() as stack:
        if v9_obs is not None:
            stack.enter_context(v9_obs.capture())
        if fid_obs is not None:
            stack.enter_context(fid_obs.capture())
        yield


class NativeBackendV91:
    """Production Native V9.1 / V9.1.1 backend for RL rollout, replay, reference, and ODE eval."""

    runtime_type = NativeFullRuntimeV91
    installer = staticmethod(install_native_full_v91)

    def __init__(
        self,
        config,
        data_plan,
        *,
        saved: dict[str, Any] | None = None,
        purpose: str = 'train',
        device: str | torch.device = 'cuda',
        faceid_encoder: FrozenMultiLevelFaceIDEncoder | None = None,
    ):
        self.config = config
        self.data = data_plan
        self.device = torch.device(device)
        self.identity, self.cache = asset_identity(config, data_plan)
        self.initialization = verify(config.initialization)
        self.identity['initialization'] = self.initialization
        self.identity['code'] = code_identity()

        self.runtime = None
        self.pipe = None
        self.catalog = None
        self.installation = None
        self.base_parameters = {}
        self.active_names: set[str] = set()
        self.active: list[torch.nn.Parameter] = []
        self.frozen: list[torch.nn.Parameter] = []
        self.param_groups: list[dict[str, Any]] = []
        self._condition_cache: dict[tuple[str, int, str], PreparedCondition] = {}
        self.last_diagnostics: dict[str, Any] | None = None

        self.faceid_encoder = faceid_encoder or FrozenMultiLevelFaceIDEncoder(antelope_dir=config.antelope_dir)
        self.faceid_cache = (
            FaceIDFeatureCache(config.faceid_cache_dir)
            if getattr(config, 'faceid_cache_dir', None) is not None
            else None
        )
        self.identity['faceid_encoder'] = self.faceid_encoder.provenance()

        self.load_policy(saved=saved, purpose=purpose)

    def load_policy(
        self,
        checkpoint_ref: dict[str, Any] | None = None,
        *,
        saved: dict[str, Any] | None = None,
        purpose: str = 'train',
    ) -> NativeFullRuntimeV91:
        from diffusers import QwenImage21Pipeline
        from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

        if checkpoint_ref is not None:
            self.initialization = verify(checkpoint_ref)
            self.identity['initialization'] = self.initialization
        if saved is None:
            saved = torch.load(self.initialization['path'], map_location='cpu', mmap=True, weights_only=True)

        if saved.get('architecture') != ARCHITECTURE:
            raise ValueError(f'NativeBackendV91 requires {ARCHITECTURE} checkpoint, got {saved.get("architecture")!r}')

        runtime = NativeFullRuntimeV91.from_checkpoint(saved)
        if runtime.config.verification_only and purpose != 'grad':
            raise ValueError('Verification-only checkpoint cannot start production RL')

        base_sha = base_fingerprint(self.config.model_path)
        if base_sha != runtime.qwen_base_sha:
            raise ValueError(f'Checkpoint Qwen base SHA {runtime.qwen_base_sha} differs from {base_sha}')

        # Apply explicit V9.1 coordinator control configuration
        ctrl_cfg = getattr(self.config, 'control_config_v91', None) or runtime.control_config
        runtime.set_control_config(ctrl_cfg)

        # Validate FaceID schema compatibility if config declares an explicit FaceIDConfig
        cfg_fid = getattr(self.config, 'faceid_config', None)
        if cfg_fid is not None and cfg_fid.to_dict() != runtime.faceid_config.to_dict():
            raise ValueError('TrainingConfigV91.faceid_config differs from loaded checkpoint faceid_config')

        runtime.eval().to(self.device)
        self.runtime = runtime
        self.catalog = ParameterCatalogV91(self.runtime)

        self.pipe = QwenImage21Pipeline.from_pretrained(
            self.config.model_path, dtype=torch.bfloat16, local_files_only=True
        )
        self.pipe.transformer.requires_grad_(False).eval().to(self.device)
        self.pipe.text_encoder.requires_grad_(False).eval().to('cpu')
        self.pipe.vae.requires_grad_(False).eval().to('cpu')

        self.installation = install_native_full_v91(self.pipe.transformer, self.runtime)
        if hasattr(self.pipe.transformer, 'enable_gradient_checkpointing'):
            self.pipe.transformer.enable_gradient_checkpointing()

        self.base_parameters = {
            n: p
            for n, p in self.pipe.transformer.named_parameters()
            if not n.startswith(('native_body.', 'native_v62_', 'contact_hand_', 'native_faceid_', 'native_v9_'))
        }
        self.identity.update({
            'architecture': ARCHITECTURE,
            'qwen_base_sha256': base_sha,
            'faceid_schema': (saved or {}).get('runtime_config', {}).get('faceid_schema') or (
                FACEID_SCHEMA_V1 if runtime.faceid_config.semantic_query_mode == 'head_mean' else FACEID_SCHEMA
            ),
            'faceid_config': runtime.faceid_config.to_dict(),
            'control_config_v91': runtime.control_config.to_dict(),
            'native_qwen_implementation': file_sha(inspect.getfile(QwenImage21Transformer2DModel)),
        })
        return self.runtime

    def configure_trainable_parameters(
        self,
        profile: str,
        *,
        scene: str,
        training: bool = True,
        interaction_eligible: bool = True,
        train_semantic_gate: bool = False,
        train_hand_gate: bool = False,
        branch_lrs: dict[str, float] | None = None,
        lr_override: float | None = None,
    ):
        spec = resolve_policy_profile(
            profile,
            scene=scene,
            interaction_eligible=interaction_eligible,
            hand_enabled=float(getattr(self.config, 'contact_hand_strength', 0.25)) > 0.0,
            faceid_enabled=float(getattr(self.config, 'faceid_strength', 1.0)) > 0.0,
            train_semantic_gate=train_semantic_gate,
            train_hand_gate=train_hand_gate,
            branch_lrs=branch_lrs,
        )
        active_names, active, param_groups = select_catalog_parameters(
            self.catalog,
            spec,
            training=training,
            lr_override=lr_override,
        )
        self.active_names = active_names
        self.active = active
        self.param_groups = param_groups
        active_ids = {id(p) for p in active}
        all_params = dict.fromkeys([*self.catalog.parameters.values(), *self.pipe.transformer.parameters()])
        self.frozen = [p for p in all_params if id(p) not in active_ids]
        self.catalog.assert_flags(active_names if active else set())
        optimizer = build_optimizer(param_groups) if training else None
        return spec, active_names, active, self.frozen, optimizer

    def pair(self, source: str, index: int):
        from ...native_v62.data import collate_native_full_v62
        from ...native_v5.conditioning import validate_pair
        from ...native_v62.conditioning import bind_pair_provenance

        sample = self.data.sample(source, index)
        key = source + '\0' + sample['pair_metadata']['pair_id']
        entry = self.cache.get('entries', {}).get(key)
        if entry is None:
            raise ValueError('Missing frozen latent cache; run explicit cache preparation first: ' + key)
        ref = verify(entry['file'])
        p = Path(ref['path'])
        root = Path(self.config.cache_root).resolve()
        if root not in p.resolve().parents:
            raise ValueError('Cache entry escapes declared cache root')
        c = sample['local_condition_v4'].metadata[0]
        if any(entry.get(k) != c.get(k) for k in ('source_rgb_sha256', 'driver_rgb_sha256', 'source_canvas_id', 'target_canvas_id')):
            raise ValueError('Frozen latent cache belongs to another sample')
        pair = torch.load(p, map_location='cpu', weights_only=True)
        if tuple(pair['source_token_hw']) != sample['source_token_hw'] or tuple(pair['target_token_hw']) != sample['target_token_hw']:
            raise ValueError('Cached token grid differs')
        for name in ('source_latent', 'target_latent'):
            if pair[name].shape[-1] != 64:
                raise ValueError('Frozen cache must retain native Qwen64 latents')
        pair = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in pair.items()}
        validate_pair(pair)
        cond_ref, spec = self.data.conditions[(source, index)]
        if entry.get('condition_sha256') != cond_ref['sha256'] or pair.get('prompt_sha256') != spec['prompt']['sha256']:
            raise ValueError('Frozen pair uses another prompt or reference order')
        pair = bind_pair_provenance(pair, spec, condition_sha256=cond_ref['sha256'])
        if pair['target_canvas_id'] != c['target_canvas_id']:
            raise ValueError('Frozen pair/geometry target Canvas differs')

        spatial = sample.get('spatial_weights_v5')
        batch = collate_native_full_v62([{k: v for k, v in sample.items() if k != 'spatial_weights_v5'}])
        if spatial is not None:
            batch['spatial_weights_v5'] = {**spatial, 'target_token_hw': tuple(pair['target_token_hw'])}
        return sample, batch, pair

    def prepare_condition(self, source: str, index: int, route: Any) -> PreparedCondition:
        cache_key = (source, index, route.name)
        cached = self._condition_cache.get(cache_key)
        if cached is not None:
            return cached
        sample, batch, pair = self.pair(source, index)
        _, spec = self.data.conditions[(source, index)]
        cond = prepare_v91_condition(
            key=(source, index),
            pair_id=sample['pair_metadata']['pair_id'],
            sample=sample,
            batch=batch,
            pair=pair,
            spec=spec,
            route=route,
            faceid_config=self.runtime.faceid_config,
            control_config=self.runtime.control_config,
            faceid_encoder=self.faceid_encoder,
            faceid_cache=self.faceid_cache,
            qwen_base_sha=self.runtime.qwen_base_sha,
            hand_strength=float(getattr(self.config, 'contact_hand_strength', 0.25)),
            faceid_strength=float(getattr(self.config, 'faceid_strength', 1.0)),
        )
        self._condition_cache[cache_key] = cond
        return cond

    def _binder(self, condition: PreparedCondition):
        return partial(
            bind_native_full_v91,
            hand_condition=condition.hand_condition,
            faceid_condition=condition.faceid_condition,
            hand_strength=condition.hand_strength,
            faceid_strength=condition.faceid_strength,
            source_hashes=condition.hand_hashes,
            support_mask=condition.hand_support,
            control_config=condition.control_config,
        )

    def generate(
        self,
        condition: PreparedCondition,
        *,
        seed: int,
        steps: int,
        stochastic: bool = False,
        sde_step: int | None = None,
        noise_level: float = 0.7,
        observer: Any = None,
        report: dict[str, Any] | None = None,
    ):
        replay: list[Replay] = []
        generator = torch.Generator(device=self.device).manual_seed(seed ^ 0x53DE)
        if stochastic and sde_step is None:
            raise ValueError('Stochastic generation requires an explicit sde_step')

        def sde(i, t, state, velocity, sigma, next_sigma):
            if i != sde_step:
                return None
            sigma_f, next_sigma_f = float(sigma), float(next_sigma)
            action, old, _, _ = transition(
                state, velocity, sigma_f, next_sigma_f, noise_level=noise_level, generator=generator
            )
            if not old.isfinite().all():
                raise RuntimeError('Non-finite rollout likelihood')
            replay.append(
                Replay(
                    state=state.detach(),
                    action=action.detach(),
                    old_log_prob=old.detach(),
                    timestep=float(t),
                    sigma=sigma_f,
                    next_sigma=next_sigma_f,
                    condition_fingerprint=condition.condition_fingerprint,
                    control_config_fingerprint=condition.control_config_fingerprint,
                    person_binding=condition.person_binding,
                    faceid_cache_identity=condition.faceid_cache_identity,
                    hand_condition_identity=condition.hand_condition_identity,
                    sde_config={'steps': int(steps), 'sde_step': int(sde_step), 'noise_level': float(noise_level)},
                    sde_step=int(sde_step),
                )
            )
            return action

        binder = self._binder(condition)
        image = generate_native(
            self.pipe,
            self.runtime,
            condition.batch,
            condition.pair,
            seed=seed,
            steps=steps,
            observer=observer,
            sampling_report=report,
            poselink_strength=condition.poselink_strength,
            step_override=sde if stochastic else None,
            options=condition.options,
            base_options=condition.base_options,
            bind_control=binder,
        )
        if stochastic and len(replay) != 1:
            raise RuntimeError('Rollout must record exactly one Flow-SDE step')
        return image, (replay[0] if replay else None)

    def predict_velocity(
        self,
        condition: PreparedCondition,
        latent: torch.Tensor,
        timestep: float,
        *,
        observer: Any = None,
    ) -> torch.Tensor:
        binder = self._binder(condition)
        with native_velocity(
            self.pipe,
            self.runtime,
            condition.batch,
            condition.pair,
            options=condition.options,
            base_options=condition.base_options,
            poselink_strength=condition.poselink_strength,
            observer=observer,
            bind_control=binder,
        ) as predict:
            return predict(latent, timestep)

    def forward(self, batch, pair, route, sigma, noise, options, base):
        """RegionFM-compatible forward velocity prediction under full V9.1.1 binding."""
        target = pair['target_latent']
        noisy = (1 - sigma[:, None, None]) * target.float() + sigma[:, None, None] * noise.float()
        cond_sha = pair.get('condition_sha256')
        driver_sha = batch['local_condition_v4'].metadata[0].get('driver_record_sha256')
        cond = None
        for cached in self._condition_cache.values():
            if cached.pair.get('condition_sha256') == cond_sha and cached.batch['local_condition_v4'].metadata[0].get('driver_record_sha256') == driver_sha:
                cond = cached
                break
        if cond is None:
            for (src, idx), (_, spec) in self.data.conditions.items():
                sample_meta = self.data.datasets[src].rows[idx]
                if (sample_meta.get('qwen_condition') or {}).get('sha256') == cond_sha:
                    cond = self.prepare_condition(src, idx, route)
                    break
        if cond is None:
            raise ValueError('RegionFM in V9.1 requires a prepared V9.1 condition matching the vetted training pair')
        coverage = F.avg_pool2d(batch['valid_image_mask'].to(self.device).float(), 16).flatten(1)
        t_val = float(sigma.reshape(()).item()) * 1000.0
        pred = self.predict_velocity(cond, noisy.to(pair['source_latent'].dtype), t_val)
        return pred, noise.float() - target.float(), coverage, noisy

    def parameter_catalog(self) -> ParameterCatalogV91:
        return self.catalog

    def build_reference(self, active_parameters, *, storage_device=None) -> FrozenReference:
        return FrozenReference(active_parameters, storage_device=storage_device)

    def checkpoint_payload(self, *, metadata: dict[str, Any]) -> dict[str, Any]:
        return self.runtime.checkpoint_payload(metadata=metadata)

    def restore_checkpoint(self, payload: dict[str, Any]) -> None:
        self.runtime.load_state_dict(payload['state_dict'], strict=True)
