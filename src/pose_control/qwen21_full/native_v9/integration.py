"""Native V9 unified installation: V8 backbone + DenoiseControlCoordinator + DiagnosticsV9."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
import math
import weakref

import torch

from ...contact_hand_adapter.conditions import HandCondition
from ...contact_hand_adapter.integration import (
    _attach_hand_adapter,
    _checkpoint_hand_block,
    _hand_installation_blocks,
    bind_hand_condition,
)
from ..native_body import _IdentitySafeAdd
from ..native_v5.contracts import NativeControlOptionsV5
from ..native_v5.observation import observe_residual
from ..native_v62.integration import (
    BlockMixin,
    _attach_native_control,
    _validate_native_installation,
    bind_native_full_v62,
    body_delta,
)
from ..native_v62.observation import observe_branch
from ..native_v62.prepared import PreparedNativeFullControlV62
from ..native_v8.integration import NativeV8TransformerMixin
from .contracts import ARCHITECTURE, ControlConfigV9
from .coordinator import (
    CoordinatedStrengthView,
    DenoiseControlCoordinator,
    SpatialMasksV9,
    extract_spatial_masks,
)
from .diagnostics import _rms_ratio, current_v9_diagnostics
from .runtime import NativeFullRuntimeV9


@dataclass(frozen=True)
class V9Binding:
    coordinator: DenoiseControlCoordinator
    spatial_masks: SpatialMasksV9 | None
    hand_strength: float


@dataclass(frozen=True)
class V9Execution:
    coordinator: DenoiseControlCoordinator
    spatial_masks: SpatialMasksV9 | None
    step_index: int
    hand_strength: float
    hand_multiplier: torch.Tensor


class NativeV9BlockMixin(BlockMixin):
    def forward(self, *args, native_v62_execution=None, **kwargs):
        owner = self._native_v62_owner()
        if owner is None:
            raise RuntimeError('V9 transformer owner missing')
        execution = native_v62_execution or owner._native_v62_execution.get()
        v9 = owner._native_v9_execution.get()
        diag = current_v9_diagnostics()

        # Fast-path bit-for-bit identity with V8 when coordinator is identity and no V9 diagnostics active.
        if (execution is None or not execution.body.enabled
                or v9 is None or (v9.coordinator.is_identity() and diag is None)):
            return super().forward(*args, native_v62_execution=native_v62_execution, **kwargs)

        layer = self._native_v62_layer
        hand_layers = owner.contact_hand_adapter.config.layers
        hand_exec = owner._contact_hand_execution.get()
        should_probe_hand = (
            diag is not None
            and diag.should_probe_hand_step(v9.step_index)
            and (layer in hand_layers)
            and hand_exec is not None
            and hand_exec.strength > 0
            and hand_exec.roi_positions is not None
        )

        # Run the native Qwen block (which internally injects Contact Hand V3 inside attention).
        original = super(BlockMixin, self).forward(*args, **kwargs)

        e = execution.body
        p = execution.prepared
        options = execution.options
        config = owner._native_v62_config
        base_strength = owner.native_v62_strength
        coordinator = v9.coordinator
        masks = v9.spatial_masks
        is_id = coordinator.is_identity()
        sigma_val = float(e.sigma.detach().float().mean().item())

        original_hand_off = None
        if should_probe_hand:
            with torch.no_grad(), diag.pause():
                token_off = owner._contact_hand_execution.set(None)
                try:
                    original_hand_off = super(BlockMixin, self).forward(*args, **kwargs)
                finally:
                    owner._contact_hand_execution.reset(token_off)

        with torch.autocast(device_type=original.device.type, enabled=False):
            hidden = original[:, e.target_mask].float()
            query = owner.native_body.query_projection(owner.native_body.query_norm(hidden))
            geometry = execution.static_geometry[6 * layer // config.num_layers] if execution.static_geometry else e.geometry

            branch_deltas: dict[str, torch.Tensor] = {}

            # --- 1. Body branch ---
            body_gain = base_strength('body', layer, e.sigma, options)
            if not is_id:
                body_gain = body_gain * coordinator.branch_multiplier('body', e.sigma).to(body_gain.device, body_gain.dtype)
            body_update = (
                body_delta(owner.native_body, query, geometry, layer, e.sigma) * body_gain[:, None, None]
                if body_gain.any()
                else hidden.new_zeros(hidden.shape)
            )
            gate = p.gates.body[..., None]
            if execution.static_geometry and p.local is not None and body_gain.any() and bool((gate != 1).any()):
                base_b = body_delta(owner.native_body, query, e.geometry, layer, e.sigma) * body_gain[:, None, None]
                controlled = base_b * gate + (body_update - base_b)
                body_update = torch.where(gate == 1, body_update, controlled)
            else:
                body_update = body_update * gate
            if e.valid_mask is not None:
                body_update = body_update * e.valid_mask[..., None]

            body_att = None if is_id else coordinator.pose_spatial_attenuation(e.sigma, masks, target='body')
            if body_att is not None:
                body_update = body_update * body_att[..., None]
                if diag is not None and layer == config.injection_layers[0]:
                    diag.record_attenuation(step=v9.step_index, layer=layer, sigma=sigma_val,
                                            target='body', attenuation=body_att, masks=masks)
            if not is_id and body_gain.any():
                body_update, cap_info = coordinator.apply_residual_cap(
                    'body', body_update, hidden, active_mask=None if masks is None else masks.body_fg
                )
                if diag is not None:
                    diag.record_cap(step=v9.step_index, layer=layer, sigma=sigma_val, branch='body', info=cap_info)

            observe_branch('body', body_update, hidden, layer=layer, metadata=p.gates.metadata)
            observe_residual('body', body_update, layer=layer, sigma=e.sigma, gain=body_gain)
            if layer in owner.native_body.config.injection_layers:
                branch_deltas['body'] = body_update
            delta = body_update

            # --- 2. Interaction & Face branches ---
            if layer in config.injection_layers:
                inter_gain = base_strength('interaction', layer, e.sigma, options)
                if not is_id:
                    inter_gain = inter_gain * coordinator.branch_multiplier('interaction', e.sigma).to(inter_gain.device, inter_gain.dtype)
                if inter_gain.any() and p.relation_valid.any():
                    update = owner.native_v62_interaction(query, p, layer=layer, sigma=e.sigma) * inter_gain[:, None, None]
                    if e.valid_mask is not None:
                        update = update * e.valid_mask[..., None]
                    update = update * p.gates.interaction[..., None]
                    inter_att = None if is_id else coordinator.pose_spatial_attenuation(e.sigma, masks, target='interaction')
                    if inter_att is not None:
                        update = update * inter_att[..., None]
                    if not is_id:
                        update, cap_info = coordinator.apply_residual_cap(
                            'interaction', update, hidden, active_mask=p.gates.interaction
                        )
                        if diag is not None:
                            diag.record_cap(step=v9.step_index, layer=layer, sigma=sigma_val, branch='interaction', info=cap_info)
                    observe_branch('interaction', update, hidden, layer=layer, metadata=p.gates.metadata)
                    observe_residual('interaction', update, layer=layer, sigma=e.sigma, gain=inter_gain)
                    branch_deltas['interaction'] = update
                    delta = delta + update
                else:
                    observe_residual('interaction', None, layer=layer, sigma=e.sigma, gain=inter_gain,
                                     condition_valid=p.relation_valid.any())

                if config.local_mode == 'dynamic' and p.local is not None:
                    strength_view = base_strength if is_id else CoordinatedStrengthView(base_strength, coordinator)
                    for family, regions in owner._native_v62_local_regions:
                        if not getattr(options, family) or getattr(options, family + '_strength') == 0:
                            observe_residual(family, None, layer=layer, sigma=e.sigma, condition_valid=False)
                            continue
                        update = getattr(owner, 'native_v62_' + family)(
                            hidden, p.local, layer=layer, sigma=e.sigma,
                            target_hw=p.body.target_token_hw, regions=regions,
                            strength=strength_view, options=options,
                        )
                        if e.valid_mask is not None:
                            update = update * (e.valid_mask != 0)[..., None]
                        if not is_id:
                            face_mask = None if masks is None else (masks.face if family == 'face' else masks.hand)
                            update, cap_info = coordinator.apply_residual_cap(
                                family, update, hidden, active_mask=face_mask
                            )
                            if diag is not None:
                                diag.record_cap(step=v9.step_index, layer=layer, sigma=sigma_val, branch=family, info=cap_info)
                        observe_branch(family, update, hidden, layer=layer, metadata=p.gates.metadata)
                        observe_residual(family, update, layer=layer, sigma=e.sigma)
                        branch_deltas[family] = update
                        delta = delta + update

            # --- 3. PoseLink branch (now unified under DenoiseControlCoordinator!) ---
            if layer in owner.native_v62_poselink.config.injection_layers and execution.poselink_strength:
                if is_id:
                    eff_pose_strength = execution.poselink_strength
                else:
                    eff_pose_strength = (
                        coordinator.branch_multiplier('poselink', e.sigma).to(hidden.device, torch.float32)
                        * float(execution.poselink_strength)
                    )
                has_pose = bool(eff_pose_strength.any()) if torch.is_tensor(eff_pose_strength) else bool(eff_pose_strength)
                if has_pose:
                    update = owner.native_v62_poselink(
                        hidden, original.float(), execution.pose_layout, p.pose,
                        layer=layer, sigma=e.sigma, strength=eff_pose_strength,
                        spatial=p.spatial, routing=p.routing,
                    )
                    if e.valid_mask is not None:
                        expected = p.pose.coverage
                        if not torch.equal(e.valid_mask.float(), expected):
                            raise ValueError('V9 injection coverage differs from PoseLink canvas')
                    pl_att = None if is_id else coordinator.pose_spatial_attenuation(e.sigma, masks, target='poselink')
                    if pl_att is not None:
                        update = update * pl_att[..., None]
                        if diag is not None and layer == owner.native_v62_poselink.config.injection_layers[0]:
                            diag.record_attenuation(step=v9.step_index, layer=layer, sigma=sigma_val,
                                                    target='poselink', attenuation=pl_att, masks=masks)
                    if not is_id:
                        update, cap_info = coordinator.apply_residual_cap(
                            'poselink', update, hidden, active_mask=None if masks is None else masks.body_fg
                        )
                        if diag is not None:
                            diag.record_cap(step=v9.step_index, layer=layer, sigma=sigma_val, branch='poselink', info=cap_info)
                else:
                    update = hidden.new_zeros(hidden.shape)
                observe_branch('poselink', update, hidden, layer=layer, metadata=p.gates.metadata)
                observe_residual('poselink', update, layer=layer, sigma=e.sigma)
                branch_deltas['poselink'] = update
                delta = delta + update

            # --- 4. V9 Scalar Diagnostics & Hand Block-Output Impact Probe ---
            if diag is not None and branch_deltas:
                branch_deltas_with_total = {**branch_deltas, 'total_native': delta}
                diag.record_block_branches(
                    step=v9.step_index, layer=layer, sigma=sigma_val, hidden=hidden,
                    branch_deltas=branch_deltas_with_total, masks=masks, valid_mask=e.valid_mask,
                )

            if should_probe_hand and original_hand_off is not None:
                with torch.no_grad():
                    hidden_off = original_hand_off[:, e.target_mask].float()
                    hand_block_delta = hidden - hidden_off
                    body_perturbation = None
                    if 'body' in branch_deltas and body_gain.any():
                        query_off = owner.native_body.query_projection(owner.native_body.query_norm(hidden_off))
                        body_off = body_delta(owner.native_body, query_off, geometry, layer, e.sigma) * body_gain[:, None, None]
                        if execution.static_geometry and p.local is not None and bool((gate != 1).any()):
                            base_off = body_delta(owner.native_body, query_off, e.geometry, layer, e.sigma) * body_gain[:, None, None]
                            body_off = torch.where(gate == 1, body_off, base_off * gate + (body_off - base_off))
                        else:
                            body_off = body_off * gate
                        if e.valid_mask is not None:
                            body_off = body_off * e.valid_mask[..., None]
                        if body_att is not None:
                            body_off = body_off * body_att[..., None]
                        diff_body = branch_deltas['body'] - body_off
                        hand_roi_mask = None if masks is None else (masks.hand > 0.05)
                        body_perturbation = {
                            'hand_roi': _rms_ratio(diff_body, body_off, hand_roi_mask, diag.eps),
                            'global': _rms_ratio(diff_body, body_off, None if e.valid_mask is None else (e.valid_mask > 0.05), diag.eps),
                        }
                    diag.record_hand_block_impact(
                        step=v9.step_index, qwen_layer=layer, sigma=sigma_val,
                        hand_block_delta=hand_block_delta, hidden_hand_off=hidden_off,
                        masks=masks, valid_mask=e.valid_mask,
                        native_deltas=branch_deltas if branch_deltas else None,
                        body_perturbation=body_perturbation,
                    )

        result = original.clone()
        result[:, e.target_mask] = _IdentitySafeAdd.apply(original[:, e.target_mask], delta.to(original.dtype))
        return result


class NativeV9TransformerMixin(NativeV8TransformerMixin):
    def _native_checkpoint_block(self, checkpoint, block, execution, *args):
        v9_exec = self._native_v9_execution.get()

        def run_with_v9(*block_args):
            handle = self._native_v9_execution.set(v9_exec)
            try:
                return block(*block_args, native_v62_execution=execution)
            finally:
                self._native_v9_execution.reset(handle)

        return _checkpoint_hand_block(
            checkpoint, self._contact_hand_execution, self._contact_hand_blocks,
            block, run_with_v9, *args,
        )

    def forward(self, *args, **kwargs):
        v9_binding = self._native_v9_binding.get()
        if v9_binding is None:
            return super().forward(*args, **kwargs)
        bound = self._native_v62_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        sigma = bound.arguments['timestep']
        device = bound.arguments['hidden_states'].device
        coordinator = v9_binding.coordinator
        diag = current_v9_diagnostics()
        step_index = diag.next_step() if diag is not None else 0
        hand_mult = (
            torch.ones_like(sigma, dtype=torch.float32)
            if coordinator.is_identity()
            else coordinator.branch_multiplier('contact_hand', sigma)
        )
        masks = None if v9_binding.spatial_masks is None else v9_binding.spatial_masks.to(device)
        v9_exec = V9Execution(
            coordinator=coordinator,
            spatial_masks=masks,
            step_index=step_index,
            hand_strength=v9_binding.hand_strength,
            hand_multiplier=hand_mult,
        )
        token = self._native_v9_execution.set(v9_exec)
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._native_v9_execution.reset(token)


def _install_hand_coordinator_wrapper(model):
    adapter = model.contact_hand_adapter
    if getattr(adapter.update_attention, '_native_v9_wrapped', False):
        return
    original_update = adapter.update_attention
    qwen_layers = tuple(adapter.config.layers)

    @wraps(original_update)
    def coordinated_update_attention(state, memory, layer, sigma, roi_hidden, query, rope):
        injected, next_state = original_update(state, memory, layer, sigma, roi_hidden, query, rope)
        v9 = model._native_v9_execution.get()
        if v9 is None:
            return injected, next_state
        coordinator = v9.coordinator
        is_id = coordinator.is_identity()
        diag = current_v9_diagnostics()
        if is_id and diag is None:
            return injected, next_state

        hand_mult = v9.hand_multiplier.to(device=injected.device, dtype=injected.dtype).reshape(())
        if not is_id:
            injected = injected * hand_mult

        eff_strength = float(v9.hand_strength)
        cap_info = None
        if not is_id and eff_strength > 0.0 and coordinator.config.residual_cap.cap_for('contact_hand') is not None:
            eff_delta = injected * eff_strength
            capped_eff, cap_info = coordinator.apply_residual_cap('contact_hand', eff_delta, roi_hidden)
            if cap_info.get('capped'):
                injected = capped_eff / eff_strength

        if diag is not None:
            sigma_val = float(sigma.detach().float().reshape(()).item())
            mult_val = float(hand_mult.detach().float().item())
            diag.record_hand_attention(
                step=v9.step_index,
                layer=int(layer),
                qwen_layer=int(qwen_layers[layer]),
                sigma=sigma_val,
                effective_delta=injected * eff_strength,
                roi_hidden=roi_hidden,
                effective_strength=eff_strength * mult_val,
                external_multiplier=mult_val,
                cap_info=cap_info,
            )
            if cap_info is not None:
                diag.record_cap(step=v9.step_index, layer=int(qwen_layers[layer]), sigma=sigma_val,
                                branch='contact_hand', info=cap_info)
        return injected, next_state

    coordinated_update_attention._native_v9_wrapped = True
    adapter.update_attention = coordinated_update_attention


def install_native_full_v9(model, runtime, *, hand_prior=None):
    if not isinstance(runtime, NativeFullRuntimeV9):
        raise ValueError('Native V9 runtime required')
    _validate_native_installation(model, runtime)
    adapter = runtime.contact_hand_adapter
    blocks = _hand_installation_blocks(model, adapter, hand_prior)
    report = _attach_native_control(model, runtime, NativeV9TransformerMixin)
    # Upgrade attached transformer blocks from V6.2 BlockMixin to NativeV9BlockMixin.
    for block in model.transformer_blocks:
        bases = tuple(b for b in block.__class__.__bases__ if b is not BlockMixin)
        block.__class__ = type('NativeFullV9' + block.__class__.__name__, (NativeV9BlockMixin, *bases), {})
    _attach_hand_adapter(model, adapter, hand_prior, blocks, model._native_v62_signature)
    model.add_module('native_v9_coordinator', runtime.coordinator)
    model._native_v9_binding = ContextVar('native_v9_binding_' + str(id(model)), default=None)
    model._native_v9_execution = ContextVar('native_v9_execution_' + str(id(model)), default=None)
    _install_hand_coordinator_wrapper(model)
    return {
        **report,
        'architecture': ARCHITECTURE,
        'contact_hand_layers': adapter.config.layers,
        'contact_hand_injection': 'qwen_attention',
        'native_detail_regions': ('face',),
        'v9_control_preset': runtime.control_config.preset,
        'v9_coordinator': runtime.control_config.to_dict(),
    }


@contextmanager
def bind_native_full_v9(
    model,
    control,
    hand_condition=None,
    *,
    options=None,
    hand_strength=1.0,
    source_hashes=None,
    prior_strength=0.0,
    support_mask=None,
    control_config: ControlConfigV9 | None = None,
    **native_binding,
):
    if not isinstance(model, NativeV9TransformerMixin) or not isinstance(control, PreparedNativeFullControlV62):
        raise ValueError('Installed V9 model and prepared Native control required')
    if model._native_v9_binding.get() is not None:
        raise ValueError('Clean installed V9 binding required')
    options = options or NativeControlOptionsV5(hand=False)
    if options.hand:
        raise ValueError('V9 requires hand=False for Native block controls')
    for strength in (hand_strength, prior_strength):
        if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
            raise ValueError('V9 hand strengths must be finite and nonnegative')
    if hand_condition is not None:
        if not isinstance(hand_condition, HandCondition):
            raise TypeError('Expected a Contact Hand condition')
        hand_condition.validate()
        if (control.pose.canvas_ids != (hand_condition.canvas.fingerprint(),)
                or control.pose.target_token_hw != hand_condition.canvas.token_hw):
            raise ValueError('V9 hand and Native controls must share the exact target Canvas')
        people = tuple(pid if active else None for pid, active in
                       zip(control.routing.person_ids[0], control.pose.person_valid[0].tolist()))
        if hand_condition.person_ids != people:
            raise ValueError('V9 hand and Native controls must have the same A/B person order')
    elif hand_strength or prior_strength:
        raise ValueError('Positive hand strength requires a Contact Hand condition')

    coordinator = (
        DenoiseControlCoordinator(control_config)
        if control_config is not None
        else model.native_v9_coordinator
    )
    with bind_native_full_v62(model, control, options=options, **native_binding):
        with bind_hand_condition(
            model, hand_condition, strength=hand_strength,
            source_hashes=source_hashes, prior_strength=prior_strength, support_mask=support_mask,
        ):
            ch_binding = model._contact_hand_binding.get()
            hand_memory = None if ch_binding is None else ch_binding.memory
            masks = extract_spatial_masks(
                control,
                hand_condition=hand_condition,
                hand_memory=hand_memory,
                hand_support_mask=support_mask,
                device=control.pose.coverage.device,
            )
            token = model._native_v9_binding.set(
                V9Binding(coordinator=coordinator, spatial_masks=masks, hand_strength=float(hand_strength))
            )
            try:
                yield model
            finally:
                model._native_v9_binding.reset(token)
