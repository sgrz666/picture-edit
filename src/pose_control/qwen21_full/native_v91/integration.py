"""Native V9.1 installation: Unified Attention Capture (Hand + FaceID parallel) + V9.1 Coordinator."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import math

import torch

from ...contact_hand_adapter.conditions import HandCondition
from ...residual_ablation import residual_ablation_active, scale_residual
from ...contact_hand_adapter.integration import (
    _checkpoint_hand_block,
    _hand_installation_blocks,
    _target_positions,
    bind_hand_condition,
)
from ...native_faceid.contracts import FaceIDCondition
from ...native_faceid.diagnostics import current_faceid_diagnostics
from ...native_faceid.layer_gate import is_layer_active
from ...native_faceid.integration import (
    FaceIDBinding,
    FaceIDExecution,
    _validate_faceid_backbone,
    attach_unified_attention_hooks,
    bind_faceid_condition,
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
from ..native_v9.coordinator import SpatialMasksV9, extract_spatial_masks
from ..native_v9.diagnostics import _rms_ratio, current_v9_diagnostics
from ..native_v9.integration import (
    NativeV9BlockMixin,
    NativeV9TransformerMixin,
    V9Binding,
    V9Execution,
    _install_hand_coordinator_wrapper,
)
from .contracts import ARCHITECTURE, ControlConfigV91
from .coordinator import DenoiseControlCoordinatorV91
from .runtime import NativeFullRuntimeV91


class NativeV91BlockMixin(NativeV9BlockMixin):
    """V9.1 block wrapper supporting unified V9 residual controls + FaceID ON/OFF block-impact probe."""

    def forward(self, *args, native_v62_execution=None, **kwargs):
        owner = self._native_v62_owner()
        if owner is None:
            raise RuntimeError('V9.1 transformer owner missing')
        execution = native_v62_execution or owner._native_v62_execution.get()
        v9 = owner._native_v9_execution.get()
        diag_v9 = current_v9_diagnostics()
        diag_fid = current_faceid_diagnostics()

        if execution is None or not execution.body.enabled or v9 is None:
            return BlockMixin.forward(self, *args, native_v62_execution=native_v62_execution, **kwargs)

        layer = self._native_v62_layer
        hand_layers = owner.contact_hand_adapter.config.layers
        faceid_layers = owner.native_faceid_adapter.config.layers
        hand_exec = owner._contact_hand_execution.get()
        faceid_exec = owner._faceid_execution.get()

        should_probe_hand = (
            diag_v9 is not None
            and diag_v9.should_probe_hand_step(v9.step_index)
            and (layer in hand_layers)
            and hand_exec is not None
            and hand_exec.strength > 0
            and hand_exec.roi_positions is not None
        )
        should_probe_faceid = (
            diag_fid is not None
            and diag_fid.should_probe_step(v9.step_index)
            and (layer in faceid_layers)
            and faceid_exec is not None
            and faceid_exec.memory is not None
            and bool((torch.as_tensor(faceid_exec.strength) > 0).any())
        )

        # Fast-path bit-for-bit identity when block coordinator is identity and no diagnostics/probes are active.
        if v9.coordinator.is_identity() and diag_v9 is None and not should_probe_faceid and not residual_ablation_active():
            return BlockMixin.forward(self, *args, native_v62_execution=native_v62_execution, **kwargs)

        # Snapshot Hand state before Qwen block runs so FaceID ON/OFF side probe never mutates Hand Memory!
        pre_hand_state = None
        if should_probe_faceid and hand_exec is not None and hand_exec.state is not None:
            pre_hand_state = hand_exec.state.detach().clone()

        # Run actual Qwen block (internally runs Qwen Native + Contact Hand V3 + FaceID in parallel).
        original = super(BlockMixin, self).forward(*args, **kwargs)
        post_hand_state = None if hand_exec is None else hand_exec.state

        e = execution.body
        p = execution.prepared
        options = execution.options
        config = owner._native_v62_config
        base_strength = owner.native_v62_strength
        coordinator = v9.coordinator
        masks = v9.spatial_masks
        is_id = coordinator.is_identity()
        sigma_val = float(e.sigma.detach().float().mean().item())
        faceid_active = (
            faceid_exec is not None
            and faceid_exec.memory is not None
            and bool((torch.as_tensor(faceid_exec.strength) > 0).any())
        )

        # Fixed-input Hand ON/OFF block-output probe (leaves FaceID & Hand state untouched)
        original_hand_off = None
        if should_probe_hand:
            with torch.no_grad():
                p_v9 = diag_v9.pause()
                p_fid = diag_fid.pause() if diag_fid is not None else None
                with p_v9:
                    if p_fid is not None:
                        p_fid.__enter__()
                    token_off = owner._contact_hand_execution.set(None)
                    try:
                        original_hand_off = super(BlockMixin, self).forward(*args, **kwargs)
                    finally:
                        owner._contact_hand_execution.reset(token_off)
                        if p_fid is not None:
                            p_fid.__exit__(None, None, None)

        # Fixed-input FaceID ON/OFF block-output probe (restores Hand state before & after so Hand Memory is untouched!)
        if should_probe_faceid:
            with torch.no_grad(), diag_fid.pause():
                p_v9 = diag_v9.pause() if diag_v9 is not None else None
                if p_v9 is not None:
                    p_v9.__enter__()
                token_fid_off = owner._faceid_execution.set(None)
                try:
                    if hand_exec is not None and pre_hand_state is not None:
                        hand_exec.state = pre_hand_state
                    original_faceid_off = super(BlockMixin, self).forward(*args, **kwargs)
                finally:
                    owner._faceid_execution.reset(token_fid_off)
                    if hand_exec is not None:
                        hand_exec.state = post_hand_state
                    if p_v9 is not None:
                        p_v9.__exit__(None, None, None)
            with torch.no_grad():
                h_on = original[:, e.target_mask].float()
                h_off = original_faceid_off[:, e.target_mask].float()
                diag_fid.record_block_impact(
                    step=v9.step_index,
                    qwen_layer=layer,
                    sigma=sigma_val,
                    block_delta=h_on - h_off,
                    hidden_off=h_off,
                    routing=faceid_exec.memory.routing,
                )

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
            body_update = body_update * gate
            if e.valid_mask is not None:
                body_update = body_update * e.valid_mask[..., None]

            body_att = (
                None
                if is_id
                else coordinator.pose_spatial_attenuation(e.sigma, masks, target='body', faceid_active=faceid_active)
            )
            if body_att is not None:
                body_update = body_update * body_att[..., None]
                if diag_v9 is not None and layer == config.injection_layers[0]:
                    diag_v9.record_attenuation(step=v9.step_index, layer=layer, sigma=sigma_val,
                                               target='body', attenuation=body_att, masks=masks)
            if not is_id and body_gain.any():
                body_update, cap_info = coordinator.apply_residual_cap(
                    'body', body_update, hidden, active_mask=None if masks is None else masks.body_fg
                )
                if diag_v9 is not None:
                    diag_v9.record_cap(step=v9.step_index, layer=layer, sigma=sigma_val, branch='body', info=cap_info)
            if layer in owner.native_body.config.injection_layers:
                body_update = scale_residual('body', body_update, hidden, layer=layer)
                branch_deltas['body'] = body_update
            observe_branch('body', body_update, hidden, layer=layer, metadata=p.gates.metadata)
            observe_residual('body', body_update, layer=layer, sigma=e.sigma, gain=body_gain)
            delta = body_update

            # --- 2. Interaction branch (legacy Face/Detail/Hand are permanently retired in V9.1) ---
            if layer in config.injection_layers:
                inter_gain = base_strength('interaction', layer, e.sigma, options)
                if not is_id:
                    inter_gain = inter_gain * coordinator.branch_multiplier('interaction', e.sigma).to(inter_gain.device, inter_gain.dtype)
                if inter_gain.any() and p.relation_valid.any():
                    update = owner.native_v62_interaction(query, p, layer=layer, sigma=e.sigma) * inter_gain[:, None, None]
                    if e.valid_mask is not None:
                        update = update * e.valid_mask[..., None]
                    update = update * p.gates.interaction[..., None]
                    if not is_id:
                        update, cap_info = coordinator.apply_residual_cap(
                            'interaction', update, hidden, active_mask=p.gates.interaction
                        )
                        if diag_v9 is not None:
                            diag_v9.record_cap(step=v9.step_index, layer=layer, sigma=sigma_val, branch='interaction', info=cap_info)
                    update = scale_residual('interaction', update, hidden, layer=layer)
                    observe_branch('interaction', update, hidden, layer=layer, metadata=p.gates.metadata)
                    observe_residual('interaction', update, layer=layer, sigma=e.sigma, gain=inter_gain)
                    branch_deltas['interaction'] = update
                    delta = delta + update
                else:
                    observe_residual('interaction', None, layer=layer, sigma=e.sigma, gain=inter_gain,
                                     condition_valid=p.relation_valid.any())

            # --- 3. PoseLink branch ---
            if layer in owner.native_v62_poselink.config.injection_layers and execution.poselink_strength:
                eff_pose_strength = (
                    execution.poselink_strength
                    if is_id
                    else coordinator.branch_multiplier('poselink', e.sigma).to(hidden.device, torch.float32) * float(execution.poselink_strength)
                )
                has_pose = bool(eff_pose_strength.any()) if torch.is_tensor(eff_pose_strength) else bool(eff_pose_strength)
                if has_pose:
                    update = owner.native_v62_poselink(
                        hidden, original.float(), execution.pose_layout, p.pose,
                        layer=layer, sigma=e.sigma, strength=eff_pose_strength,
                        spatial=p.spatial, routing=p.routing,
                    )
                    if e.valid_mask is not None and not torch.equal(e.valid_mask.float(), p.pose.coverage):
                        raise ValueError('V9.1 injection coverage differs from PoseLink canvas')
                    pl_att = (
                        None
                        if is_id
                        else coordinator.pose_spatial_attenuation(e.sigma, masks, target='poselink', faceid_active=faceid_active)
                    )
                    if pl_att is not None:
                        update = update * pl_att[..., None]
                        if diag_v9 is not None and layer == owner.native_v62_poselink.config.injection_layers[0]:
                            diag_v9.record_attenuation(step=v9.step_index, layer=layer, sigma=sigma_val,
                                                       target='poselink', attenuation=pl_att, masks=masks)
                    if not is_id:
                        update, cap_info = coordinator.apply_residual_cap(
                            'poselink', update, hidden, active_mask=None if masks is None else masks.body_fg
                        )
                        if diag_v9 is not None:
                            diag_v9.record_cap(step=v9.step_index, layer=layer, sigma=sigma_val, branch='poselink', info=cap_info)
                else:
                    update = hidden.new_zeros(hidden.shape)
                update = scale_residual('poselink', update, hidden, layer=layer)
                observe_branch('poselink', update, hidden, layer=layer, metadata=p.gates.metadata)
                observe_residual('poselink', update, layer=layer, sigma=e.sigma)
                branch_deltas['poselink'] = update
                delta = delta + update

            # --- 4. V9 Diagnostics & Hand block impact ---
            if diag_v9 is not None and branch_deltas:
                diag_v9.record_block_branches(
                    step=v9.step_index, layer=layer, sigma=sigma_val, hidden=hidden,
                    branch_deltas={**branch_deltas, 'total_native': delta}, masks=masks, valid_mask=e.valid_mask,
                )
            if should_probe_hand and original_hand_off is not None:
                with torch.no_grad():
                    hidden_off = original_hand_off[:, e.target_mask].float()
                    diag_v9.record_hand_block_impact(
                        step=v9.step_index, qwen_layer=layer, sigma=sigma_val,
                        hand_block_delta=hidden - hidden_off, hidden_hand_off=hidden_off,
                        masks=masks, valid_mask=e.valid_mask,
                        native_deltas=branch_deltas if branch_deltas else None,
                    )

        # Ablation layer gate: keep diagnostics/delta bookkeeping intact but block
        # the actual block-output write for inactive Qwen layers (default: all active).
        if not is_layer_active(layer):
            delta = hidden.new_zeros(hidden.shape)

        result = original.clone()
        result[:, e.target_mask] = _IdentitySafeAdd.apply(original[:, e.target_mask], delta.to(original.dtype))
        return result


class NativeV91TransformerMixin(NativeV9TransformerMixin):
    """Unified forward & non-reentrant checkpointing across Native + Contact Hand V3 + FaceID."""

    def _native_checkpoint_block(self, checkpoint, block, execution, *args):
        v9_exec = self._native_v9_execution.get()
        fid_exec = self._faceid_execution.get()
        fid_mem = None if fid_exec is None else fid_exec.memory

        def run_block_with_all(fid_tokens, fid_summary, fid_k, fid_v, *block_args):
            h_v9 = self._native_v9_execution.set(v9_exec)
            local_fid = None
            if fid_exec is not None:
                local_mem = None if fid_mem is None else replace(
                    fid_mem, id_tokens=fid_tokens, id_summary=fid_summary, shared_k=fid_k, shared_v=fid_v
                )
                local_fid = replace(fid_exec, memory=local_mem)
            h_fid = self._faceid_execution.set(local_fid)
            try:
                return block(*block_args, native_v62_execution=execution)
            finally:
                self._faceid_execution.reset(h_fid)
                self._native_v9_execution.reset(h_v9)

        t_tok = None if fid_mem is None else fid_mem.id_tokens
        t_sum = None if fid_mem is None else fid_mem.id_summary
        t_k = None if fid_mem is None else fid_mem.shared_k
        t_v = None if fid_mem is None else fid_mem.shared_v

        return _checkpoint_hand_block(
            checkpoint,
            self._contact_hand_execution,
            self._contact_hand_blocks,
            block,
            run_block_with_all,
            t_tok, t_sum, t_k, t_v, *args,
        )

    def forward(self, *args, **kwargs):
        v9_binding = self._native_v9_binding.get()
        fid_binding = self._faceid_binding.get()
        if v9_binding is None and fid_binding is None:
            return super(NativeV9TransformerMixin, self).forward(*args, **kwargs)

        bound = self._native_v62_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        sigma = values['timestep']
        device = values['hidden_states'].device
        coordinator = v9_binding.coordinator if v9_binding is not None else self.native_v9_coordinator
        diag_v9 = current_v9_diagnostics()
        diag_fid = current_faceid_diagnostics()
        step_index = diag_v9.next_step() if diag_v9 is not None else 0

        # Prepare FaceID execution if bound and external effective strength > 0
        fid_exec = None
        if fid_binding is not None and fid_binding.condition is not None and fid_binding.strength > 0.0:
            faceid_mult = coordinator.branch_multiplier('face_id', sigma).to(device=device, dtype=torch.float32)
            eff_fid_strength = faceid_mult * float(fid_binding.strength)
            if bool((eff_fid_strength > 0).any()):
                if values.get('kv_cache') is not None or values.get('kv_cache_mode') is not None:
                    raise ValueError('Native V9.1 FaceID requires use_kv_cache=False')
                adapter = self.native_faceid_adapter
                memory = fid_binding.memory
                with torch.autocast(device_type=device.type, enabled=False):
                    if memory is None:
                        memory = adapter.prepare(fid_binding.condition.to(device))
                target_positions = _target_positions(self, values, memory.routing.token_hw)
                if diag_fid is not None:
                    diag_fid.record_condition(memory)
                cap_mode, cap_value, cap_eps = coordinator.faceid_cap_spec()
                cap_fn = (
                    coordinator.apply_faceid_attention_cap
                    if (cap_value is not None and cap_mode == 'joint_roi_rms')
                    else None
                )
                fid_exec = FaceIDExecution(
                    adapter=adapter,
                    memory=memory,
                    target_positions=target_positions,
                    sigma=sigma,
                    strength=eff_fid_strength,
                    step_index=step_index,
                    cap_fn=cap_fn,
                    cap_mode=cap_mode,
                    cap_value=cap_value,
                    cap_eps=cap_eps,
                )

        hand_mult = (
            torch.ones_like(sigma, dtype=torch.float32)
            if coordinator.is_identity()
            else coordinator.branch_multiplier('contact_hand', sigma)
        )
        masks = None if (v9_binding is None or v9_binding.spatial_masks is None) else v9_binding.spatial_masks.to(device)
        v9_exec = V9Execution(
            coordinator=coordinator,
            spatial_masks=masks,
            step_index=step_index,
            hand_strength=0.0 if v9_binding is None else v9_binding.hand_strength,
            hand_multiplier=hand_mult,
        )
        t_v9 = self._native_v9_execution.set(v9_exec)
        t_fid = self._faceid_execution.set(fid_exec)
        try:
            # Skip NativeV9TransformerMixin.forward (we already set _native_v9_execution) and invoke V8 chain.
            return super(NativeV9TransformerMixin, self).forward(*args, **kwargs)
        finally:
            self._faceid_execution.reset(t_fid)
            self._native_v9_execution.reset(t_v9)


def install_native_full_v91(model, runtime: NativeFullRuntimeV91, *, hand_prior=None) -> dict:
    """Install V9.1 once on a clean Qwen backbone using ONE Unified Native Attention Capture."""
    if not isinstance(runtime, NativeFullRuntimeV91):
        raise ValueError('NativeFullRuntimeV91 required')
    _validate_native_installation(model, runtime)
    _validate_faceid_backbone(model, runtime.faceid_adapter)
    hand_adapter = runtime.contact_hand_adapter
    hand_blocks = _hand_installation_blocks(model, hand_adapter, hand_prior)

    # Preserve exact parameter trainability flags across installation
    flags = {id(p): p.requires_grad for p in runtime.parameters()}
    report = _attach_native_control(model, runtime, NativeV91TransformerMixin)
    model._native_v62_local_regions = ()  # Legacy Face/Hand block controllers permanently retired!

    for block in model.transformer_blocks:
        bases = tuple(b for b in block.__class__.__bases__ if b is not BlockMixin)
        block.__class__ = type('NativeFullV91' + block.__class__.__name__, (NativeV91BlockMixin, *bases), {})

    model.add_module('contact_hand_adapter', hand_adapter)
    model.add_module('contact_hand_prior', None if hand_prior is None else hand_prior.requires_grad_(False).eval())
    model.add_module('native_faceid_adapter', runtime.faceid_adapter)
    model.add_module('native_v9_coordinator', runtime.coordinator)
    for p in runtime.parameters():
        p.requires_grad_(flags[id(p)])

    model._contact_hand_signature = model._native_v62_signature
    model._contact_hand_binding = ContextVar('contact_hand_binding_' + str(id(model)), default=None)
    model._contact_hand_execution = ContextVar('contact_hand_execution_' + str(id(model)), default=None)
    model._contact_hand_blocks = frozenset(hand_blocks)
    model._faceid_signature = model._native_v62_signature
    model._faceid_binding = ContextVar('faceid_binding_' + str(id(model)), default=None)
    model._faceid_execution = ContextVar('faceid_execution_' + str(id(model)), default=None)
    model._native_v9_binding = ContextVar('native_v9_binding_' + str(id(model)), default=None)
    model._native_v9_execution = ContextVar('native_v9_execution_' + str(id(model)), default=None)

    # Attach ONE unified hook set per attention layer for both Contact Hand V3 and FaceID in parallel.
    attn_report = attach_unified_attention_hooks(
        model,
        hand_adapter=hand_adapter,
        hand_prior=hand_prior,
        faceid_adapter=runtime.faceid_adapter,
        hand_execution=model._contact_hand_execution,
        faceid_execution=model._faceid_execution,
    )
    _install_hand_coordinator_wrapper(model)

    return {
        **report,
        **attn_report,
        'architecture': ARCHITECTURE,
        'contact_hand_layers': hand_adapter.config.layers,
        'faceid_layers': runtime.faceid_adapter.config.layers,
        'attention_injection': 'parallel_unified_qwen_attention',
        'legacy_face_active': False,
        'v91_control_preset': runtime.control_config.preset,
        'v91_coordinator': runtime.control_config.to_dict(),
    }


@contextmanager
def bind_native_full_v91(
    model,
    control,
    hand_condition=None,
    faceid_condition: FaceIDCondition | None = None,
    *,
    options=None,
    hand_strength: float = 1.0,
    faceid_strength: float = 1.0,
    source_hashes=None,
    prior_strength: float = 0.0,
    support_mask=None,
    control_config: ControlConfigV91 | None = None,
    **native_binding,
):
    if not isinstance(model, NativeV91TransformerMixin) or not isinstance(control, PreparedNativeFullControlV62):
        raise ValueError('Installed V9.1 model and prepared Native control required')
    if model._native_v9_binding.get() is not None:
        raise ValueError('Clean installed V9.1 binding required')
    options = options or NativeControlOptionsV5(face=False, hand=False, detail=False)
    if options.face or options.detail or options.hand:
        raise ValueError('V9.1 forbids activating legacy face, detail, or hand block controls simultaneously with FaceID')
    for strength in (hand_strength, prior_strength, faceid_strength):
        if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
            raise ValueError('V9.1 hand and FaceID strengths must be finite and nonnegative')

    people = tuple(
        pid if active else None
        for pid, active in zip(control.routing.person_ids[0], control.pose.person_valid[0].tolist())
    )
    if hand_condition is not None:
        if not isinstance(hand_condition, HandCondition):
            raise TypeError('Expected a Contact Hand condition')
        hand_condition.validate()
        if (control.pose.canvas_ids != (hand_condition.canvas.fingerprint(),)
                or control.pose.target_token_hw != hand_condition.canvas.token_hw):
            raise ValueError('V9.1 hand and Native controls must share the exact target Canvas')
        if hand_condition.person_ids != people:
            raise ValueError('V9.1 hand and Native controls must have the same A/B person order')
    elif hand_strength or prior_strength:
        raise ValueError('Positive hand strength requires a Contact Hand condition')

    if faceid_condition is not None:
        if not isinstance(faceid_condition, FaceIDCondition):
            raise TypeError('Expected a FaceIDCondition')
        faceid_condition.validate()
        if (control.pose.canvas_ids != faceid_condition.routing.canvas_ids
                or control.pose.target_token_hw != faceid_condition.routing.token_hw):
            raise ValueError('V9.1 FaceID and Native controls must share the exact target Canvas and real token_hw')
        for row_idx in range(len(control.pose.canvas_ids)):
            row_people = tuple(
                pid if active else None
                for pid, active in zip(control.routing.person_ids[row_idx], control.pose.person_valid[row_idx].tolist())
            )
            fid_people = faceid_condition.routing.person_ids[row_idx]
            if fid_people != row_people[:len(fid_people)]:
                raise ValueError('V9.1 FaceID and Native controls must have the same A/B person order')
    elif faceid_strength > 0:
        raise ValueError('Positive faceid_strength requires a FaceIDCondition')

    coordinator = (
        DenoiseControlCoordinatorV91(control_config)
        if control_config is not None
        else model.native_v9_coordinator
    )
    with bind_native_full_v62(model, control, options=options, **native_binding):
        with bind_hand_condition(
            model, hand_condition, strength=hand_strength,
            source_hashes=source_hashes, prior_strength=prior_strength, support_mask=support_mask,
        ):
            with bind_faceid_condition(model, faceid_condition, strength=faceid_strength):
                ch_binding = model._contact_hand_binding.get()
                hand_memory = None if ch_binding is None else ch_binding.memory
                masks = extract_spatial_masks(
                    control,
                    hand_condition=hand_condition,
                    hand_memory=hand_memory,
                    hand_support_mask=support_mask,
                    device=control.pose.coverage.device,
                )
                # Populate Face mask from FaceIDRouting (for diagnostics / optional spatial attenuation)
                if faceid_condition is not None:
                    face_union = faceid_condition.routing.person_weights.to(masks.face.device).sum(dim=1).clamp(0.0, 1.0)
                    masks = SpatialMasksV9(
                        face=face_union, hand=masks.hand, body_fg=masks.body_fg,
                        contact=masks.contact, token_hw=masks.token_hw,
                    )
                token = model._native_v9_binding.set(
                    V9Binding(coordinator=coordinator, spatial_masks=masks, hand_strength=float(hand_strength))
                )
                try:
                    yield model
                finally:
                    model._native_v9_binding.reset(token)
