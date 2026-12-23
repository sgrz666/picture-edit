"""Write Hand and FaceID deltas without capturing Qwen Q/K/V or attention features."""
from functools import partial

import torch

from ...native_faceid.diagnostics import current_faceid_diagnostics
from ...native_faceid.layer_gate import is_layer_active
from ...residual_ablation import residual_write_enabled, scale_residual
from ..native_v9.diagnostics import current_v9_diagnostics


def _hand_delta(hand, layer, v9):
    adapter, memory = hand.adapter, hand.memory
    # Use support-normalized spatial evidence for each ROI token. The existing
    # instance router still sees the individual slots and their contact metadata.
    spatial = memory.spatial
    if spatial.ndim == 3:
        support = memory.support[:, memory.roi].T
        weights = support / support.sum(-1, keepdim=True).clamp_min(1e-8)
        spatial = (spatial * weights[..., None]).sum(1)
    context = adapter.native_values(spatial)
    query = adapter.key_norm(adapter.native_keys(spatial).unflatten(-1, (adapter.config.base_heads, -1)))
    # Every layer starts from the immutable hand condition, including recomputation.
    delta, _ = adapter.update_attention(memory.tokens, memory, layer, hand.sigma, context, query, None)
    if v9 is None:
        return delta * hand.strength, {}
    delta = delta * hand.strength * v9.hand_multiplier.reshape(())
    return v9.coordinator.apply_residual_cap('contact_hand', delta)


def _face_delta(face, layer):
    per_person = face.cap_mode == 'per_person_roi_rms' and face.cap_value is not None
    caps = dict(per_person_cap=face.cap_value, cap_eps=face.cap_eps) if per_person else {}
    delta, meta = face.adapter.forward_attention(
        None, face.memory, layer, face.sigma, strength=face.strength, **caps,
    )
    info = None
    if per_person:
        info = dict(mode=face.cap_mode, reference_space='absolute_rms', cap=face.cap_value)
    elif face.cap_fn is not None and not meta.get('skipped'):
        delta, info = face.cap_fn(delta, face.memory.routing)
    return delta, meta, info


def _write_attention(_module, _args, output, *, layer, hand_layer, face_layer,
                     hand_execution, face_execution, v9_execution):
    if not is_layer_active(layer):
        return
    hand = hand_execution.get() if hand_execution is not None else None
    face = face_execution.get() if face_execution is not None else None
    v9 = v9_execution.get() if v9_execution is not None else None
    hand_active = hand_layer is not None and hand is not None and hand.roi_positions is not None
    face_active = face_layer is not None and face is not None and face.memory is not None
    if not (hand_active or face_active):
        return
    if v9_execution is not None and v9 is None:
        raise RuntimeError('Static attention requires bind_native_full_v91')

    with torch.autocast(device_type=output.device.type, enabled=False):
        if hand_active:
            delta, info = _hand_delta(hand, hand_layer, v9)
            diag = current_v9_diagnostics()
            if diag is not None and v9 is not None:
                multiplier = float(v9.hand_multiplier.item())
                diag.record_hand_attention(
                    step=v9.step_index, layer=hand_layer, qwen_layer=layer, sigma=float(hand.sigma.item()),
                    effective_delta=delta, roi_hidden=None, effective_strength=hand.strength * multiplier,
                    external_multiplier=multiplier, cap_info=info,
                )
                if info['cap'] is not None:
                    diag.record_cap(step=v9.step_index, layer=layer, sigma=float(hand.sigma.item()),
                                    branch='contact_hand', info=info)
            delta = scale_residual('hand', delta[None], None, layer=layer, positions=hand.roi_positions)
            if residual_write_enabled('hand'):
                output = output.index_add(1, hand.roi_positions, delta.to(output.dtype))
        if face_active:
            delta, meta, info = _face_delta(face, face_layer)
            diag = current_faceid_diagnostics()
            if diag is not None and not meta.get('skipped'):
                diag.record_attention_step(
                    step=face.step_index, adapter_layer=face_layer, qwen_layer=layer,
                    sigma=float(face.sigma.item()), effective_strength=float(face.strength),
                    attn_meta=meta, cap_info=info,
                )
            delta = scale_residual('face', delta, None, layer=layer, positions=face.target_positions)
            if residual_write_enabled('face'):
                output = output.index_add(1, face.target_positions, delta.to(output.dtype))
    return output


def attach_static_attention(model, *, hand_adapter=None, faceid_adapter=None,
                            hand_execution=None, faceid_execution=None, v9_execution=None):
    """Install output hooks only, for standalone or coordinated residuals."""
    if hand_adapter is not None and hand_adapter.native_lora:
        raise ValueError('Static attention cannot use Qwen-dependent native hand LoRA')
    if getattr(model, '_unified_attention_hooks_installed', False):
        raise ValueError('Static attention already installed')
    hand = {} if hand_adapter is None else {layer: i for i, layer in enumerate(hand_adapter.config.layers)}
    face = {} if faceid_adapter is None else {layer: i for i, layer in enumerate(faceid_adapter.config.layers)}
    if (hand and hand_execution is None) or (face and faceid_execution is None):
        raise ValueError('Static attention requires execution contexts for active adapters')
    for layer in sorted(hand.keys() | face.keys()):
        hook = partial(
            _write_attention, layer=layer, hand_layer=hand.get(layer), face_layer=face.get(layer),
            hand_execution=hand_execution, face_execution=faceid_execution,
            v9_execution=v9_execution,
        )
        model.transformer_blocks[layer].attn.register_forward_hook(hook)
    model._unified_attention_hooks_installed = True
    return {
        'unified_attention_capture': False, 'hooked_blocks': len(hand.keys() | face.keys()),
        'hand_layers': tuple(hand), 'faceid_layers': tuple(face),
    }
