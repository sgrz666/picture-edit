"""Unified Native Attention Capture for parallel Qwen Native + Contact Hand V3 + FaceID injection."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, replace
from functools import partial, wraps
import inspect
import math

import torch

from ..contact_hand_adapter.integration import (
    _capture_prior_projection,
    _target_positions,
)
from ..contact_hand_adapter.prior import prior_attention_delta
from ..residual_ablation import residual_write_enabled, scale_residual
from .contracts import FaceIDCondition, PreparedFaceIDMemory
from .diagnostics import current_faceid_diagnostics
from .layer_gate import is_layer_active
from .runtime import NativeFaceIDAdapter


@dataclass(frozen=True)
class FaceIDBinding:
    condition: FaceIDCondition | None
    strength: float
    memory: PreparedFaceIDMemory | None = None


@dataclass
class FaceIDExecution:
    adapter: NativeFaceIDAdapter
    memory: PreparedFaceIDMemory | None
    target_positions: torch.Tensor | None
    sigma: torch.Tensor
    strength: float | torch.Tensor
    step_index: int = 0
    cap_fn: object | None = None
    cap_mode: str = 'per_person_roi_rms'
    cap_value: float | None = None
    cap_eps: float = 1e-6


@dataclass
class UnifiedAttentionCapture:
    """Captures ONE pre-RoPE norm_q Query and feeds both Contact Hand V3 and FaceID in parallel."""

    attention: object
    hand_roi: torch.Tensor | None
    prior_roi: torch.Tensor | None
    faceid_positions: torch.Tensor | None
    hand_query: torch.Tensor | None = None          # [R_hand, H, D] pre-RoPE
    faceid_query: torch.Tensor | None = None        # [B, N_target, H, D] pre-RoPE
    native_values: torch.Tensor | None = None
    prior_projected: dict = field(default_factory=dict)
    handle: Token | None = None


_UNIFIED_CAPTURE: ContextVar[UnifiedAttentionCapture | None] = ContextVar('unified_native_attention_capture', default=None)


def _capture_unified_query(norm, _inputs, output):
    capture = _UNIFIED_CAPTURE.get()
    if capture is None or capture.attention.norm_q is not norm:
        return
    if capture.hand_roi is not None:
        capture.hand_query = output[0].index_select(0, capture.hand_roi)
    if capture.faceid_positions is not None:
        capture.faceid_query = output.index_select(1, capture.faceid_positions)


def _capture_unified_native_values(module, inputs):
    capture = _UNIFIED_CAPTURE.get()
    if capture is not None and capture.hand_roi is not None and capture.attention.to_out[0] is module:
        capture.native_values = inputs[0][0].index_select(0, capture.hand_roi)


def _capture_unified_prior_projection(_module, _args, output, *, name):
    capture = _UNIFIED_CAPTURE.get()
    if capture is not None and capture.prior_roi is not None:
        capture.prior_projected[name] = output[:, capture.prior_roi] if name == 'query' else output


def _begin_unified_attention(
    attention,
    _args,
    *,
    hand_execution: ContextVar | None,
    faceid_execution: ContextVar | None,
    hand_layer: int | None,
    prior_layer: int | None,
    faceid_layer: int | None,
):
    h_exec = None if hand_execution is None else hand_execution.get()
    f_exec = None if faceid_execution is None else faceid_execution.get()

    hand_roi = h_exec.roi_positions if (h_exec is not None and hand_layer is not None) else None
    prior_roi = h_exec.prior_positions if (h_exec is not None and prior_layer is not None) else None
    faceid_pos = None
    if f_exec is not None and faceid_layer is not None and f_exec.memory is not None and f_exec.target_positions is not None:
        s_t = torch.as_tensor(f_exec.strength)
        if bool((s_t > 0).any()):
            faceid_pos = f_exec.target_positions

    if hand_roi is not None or prior_roi is not None or faceid_pos is not None:
        capture = UnifiedAttentionCapture(attention, hand_roi, prior_roi, faceid_pos)
        capture.handle = _UNIFIED_CAPTURE.set(capture)


def _end_unified_attention(
    attention,
    args,
    kwargs,
    native,
    *,
    hand_execution: ContextVar | None,
    faceid_execution: ContextVar | None,
    hand_layer: int | None,
    prior_layer: int | None,
    faceid_layer: int | None,
    qwen_layer: int,
):
    capture = _UNIFIED_CAPTURE.get()
    if capture is None or capture.attention is not attention:
        return None
    _UNIFIED_CAPTURE.reset(capture.handle)
    if native is None:  # Exception or early exit during non-reentrant recomputation.
        return None

    hidden_states = args[0] if args else kwargs['hidden_states']
    rotary = kwargs.get('rotary_emb')
    out = native

    # --- Branch 1: Contact Hand V3 (+ optional Hand Prior) ---
    # Ablation layer gate: inactive Qwen layers skip injection entirely (default: all active).
    h_exec = None if hand_execution is None else hand_execution.get()
    if h_exec is not None and not is_layer_active(qwen_layer):
        h_exec = None
    if h_exec is not None:
        if capture.prior_roi is not None:
            if len(capture.prior_projected) != 3:
                raise RuntimeError('Qwen attention processor did not call its native Q/K/V projections')
            delta_prior = prior_attention_delta(
                attention, h_exec.prior.blocks[prior_layer], hidden_states, capture.prior_roi,
                h_exec.prior_gain, capture.prior_projected, rotary, kwargs.get('key_valid'),
            )
            delta_prior = scale_residual(
                'hand_prior', delta_prior, hidden_states.index_select(1, capture.prior_roi),
                layer=qwen_layer, positions=capture.prior_roi,
            )
            if residual_write_enabled('hand_prior'):
                out = out.index_add(1, capture.prior_roi, delta_prior.to(out.dtype))

        if capture.hand_roi is not None:
            if capture.hand_query is None:
                raise RuntimeError('Qwen attention processor did not call its native query normalization')
            query = capture.hand_query.to(out.dtype)
            hand_rope = None
            if rotary is not None:
                from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen

                query = apply_rotary_emb_qwen(query[None], rotary[h_exec.roi_positions], use_real=False)[0]

                def hand_rope(keys):
                    return apply_rotary_emb_qwen(keys[None], rotary[h_exec.anchor_positions], use_real=False)[0]

            with torch.autocast(device_type=out.device.type, enabled=False):
                update, h_exec.state = h_exec.adapter.update_attention(
                    h_exec.state, h_exec.memory, hand_layer, h_exec.sigma,
                    hidden_states[0, h_exec.roi_positions].float(), query.float(), hand_rope,
                )
                lora = h_exec.adapter.native_lora
                if lora:
                    if capture.native_values is None:
                        raise RuntimeError('Native Qwen attention output projection was not observed')
                    support = h_exec.memory.support[:, h_exec.memory.roi].sum(0)[:, None]
                    update = update + lora[hand_layer](capture.native_values.float()) * support
                update = update * h_exec.strength
            update = scale_residual(
                'hand', update[None], hidden_states.index_select(1, h_exec.roi_positions),
                layer=qwen_layer, positions=h_exec.roi_positions,
            )
            if residual_write_enabled('hand'):
                out = out.index_add(1, h_exec.roi_positions, update.to(out.dtype))

    # --- Branch 2: Native FaceID Attention (parallel, reads same pre-RoPE norm_q Query, never sees Hand residual) ---
    f_exec = None if faceid_execution is None else faceid_execution.get()
    if f_exec is not None and not is_layer_active(qwen_layer):
        f_exec = None
    if f_exec is not None and capture.faceid_positions is not None:
        if capture.faceid_query is None:
            raise RuntimeError('Qwen attention processor did not call its native query normalization for FaceID')
        with torch.autocast(device_type=out.device.type, enabled=False):
            pre_attn_target = hidden_states.index_select(1, capture.faceid_positions).float()
            use_per_person_cap = (
                f_exec.cap_value is not None and f_exec.cap_mode == 'per_person_roi_rms'
            )
            extra_cap_kwargs = (
                {
                    'pre_attn_hidden': pre_attn_target,
                    'per_person_cap': f_exec.cap_value,
                    'cap_eps': f_exec.cap_eps,
                }
                if use_per_person_cap
                else {}
            )
            delta_id, meta = f_exec.adapter.forward_attention(
                capture.faceid_query,
                f_exec.memory,
                faceid_layer,
                f_exec.sigma,
                strength=f_exec.strength,
                **extra_cap_kwargs,
            )
            cap_info = None
            if use_per_person_cap:
                cap_info = {
                    'mode': 'per_person_roi_rms',
                    'reference_space': 'qwen_pre_attention_hidden',
                    'cap': f_exec.cap_value,
                    'scale': 1.0,
                }
            elif f_exec.cap_fn is not None and not meta.get('skipped', False):
                delta_id, cap_info = f_exec.cap_fn(delta_id, pre_attn_target, f_exec.memory.routing)

            diag = current_faceid_diagnostics()
            if diag is not None and not meta.get('skipped', False):
                s_val = float(torch.as_tensor(f_exec.strength).detach().float().mean().item())
                sigma_val = float(f_exec.sigma.detach().float().mean().item())
                diag.record_attention_step(
                    step=f_exec.step_index,
                    adapter_layer=int(faceid_layer),
                    qwen_layer=int(qwen_layer),
                    sigma=sigma_val,
                    effective_strength=s_val,
                    pre_attn_target_hidden=pre_attn_target,
                    attn_meta=meta,
                    cap_info=cap_info,
                )
        delta_id = scale_residual(
            'face', delta_id, pre_attn_target, layer=qwen_layer,
            positions=capture.faceid_positions,
        )
        if residual_write_enabled('face'):
            out = out.index_add(1, capture.faceid_positions, delta_id.to(out.dtype))

    return out


def attach_unified_attention_hooks(
    model,
    *,
    hand_adapter=None,
    hand_prior=None,
    faceid_adapter: NativeFaceIDAdapter | None = None,
    hand_execution: ContextVar | None = None,
    faceid_execution: ContextVar | None = None,
) -> dict:
    """Attach ONE unified set of hooks per active Qwen attention layer (zero duplicate hooks)."""
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21AttnProcessor,
        QwenImage21FlexAttnProcessor,
    )

    if getattr(model, '_unified_attention_hooks_installed', False):
        raise ValueError('Unified Native Attention Capture already installed on this Qwen transformer')

    hand_map = {} if hand_adapter is None else {layer: idx for idx, layer in enumerate(hand_adapter.config.layers)}
    faceid_map = {} if faceid_adapter is None else {layer: idx for idx, layer in enumerate(faceid_adapter.config.layers)}
    active_blocks = {}

    for layer, block in enumerate(model.transformer_blocks):
        h_idx = hand_map.get(layer)
        p_idx = layer if hand_prior is not None else None
        f_idx = faceid_map.get(layer)
        if h_idx is None and p_idx is None and f_idx is None:
            continue
        if type(block.attn.processor) not in (QwenImage21AttnProcessor, QwenImage21FlexAttnProcessor):
            raise ValueError('Unified Native Attention Capture requires a native Qwen attention processor')
        active_blocks[block] = (h_idx, p_idx, f_idx, layer)

    for block, (h_idx, p_idx, f_idx, qwen_layer) in active_blocks.items():
        attention = block.attn
        if h_idx is not None or f_idx is not None:
            attention.norm_q.register_forward_hook(_capture_unified_query)
        if h_idx is not None and hand_adapter is not None and hand_adapter.native_lora:
            attention.to_out[0].register_forward_pre_hook(_capture_unified_native_values)
        if p_idx is not None:
            for name, proj in (('query', attention.to_q), ('key', attention.to_k), ('value', attention.to_v)):
                proj.register_forward_hook(partial(_capture_unified_prior_projection, name=name))
        hook_kwargs = dict(
            hand_execution=hand_execution,
            faceid_execution=faceid_execution,
            hand_layer=h_idx,
            prior_layer=p_idx,
            faceid_layer=f_idx,
        )
        attention.register_forward_pre_hook(partial(_begin_unified_attention, **hook_kwargs))
        attention.register_forward_hook(
            partial(_end_unified_attention, qwen_layer=qwen_layer, **hook_kwargs),
            with_kwargs=True,
            always_call=True,
        )

    model._unified_attention_hooks_installed = True
    model._unified_attention_blocks = frozenset(active_blocks)
    return {
        'unified_attention_capture': True,
        'hand_layers': tuple(sorted(hand_map)),
        'faceid_layers': tuple(sorted(faceid_map)),
        'hooked_blocks': len(active_blocks),
    }


def _validate_faceid_backbone(model, adapter: NativeFaceIDAdapter):
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel

    if not isinstance(model, QwenImage21Transformer2DModel) or not isinstance(adapter, NativeFaceIDAdapter):
        raise TypeError('Native FaceID requires QwenImage21Transformer2DModel and NativeFaceIDAdapter')
    cfg = adapter.config
    if (
        not model.config.causal_condition
        or cfg.base_width != model.inner_dim
        or cfg.base_heads != model.config.num_attention_heads
        or cfg.layers[-1] >= len(model.transformer_blocks)
    ):
        raise ValueError('FaceIDConfig dimensions or injection layers disagree with Qwen backbone')


class _FaceIDTransformerMixin:
    def enable_gradient_checkpointing(self, gradient_checkpointing_func=None):
        super().enable_gradient_checkpointing(gradient_checkpointing_func)
        self._install_faceid_checkpoint_bridge()

    def _install_faceid_checkpoint_bridge(self):
        original = self._gradient_checkpointing_func
        if getattr(original, '_faceid_checkpoint_bridge', False):
            return
        faceid_exec_var = self._faceid_execution

        @wraps(original)
        def checkpoint_block(block, *args):
            parent = faceid_exec_var.get()
            if parent is None:
                return original(block, *args)

            def run_with_faceid(*block_args):
                handle = faceid_exec_var.set(parent)
                try:
                    return block(*block_args)
                finally:
                    faceid_exec_var.reset(handle)

            return original(run_with_faceid, *args)

        checkpoint_block._faceid_checkpoint_bridge = True
        self._gradient_checkpointing_func = checkpoint_block

    def forward(self, *args, **kwargs):
        binding = self._faceid_binding.get()
        if binding is None or binding.condition is None or not binding.strength:
            return super().forward(*args, **kwargs)
        if self._faceid_execution.get() is not None:
            raise RuntimeError('Reentrant Native FaceID forward is unsupported')
        bound = self._faceid_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        if values.get('kv_cache') is not None or values.get('kv_cache_mode') is not None:
            raise ValueError('Native FaceID requires use_kv_cache=False')
        sigma = values['timestep']
        if sigma.ndim != 1 or not torch.isfinite(sigma).all() or not ((sigma >= 0) & (sigma <= 1)).all():
            raise ValueError('Native FaceID requires normalized sigma [B] in [0, 1]')
        device = values['hidden_states'].device
        adapter = self.native_faceid_adapter
        memory = binding.memory
        with torch.autocast(device_type=device.type, enabled=False):
            if memory is None:
                memory = adapter.prepare(binding.condition.to(device))
        target_positions = _target_positions(self, values, memory.routing.token_hw)
        diag = current_faceid_diagnostics()
        if diag is not None:
            diag.record_condition(memory)
        if self.gradient_checkpointing and torch.is_grad_enabled():
            self._install_faceid_checkpoint_bridge()
        active = FaceIDExecution(adapter, memory, target_positions, sigma, binding.strength)
        handle = self._faceid_execution.set(active)
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._faceid_execution.reset(handle)


def install_faceid_adapter(model, adapter: NativeFaceIDAdapter):
    """Standalone installer for NativeFaceIDAdapter on a clean causal Qwen transformer."""
    _validate_faceid_backbone(model, adapter)
    if any(hasattr(model, attr) for attr in ('native_faceid_adapter', 'contact_hand_adapter', 'native_body', 'control_blocks')):
        raise ValueError('Install standalone FaceID once on a clean Qwen transformer')
    signature = inspect.signature(type(model).forward)
    flags = {id(p): p.requires_grad for p in adapter.parameters()}
    model.requires_grad_(False)
    model.add_module('native_faceid_adapter', adapter)
    for p in adapter.parameters():
        p.requires_grad_(flags[id(p)])
    model._faceid_signature = signature
    model._faceid_binding = ContextVar('faceid_binding_' + str(id(model)), default=None)
    model._faceid_execution = ContextVar('faceid_execution_' + str(id(model)), default=None)
    report = attach_unified_attention_hooks(model, faceid_adapter=adapter, faceid_execution=model._faceid_execution)
    model.__class__ = type('FaceIDControlled' + type(model).__name__, (_FaceIDTransformerMixin, type(model)), {})
    if model.gradient_checkpointing:
        model._install_faceid_checkpoint_bridge()
    return report


@contextmanager
def bind_faceid_condition(model, condition: FaceIDCondition | None, *, strength: float = 1.0):
    if not hasattr(model, '_faceid_binding') or model._faceid_binding.get() is not None:
        raise ValueError('Expected a clean installed Native FaceID binding')
    if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
        raise ValueError('FaceID strength must be finite and nonnegative')
    if condition is not None:
        if not isinstance(condition, FaceIDCondition):
            raise TypeError('Expected a FaceIDCondition')
        condition.validate()
    elif strength > 0:
        raise ValueError('Positive FaceID strength requires a FaceIDCondition')
    memory = None
    if condition is not None and strength > 0 and not torch.is_grad_enabled():
        adapter = model.native_faceid_adapter
        device = next(adapter.parameters()).device
        with torch.autocast(device_type=device.type, enabled=False):
            memory = adapter.prepare(condition.to(device))
    token = model._faceid_binding.set(FaceIDBinding(condition, float(strength), memory))
    try:
        yield model
    finally:
        model._faceid_binding.reset(token)
