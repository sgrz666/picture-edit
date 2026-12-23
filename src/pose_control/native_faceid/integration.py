"""Standalone condition-only FaceID injection and shared binding contexts."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import inspect
import math

import torch

from ..contact_hand_adapter.integration import _target_positions
from .contracts import FaceIDCondition, PreparedFaceIDMemory
from .diagnostics import current_faceid_diagnostics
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


def attach_unified_attention_hooks(model, *, hand_adapter=None, hand_prior=None, faceid_adapter=None,
                                   hand_execution=None, faceid_execution=None):
    """Compatibility entry point, with condition-only output hooks."""
    from ..qwen21_full.native_v91.static_attention import attach_static_attention

    if hand_prior is not None or (hand_adapter is not None and hand_adapter.native_lora):
        raise ValueError('Static attention cannot use Qwen-dependent Hand Prior or native hand LoRA')
    return attach_static_attention(
        model, hand_adapter=hand_adapter, faceid_adapter=faceid_adapter,
        hand_execution=hand_execution, faceid_execution=faceid_execution,
    )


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
        active = FaceIDExecution(adapter, memory, target_positions, sigma, binding.strength,
                                 step_index=diag.next_step() if diag is not None else 0)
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
