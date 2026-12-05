"""One Qwen installation for Native block residuals and Contact Hand V3 attention."""

from contextlib import contextmanager
from functools import partial
import math

from ...contact_hand_adapter.conditions import HandCondition
from ...contact_hand_adapter.integration import (
    _TransformerIntegration, _attach_hand_adapter, _checkpoint_hand_block, _hand_installation_blocks,
    bind_hand_condition,
)
from ..native_v5.contracts import NativeControlOptionsV5
from ..native_v62.integration import TransformerMixin, _attach_native_control, _validate_native_installation, bind_native_full_v62
from ..native_v62.prepared import PreparedNativeFullControlV62
from .runtime import ARCHITECTURE, NativeFullRuntimeV8


class NativeV8TransformerMixin(TransformerMixin, _TransformerIntegration):
    def _install_hand_checkpoint_bridge(self):
        self._install_native_checkpoint_bridge()

    def _native_checkpoint_block(self, checkpoint, block, execution, *args):
        run_native = partial(block, native_v62_execution=execution)
        return _checkpoint_hand_block(checkpoint, self._contact_hand_execution, self._contact_hand_blocks,
                                      block, run_native, *args)


def install_native_full_v8(model, runtime, *, hand_prior=None):
    if not isinstance(runtime, NativeFullRuntimeV8):
        raise ValueError('Native V8 runtime required')
    _validate_native_installation(model, runtime)
    adapter = runtime.contact_hand_adapter
    blocks = _hand_installation_blocks(model, adapter, hand_prior)
    report = _attach_native_control(model, runtime, NativeV8TransformerMixin)
    _attach_hand_adapter(model, adapter, hand_prior, blocks, model._native_v62_signature)
    return {**report, 'architecture': ARCHITECTURE, 'contact_hand_layers': adapter.config.layers,
            'contact_hand_injection': 'qwen_attention', 'native_detail_regions': ('face',)}


@contextmanager
def bind_native_full_v8(model, control, hand_condition=None, *, options=None, hand_strength=1.,
                        source_hashes=None, prior_strength=0., support_mask=None, **native_binding):
    if not isinstance(model, NativeV8TransformerMixin) or not isinstance(control, PreparedNativeFullControlV62):
        raise ValueError('Installed V8 model and prepared Native control required')
    options = options or NativeControlOptionsV5(hand=False)
    if options.hand:
        raise ValueError('V8 requires hand=False for Native block controls')
    for strength in (hand_strength, prior_strength):
        if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
            raise ValueError('V8 hand strengths must be finite and nonnegative')
    if hand_condition is not None:
        if not isinstance(hand_condition, HandCondition):
            raise TypeError('Expected a Contact Hand condition')
        hand_condition.validate()
        if (control.pose.canvas_ids != (hand_condition.canvas.fingerprint(),)
                or control.pose.target_token_hw != hand_condition.canvas.token_hw):
            raise ValueError('V8 hand and Native controls must share the exact target Canvas')
        people = tuple(pid if active else None for pid, active in
                       zip(control.routing.person_ids[0], control.pose.person_valid[0].tolist()))
        if hand_condition.person_ids != people:
            raise ValueError('V8 hand and Native controls must have the same A/B person order')
    elif hand_strength or prior_strength:
        raise ValueError('Positive hand strength requires a Contact Hand condition')
    with bind_native_full_v62(model, control, options=options, **native_binding):
        with bind_hand_condition(model, hand_condition, strength=hand_strength,
                                 source_hashes=source_hashes, prior_strength=prior_strength, support_mask=support_mask):
            yield model
