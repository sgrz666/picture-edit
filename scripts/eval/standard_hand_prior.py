#!/usr/bin/env python3
"""Apply the pinned Hand Prior as constant standard Q/K/V/O LoRA hooks."""

import math


_PROJECTIONS = {"query": "to_q", "key": "to_k", "value": "to_v", "output": "to_out.0"}


def install_standard_hand_prior(model, prior, *, strength=1.):
    """Install ordinary all-token LoRA deltas; return removable hook handles."""
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Standard hand prior strength must be finite and nonnegative")
    if len(prior.blocks) != len(model.transformer_blocks):
        raise ValueError("Standard hand prior layer count does not match Qwen")
    if strength == 0:
        return []
    model._contact_hand_standard_prior_enabled = True
    handles = []
    for block, prior_block in zip(model.transformer_blocks, prior.blocks):
        for name, projection_name in _PROJECTIONS.items():
            projection = block.attn
            for part in projection_name.split("."):
                projection = getattr(projection, part)
            lora = prior_block[name].eval().requires_grad_(False)

            def apply(_module, inputs, output, *, lora=lora, strength=strength, model=model):
                if not getattr(model, "_contact_hand_standard_prior_enabled", True):
                    return output
                delta = lora(inputs[0]) * strength
                return output + delta.to(dtype=output.dtype)

            handles.append(projection.register_forward_hook(apply))
    return handles
