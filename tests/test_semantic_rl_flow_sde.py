"""Unit tests for token-level Flow-SDE parity with native_rl.objective.transition."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_full.native_rl.objective import transition as native_transition
from src.pose_control.qwen21_semantic_rl.flow_sde import token_replay_parity_error, transition_tokens


def test_transition_tokens_matches_native_mean():
    torch.manual_seed(0)
    state = torch.randn(2, 64, 64, dtype=torch.bfloat16)
    velocity = torch.randn(2, 64, 64, dtype=torch.bfloat16)
    gen_a = torch.Generator().manual_seed(123)
    gen_b = torch.Generator().manual_seed(123)

    act_tok, lp_tok, mean_tok, var_tok = transition_tokens(
        state, velocity, 0.8, 0.7, noise_level=0.7, generator=gen_a
    )
    act_nat, lp_nat, mean_nat, var_nat = native_transition(
        state, velocity, 0.8, 0.7, noise_level=0.7, generator=gen_b
    )

    assert lp_tok.shape == (2, 64)
    assert torch.equal(act_tok, act_nat)
    assert torch.allclose(mean_tok, mean_nat, atol=1e-6)
    assert var_tok == pytest.approx(var_nat, rel=1e-7)
    assert torch.allclose(lp_tok.mean(dim=1), lp_nat, atol=1e-6)


def test_transition_tokens_replay_parity():
    state = torch.randn(1, 1024, 64, dtype=torch.bfloat16)
    velocity = torch.randn(1, 1024, 64, dtype=torch.bfloat16)
    gen = torch.Generator().manual_seed(77)
    action, old_lp, _, _ = transition_tokens(state, velocity, 0.9, 0.8, noise_level=0.7, generator=gen)
    _, new_lp, _, _ = transition_tokens(state, velocity, 0.9, 0.8, noise_level=0.7, action=action)
    assert token_replay_parity_error(new_lp, old_lp) == pytest.approx(0.0, abs=1e-6)


def test_transition_tokens_rejects_endpoint_ode_sigmas():
    state = torch.randn(1, 16, 64)
    vel = torch.randn(1, 16, 64)
    with pytest.raises(ValueError):
        transition_tokens(state, vel, 1.0, 0.9)
    with pytest.raises(ValueError):
        transition_tokens(state, vel, 0.5, 0.5)
    with pytest.raises(ValueError):
        transition_tokens(state, vel, 0.5, 0.4, noise_level=0.0)
