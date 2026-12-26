"""CPU-only schedule contracts, independent of model weights and scoring services."""
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.nft_schedule import (
    old_decay,
    positions_from_generator,
    sample_positions,
    validate_schedule,
)


@pytest.mark.parametrize("times", [1, 4, 10, 39, 40])
def test_uniform_matches_original_indices_and_following_noise(times):
    seed = 0x1234554321
    before = torch.random.get_rng_state()
    original = torch.Generator().manual_seed(seed)
    expected = torch.randperm(40, generator=original)[:times].tolist()
    assert sample_positions(40, times, seed, "uniform") == expected
    stream = torch.Generator().manual_seed(seed)
    assert positions_from_generator(40, times, stream, "uniform") == expected
    assert torch.equal(torch.randn(9, generator=stream), torch.randn(9, generator=original))
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("times", [1, 4, 10, 39])
def test_stratified_covers_each_interior_stratum_once_and_shuffles(times):
    before = torch.random.get_rng_state()
    first = set()
    for seed in range(64):
        draws = sample_positions(40, times, seed, "stratified")
        assert draws == sample_positions(40, times, seed, "stratified")
        assert len(set(draws)) == len(draws) == times
        assert 1 <= min(draws) <= max(draws) <= 39
        for i, pos in enumerate(sorted(draws)):
            assert 1 + i * 39 // times <= pos < 1 + (i + 1) * 39 // times
        first.add(draws[0])
    assert len(first) > 1
    if times > 1:
        assert min(first) <= 39 // times and max(first) > (times - 1) * 39 // times
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("steps,times,mode", [
    (40, 40, "stratified"), (40, 41, "uniform"), (40, 4, "unknown"),
    (40, 0, "stratified"), (40, 1.5, "uniform"), (40, True, "uniform"),
    (False, 1, "uniform"), (0, 1, "stratified"), (1, 1, "stratified"),
])
def test_invalid_recipe_rejected_before_sampling(steps, times, mode):
    with pytest.raises(ValueError):
        validate_schedule(steps, times, mode, 1, "linear")
    with pytest.raises(ValueError):
        sample_positions(steps, times, 99, mode)


@pytest.mark.parametrize("seed", [-1, 2**64, True, 1.1])
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        sample_positions(40, 4, seed, "uniform")


def test_global_generator_cannot_be_used_as_the_private_stream():
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="private CPU"):
        positions_from_generator(40, 4, torch.default_generator, "stratified")
    assert torch.equal(before, torch.random.get_rng_state())


def test_old_schedule_delays_and_caps_use_accepted_step_numbers():
    assert [old_decay(i, 2, "verl") for i in range(1, 11)] == [None, 0.] * 5
    assert old_decay(75, 1, "verl") == 0.
    assert old_decay(76, 2, "verl") == .0075
    assert old_decay(77, 2, "verl") is None
    assert old_decay(100, 2, "verl") == pytest.approx(.1875)
    assert old_decay(200, 2, "verl") == pytest.approx(.9375)
    assert old_decay(209, 1, "verl") == .999
    for n in (1, 10, 75, 200, 500, 600):
        assert old_decay(n, 1, "linear") == min(.5, .001 * n)
        assert old_decay(n, 2, "linear") == (None if n % 2 else min(.5, .001 * n))


@pytest.mark.parametrize("interval,schedule", [(0, "linear"), (3, "verl"), (True, "linear"),
                                                (1., "verl"), (2, "delayed")])
def test_invalid_policy_rejected_even_when_update_would_skip(interval, schedule):
    with pytest.raises(ValueError):
        old_decay(1, interval, schedule)
    with pytest.raises(ValueError):
        validate_schedule(40, 4, "stratified", interval, schedule)


@pytest.mark.parametrize("n", [0, -1, True, 2.0])
def test_invalid_update_clock(n):
    with pytest.raises(ValueError):
        old_decay(n, 1, "linear")


def test_stage_multipliers_mean_normalize_over_shifted_and_linear_sigmas():
    from src.pose_control.qwen21_semantic_rl.nft_schedule import (
        noise_stage,
        stage_global_multiplier,
        stage_slot_multipliers,
    )

    assert (noise_stage(0.9), noise_stage(0.5), noise_stage(0.1)) == ("high", "mid", "low")
    # Non-uniform dynamic-shifted sigma schedule (like Qwen FlowMatchEulerDiscreteScheduler)
    u = torch.linspace(1.0, 0.0, 41)
    shifted = (3.0 * u / (1.0 + 2.0 * u)).tolist()
    interior = shifted[1:-1]
    slots = ("p1:face", "p1:left_hand", "p1_p2:interaction")
    for mode in ("uniform", "phase_credit", "mid_low_local"):
        slot_vals = torch.stack([stage_slot_multipliers(t, slots, mode, sigmas=shifted) for t in interior])
        global_vals = [stage_global_multiplier(t, mode, sigmas=shifted) for t in interior]
        torch.testing.assert_close(slot_vals.mean(0), torch.ones(3), rtol=1e-5, atol=1e-5)
        assert sum(global_vals) / len(global_vals) == pytest.approx(1.0, abs=1e-5)
    # In phase_credit, face gets higher multiplier at low noise than high noise; global is opposite.
    f_high = stage_slot_multipliers(0.85, ("p1:face",), "phase_credit", sigmas=shifted)[0].item()
    f_low = stage_slot_multipliers(0.15, ("p1:face",), "phase_credit", sigmas=shifted)[0].item()
    g_high = stage_global_multiplier(0.85, "phase_credit", sigmas=shifted)
    g_low = stage_global_multiplier(0.15, "phase_credit", sigmas=shifted)
    assert f_low > f_high and g_high > g_low
