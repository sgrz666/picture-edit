"""Exercise the persisted Judge budget without making API requests."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest


@pytest.fixture
def budget_api():
    from src.pose_control.qwen21_semantic_rl.judge.budget import BudgetExceeded, BudgetLedger

    return BudgetLedger, BudgetExceeded


@pytest.mark.parametrize(
    ("max_total_tokens", "max_cost_cny"),
    [(20, 1.0), (100, 0.0001)],
    ids=["token-cap", "currency-cap"],
)
def test_concurrent_reservations_cannot_pass_either_cap(
    tmp_path, budget_api, max_total_tokens, max_cost_cny
):
    ledger_class, exceeded = budget_api
    db = tmp_path / "budget.sqlite3"
    gate = Barrier(6)

    def reserve():
        gate.wait(timeout=10)
        ledger = ledger_class(db, max_total_tokens=max_total_tokens, max_cost_cny=max_cost_cny)
        try:
            return ledger.reserve(cache_key="same-cache-key", max_prompt_tokens=10, max_completion_tokens=10)
        except exceeded:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(lambda _: reserve(), range(6)))

    ledger = ledger_class(db, max_total_tokens=max_total_tokens, max_cost_cny=max_cost_cny)
    summary = ledger.summary()
    assert sum(reservation is not None for reservation in ids) == 1
    assert summary["request_count"] == summary["pending_count"] == 1
    assert summary["total_tokens"] == summary["held_tokens"] == 20
    assert summary["cost_cny_upper_bound"] == summary["held_cost_cny_upper_bound"] == 0.0001


def test_timeout_and_unfinished_retry_survive_reopen(tmp_path, budget_api):
    ledger_class, exceeded = budget_api
    db = tmp_path / "budget.sqlite3"
    ledger = ledger_class(db, max_total_tokens=50, max_cost_cny=1.0)
    attempt = {"cache_key": "same-cache-key", "max_prompt_tokens": 20, "max_completion_tokens": 5}
    first = ledger.reserve(**attempt)
    result = ledger.finish(first, usage=None, status="timeout", elapsed_s=0.5)
    assert result["usage"] is None
    assert result["status"] == "timeout"
    assert result["elapsed_s"] == 0.5
    assert result["accounting"] == "unknown"
    assert result["total_tokens"] == 25

    restarted = ledger_class(db, max_total_tokens=50, max_cost_cny=1.0)
    second = restarted.reserve(**attempt)
    assert second != first
    assert restarted.summary()["held_tokens"] == 50
    assert restarted.summary()["unknown_usage_count"] == 1
    assert restarted.summary()["pending_count"] == 1
    with pytest.raises(exceeded):
        ledger.reserve(**attempt)


def test_reported_cache_hits_settle_at_peak_price(tmp_path, budget_api):
    ledger_class, _ = budget_api
    ledger = ledger_class(tmp_path / "budget.sqlite3", max_total_tokens=5_000, max_cost_cny=1.0)
    reservation = ledger.reserve(cache_key="digest", max_prompt_tokens=1_000, max_completion_tokens=100)
    result = ledger.finish(
        reservation,
        usage={"prompt_tokens": 1_000, "completion_tokens": 20, "total_tokens": 1_020,
               "prompt_cache_hit_tokens": 800, "prompt_cache_miss_tokens": 200},
        status="schema_invalid",
        elapsed_s=1.7,
    )

    assert result["usage"]["cached_prompt_tokens"] == 800
    assert result["status"] == "schema_invalid"
    assert result["total_tokens"] == 1_020
    assert result["cost_cny_upper_bound"] == 0.000592
    assert ledger.summary()["held_tokens"] == 0
    assert ledger.summary()["cost_cny_upper_bound"] == 0.000592


def test_malformed_cache_metadata_does_not_discount_or_enter_ledger(tmp_path, budget_api):
    ledger_class, _ = budget_api
    db = tmp_path / "budget.sqlite3"
    ledger = ledger_class(db, max_total_tokens=100, max_cost_cny=1.0)
    reservation = ledger.reserve(cache_key="digest", max_prompt_tokens=10, max_completion_tokens=10)
    result = ledger.finish(
        reservation,
        usage={"prompt_tokens": 2, "completion_tokens": 1, "prompt_cache_hit_tokens": 1,
               "prompt_cache_miss_tokens": True, "unrelated": "sk-fake-not-a-real-credential"},
        status="success",
        elapsed_s=0.5,
    )

    assert result["usage"]["cached_prompt_tokens"] == 0
    assert result["cost_cny_upper_bound"] == 0.000012
    assert b"sk-fake-not-a-real-credential" not in db.read_bytes()


def test_confirmed_no_charge_releases_reservation_once(tmp_path, budget_api):
    ledger_class, _ = budget_api
    ledger = ledger_class(tmp_path / "budget.sqlite3", max_total_tokens=20, max_cost_cny=0.0001)
    attempt = {"cache_key": "digest", "max_prompt_tokens": 10, "max_completion_tokens": 10}
    first = ledger.reserve(**attempt)
    settlement = {"usage": None, "status": "rejected", "elapsed_s": 0.1, "may_have_billed": False}
    result = ledger.finish(first, **settlement)
    assert result["accounting"] == "no_charge"
    assert result["total_tokens"] == result["cost_cny_upper_bound"] == 0

    ledger.reserve(**attempt)
    assert ledger.finish(first, **settlement) == result
    assert ledger.summary()["total_tokens"] == 20
    assert ledger.summary()["request_count"] == 2


def test_malformed_usage_keeps_full_hold(tmp_path, budget_api):
    ledger_class, _ = budget_api
    ledger = ledger_class(tmp_path / "budget.sqlite3", max_total_tokens=20, max_cost_cny=0.0001)
    reservation = ledger.reserve(cache_key="digest", max_prompt_tokens=10, max_completion_tokens=10)
    result = ledger.finish(reservation, usage={"prompt_tokens": 5}, status="invalid_usage", elapsed_s=0.2)

    assert result["usage"] is None
    assert result["accounting"] == "unknown"
    assert ledger.summary()["held_tokens"] == 20


def test_reopen_rejects_changed_caps_or_pricing(tmp_path, budget_api):
    ledger_class, _ = budget_api
    db = tmp_path / "budget.sqlite3"
    settings = {"max_total_tokens": 20, "max_cost_cny": 0.0001}
    ledger = ledger_class(db, **settings)
    ledger.reserve(cache_key="digest", max_prompt_tokens=10, max_completion_tokens=10)

    with pytest.raises(ValueError, match="caps and pricing"):
        ledger_class(db, **{**settings, "max_total_tokens": 40})
    with pytest.raises(ValueError, match="caps and pricing"):
        ledger_class(db, **settings, output_cny_per_million=4.0)
    assert ledger_class(db, **settings).summary()["held_tokens"] == 20


def test_reported_usage_overshoot_persists_and_halts_reopen(tmp_path, budget_api):
    ledger_class, exceeded = budget_api
    db = tmp_path / "budget.sqlite3"
    settings = {"max_total_tokens": 100, "max_cost_cny": 1.0}
    ledger = ledger_class(db, **settings)
    attempt = {"cache_key": "digest", "max_prompt_tokens": 10, "max_completion_tokens": 10}
    reservation = ledger.reserve(**attempt)
    with pytest.raises(exceeded, match="exceeded its reservation"):
        ledger.finish(
            reservation,
            usage={"prompt_tokens": 13, "completion_tokens": 1, "total_tokens": 14},
            status="success",
            elapsed_s=0.2,
        )

    restarted = ledger_class(db, **settings)
    summary = restarted.summary()
    assert summary["overshoot_count"] == 1
    assert summary["total_tokens"] == 14
    assert summary["cost_cny_upper_bound"] == 0.000034
    assert summary["held_tokens"] == 0
    with pytest.raises(exceeded):
        restarted.reserve(**attempt)


def test_fractional_micro_yuan_rounds_up_for_each_request(tmp_path, budget_api):
    ledger_class, exceeded = budget_api
    ledger = ledger_class(
        tmp_path / "budget.sqlite3", max_total_tokens=100, max_cost_cny=0.0000019,
        input_cny_per_million=0.04, cached_input_cny_per_million=0.01, output_cny_per_million=0.04,
    )
    attempt = {"cache_key": "digest", "max_prompt_tokens": 1, "max_completion_tokens": 1}
    ledger.reserve(**attempt)
    assert ledger.summary()["cost_cny_upper_bound"] == 0.000001
    with pytest.raises(exceeded):
        ledger.reserve(**attempt)


@pytest.mark.parametrize("invalid_value", [0.0, -1.0, float("inf"), float("nan"), True])
def test_invalid_limits_and_prices_are_rejected(tmp_path, budget_api, invalid_value):
    ledger_class, _ = budget_api
    db = tmp_path / "budget.sqlite3"
    with pytest.raises(ValueError):
        ledger_class(db, max_total_tokens=20, max_cost_cny=invalid_value)
    with pytest.raises(ValueError):
        ledger_class(db, max_total_tokens=20, max_cost_cny=1.0, cached_input_cny_per_million=invalid_value)
