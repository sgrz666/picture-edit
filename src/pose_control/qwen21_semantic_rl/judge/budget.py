"""Durable per-attempt token and peak-price accounting for live Judge calls."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from fractions import Fraction
import json
import math
from pathlib import Path
import sqlite3
from uuid import uuid4

from ..config import assert_no_secrets


_MICROS_PER_CNY = 1_000_000


class BudgetExceeded(RuntimeError):
    """The ledger cannot authorize a live request under its configured limits."""


def _positive_amount(value: float, name: str) -> Fraction:
    try:
        amount = Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"{name} must be positive and finite") from None
    if amount <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return amount


def _is_token_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _normalize_usage(usage: Mapping[str, int] | None) -> dict[str, int] | None:
    if not isinstance(usage, Mapping):
        return None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if not _is_token_count(prompt) or not _is_token_count(completion):
        return None
    total = usage.get("total_tokens", prompt + completion)
    if not _is_token_count(total):
        return None

    # Conflicting or malformed cache counts cannot justify a discounted rate.
    hit_counts = [usage[key] for key in ("prompt_cache_hit_tokens", "cached_prompt_tokens") if key in usage]
    cached = 0
    if hit_counts and all(_is_token_count(hit) and hit == hit_counts[0] for hit in hit_counts):
        hit = hit_counts[0]
        missed = usage.get("prompt_cache_miss_tokens", prompt - hit)
        if _is_token_count(missed) and hit + missed == prompt:
            cached = hit
    return {
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "completion_tokens": completion,
        "total_tokens": max(total, prompt + completion),
    }


class BudgetLedger:
    """Use the same SQLite file for every worker sharing a Judge budget.

    Reserve before each HTTP attempt, including retries. Pending attempts and
    attempts with unknown usage retain their full reservation across restarts.
    The default peak rates in CNY per million tokens are from
    https://api-docs.deepseek.com/zh-cn/quick_start/pricing/.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        max_total_tokens: int,
        max_cost_cny: float,
        input_cny_per_million: float = 2.0,
        cached_input_cny_per_million: float = 0.04,
        output_cny_per_million: float = 8.0,
    ):
        if not _is_token_count(max_total_tokens) or max_total_tokens == 0:
            raise ValueError("max_total_tokens must be a positive integer")
        if str(path) == ":memory:":
            raise ValueError("Judge budget requires a durable SQLite path")
        self._max_total_tokens = max_total_tokens
        self._max_cost_cny = _positive_amount(max_cost_cny, "max_cost_cny")
        self._max_cost_micros = math.floor(self._max_cost_cny * _MICROS_PER_CNY)
        self._input_rate = _positive_amount(input_cny_per_million, "input_cny_per_million")
        self._cached_rate = _positive_amount(cached_input_cny_per_million, "cached_input_cny_per_million")
        self._output_rate = _positive_amount(output_cny_per_million, "output_cny_per_million")
        self._peak_input_rate = max(self._input_rate, self._cached_rate)
        self._limits = json.dumps([
            max_total_tokens, str(self._max_cost_cny), str(self._input_rate),
            str(self._cached_rate), str(self._output_rate),
        ])
        self._path = Path(path).expanduser().resolve()
        self._path.parent.mkdir(parents=True, exist_ok=True)

        # Decimal integer strings keep accounting exact even if the provider
        # reports usage larger than SQLite's 64-bit integer range.
        with self._transaction() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS budget (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    limits TEXT NOT NULL,
                    total_tokens TEXT NOT NULL DEFAULT '0',
                    cost_micros TEXT NOT NULL DEFAULT '0',
                    held_tokens TEXT NOT NULL DEFAULT '0',
                    held_cost_micros TEXT NOT NULL DEFAULT '0',
                    overshoot_count INTEGER NOT NULL DEFAULT 0
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS attempts (
                    reservation_id TEXT PRIMARY KEY,
                    cache_key TEXT NOT NULL,
                    max_prompt_tokens TEXT NOT NULL,
                    max_completion_tokens TEXT NOT NULL,
                    reserved_cost_micros TEXT NOT NULL,
                    total_tokens TEXT NOT NULL,
                    cost_micros TEXT NOT NULL,
                    accounting TEXT NOT NULL DEFAULT 'pending',
                    status TEXT,
                    elapsed_s REAL,
                    usage_json TEXT,
                    overshot INTEGER NOT NULL DEFAULT 0,
                    reserved_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    finished_utc TEXT
                )
            """)
            db.execute("INSERT OR IGNORE INTO budget (singleton, limits) VALUES (1, ?)", (self._limits,))
            self._budget_row(db)

    @contextmanager
    def _transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._path, timeout=30.0, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous = FULL")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def _budget_row(self, db: sqlite3.Connection) -> sqlite3.Row:
        row = db.execute("SELECT * FROM budget WHERE singleton = 1").fetchone()
        if row is None or row["limits"] != self._limits:
            raise ValueError("Judge budget caps and pricing must match the existing ledger")
        return row

    @staticmethod
    def _change_budget(
        db: sqlite3.Connection,
        budget: sqlite3.Row,
        *,
        tokens: int,
        cost_micros: int,
        held_tokens: int,
        held_cost_micros: int,
        overshot: bool = False,
    ) -> None:
        db.execute("""
            UPDATE budget SET total_tokens = ?, cost_micros = ?, held_tokens = ?,
                held_cost_micros = ?, overshoot_count = ? WHERE singleton = 1
        """, (
            str(int(budget["total_tokens"]) + tokens),
            str(int(budget["cost_micros"]) + cost_micros),
            str(int(budget["held_tokens"]) + held_tokens),
            str(int(budget["held_cost_micros"]) + held_cost_micros),
            budget["overshoot_count"] + overshot,
        ))

    def reserve(self, *, cache_key: str, max_prompt_tokens: int, max_completion_tokens: int) -> str:
        """Commit a worst-case reservation before returning a new attempt ID."""
        if not isinstance(cache_key, str) or not cache_key:
            raise ValueError("cache_key must be a nonempty string")
        assert_no_secrets(cache_key, context="Judge budget cache key")
        if not all(_is_token_count(count) and count > 0 for count in (max_prompt_tokens, max_completion_tokens)):
            raise ValueError("reservation token limits must be positive integers")

        tokens = max_prompt_tokens + max_completion_tokens
        # With rates in CNY per million tokens the product is in micro-CNY.
        cost = math.ceil(self._peak_input_rate * max_prompt_tokens + self._output_rate * max_completion_tokens)
        reservation_id = uuid4().hex
        with self._transaction() as db:
            budget = self._budget_row(db)
            if budget["overshoot_count"]:
                raise BudgetExceeded("Judge budget halted after a provider usage overshoot")
            if int(budget["total_tokens"]) + tokens > self._max_total_tokens:
                raise BudgetExceeded("Judge request would exceed the ledger token cap")
            if int(budget["cost_micros"]) + cost > self._max_cost_micros:
                raise BudgetExceeded("Judge request would exceed the ledger CNY cap")

            db.execute("""
                INSERT INTO attempts (
                    reservation_id, cache_key, max_prompt_tokens, max_completion_tokens,
                    reserved_cost_micros, total_tokens, cost_micros
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (reservation_id, cache_key, str(max_prompt_tokens), str(max_completion_tokens),
                  str(cost), str(tokens), str(cost)))
            self._change_budget(db, budget, tokens=tokens, cost_micros=cost, held_tokens=tokens, held_cost_micros=cost)
        return reservation_id

    def _reported_cost(self, usage: Mapping[str, int]) -> int:
        prompt = usage["prompt_tokens"]
        cached = usage["cached_prompt_tokens"]
        completion = usage["completion_tokens"]
        unclassified = usage["total_tokens"] - prompt - completion
        return math.ceil((prompt - cached) * self._peak_input_rate + cached * self._cached_rate
                         + completion * self._output_rate
                         + unclassified * max(self._peak_input_rate, self._output_rate))

    def finish(
        self,
        reservation_id: str,
        *,
        usage: Mapping[str, int] | None,
        status: str,
        elapsed_s: float,
        may_have_billed: bool = True,
    ) -> dict:
        """Settle reported usage or retain the hold when billing is ambiguous."""
        if not isinstance(status, str) or not status:
            raise ValueError("status must be a nonempty string")
        assert_no_secrets(status, context="Judge budget status")
        if not isinstance(elapsed_s, (int, float)) or not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("elapsed_s must be finite and nonnegative")
        if type(may_have_billed) is not bool:
            raise ValueError("may_have_billed must be a boolean")

        reported = _normalize_usage(usage)
        usage_json = json.dumps(reported) if reported is not None else None
        accounting = "unknown"
        if reported is not None:
            accounting = "reported"
        elif usage is None and not may_have_billed:
            accounting = "no_charge"

        with self._transaction() as db:
            budget = self._budget_row(db)
            attempt = db.execute("SELECT * FROM attempts WHERE reservation_id = ?", (reservation_id,)).fetchone()
            if attempt is None:
                raise KeyError(reservation_id)
            if attempt["accounting"] != "pending":
                if attempt["accounting"] != accounting or attempt["usage_json"] != usage_json:
                    raise ValueError("Judge budget reservation is already settled differently")
            else:
                held_tokens = int(attempt["total_tokens"])
                held_cost = int(attempt["cost_micros"])
                tokens = held_tokens
                cost = held_cost
                overshot = False
                if reported is not None:
                    tokens = reported["total_tokens"]
                    cost = self._reported_cost(reported)
                    overshot = (
                        reported["prompt_tokens"] > int(attempt["max_prompt_tokens"])
                        or reported["completion_tokens"] > int(attempt["max_completion_tokens"])
                        or tokens > held_tokens
                        or cost > held_cost
                    )
                elif accounting == "no_charge":
                    tokens = cost = 0

                if accounting != "unknown":
                    self._change_budget(
                        db, budget, tokens=tokens - held_tokens, cost_micros=cost - held_cost,
                        held_tokens=-held_tokens, held_cost_micros=-held_cost, overshot=overshot,
                    )
                db.execute("""
                    UPDATE attempts SET accounting = ?, status = ?, elapsed_s = ?, usage_json = ?,
                        total_tokens = ?, cost_micros = ?, overshot = ?, finished_utc = CURRENT_TIMESTAMP
                    WHERE reservation_id = ?
                """, (accounting, status, elapsed_s, usage_json, str(tokens), str(cost), overshot, reservation_id))
                attempt = db.execute("SELECT * FROM attempts WHERE reservation_id = ?", (reservation_id,)).fetchone()

        # Persist the overrun and close the transaction before signaling the caller.
        if attempt["overshot"]:
            raise BudgetExceeded("Judge provider usage exceeded its reservation and halted the ledger")
        return {
            "reservation_id": reservation_id,
            "cache_key": attempt["cache_key"],
            "accounting": attempt["accounting"],
            "status": attempt["status"],
            "elapsed_s": attempt["elapsed_s"],
            "usage": reported,
            "total_tokens": int(attempt["total_tokens"]),
            "cost_cny_upper_bound": int(attempt["cost_micros"]) / _MICROS_PER_CNY,
        }

    def summary(self) -> dict:
        """Report committed usage plus pending and unknown billing holds."""
        with self._transaction(write=False) as db:
            budget = self._budget_row(db)
            counts = dict(db.execute("SELECT accounting, COUNT(*) FROM attempts GROUP BY accounting"))

        return {
            "max_total_tokens": self._max_total_tokens,
            "max_cost_cny": float(self._max_cost_cny),
            "total_tokens": int(budget["total_tokens"]),
            "cost_cny_upper_bound": int(budget["cost_micros"]) / _MICROS_PER_CNY,
            "held_tokens": int(budget["held_tokens"]),
            "held_cost_cny_upper_bound": int(budget["held_cost_micros"]) / _MICROS_PER_CNY,
            "request_count": sum(counts.values()),
            "pending_count": counts.get("pending", 0),
            "unknown_usage_count": counts.get("unknown", 0),
            "reported_count": counts.get("reported", 0),
            "no_charge_count": counts.get("no_charge", 0),
            "overshoot_count": budget["overshoot_count"],
        }
