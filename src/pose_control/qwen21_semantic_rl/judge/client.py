"""Concurrent schema-validated Judge requests, metering, and content-addressed caching."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import Event, Lock
import time
from typing import Callable, Sequence

from ..config import JudgeConfigSpec, _KEY_PATTERN, assert_no_secrets, sha256_bytes, sha256_json
from .auth import Crop, ImageAsset, ImageRejected, prepare_images
from .backends import BackendError, JudgeBackend, make_backend
from .budget import BudgetExceeded, BudgetLedger
from .prompts import PROMPT_VERSION


@dataclass(frozen=True)
class JudgeResult:
    status: str
    data: dict | None
    error: str | None
    rubric_sha: str | None
    cache_key: str | None = None
    cache_hit: bool = False
    latency_s: float = 0.0
    attempts: int = 0
    usage: dict | None = None
    cost_cny_upper_bound: float | None = None

    def record(self) -> dict:
        data = asdict(self)
        assert_no_secrets(data, context="judge result")
        return data


class _TokenBucket:
    def __init__(self, rpm: int, concurrency: int):
        self.rate = rpm / 60.0
        self.capacity = float(min(rpm, concurrency))
        self.available = self.capacity
        self.updated = time.monotonic()
        self.lock = Lock()

    def take(self):
        while True:
            with self.lock:
                now = time.monotonic()
                self.available = min(self.capacity, self.available + (now - self.updated) * self.rate)
                self.updated = now
                if self.available >= 1:
                    self.available -= 1
                    return
                wait_s = (1 - self.available) / self.rate
            time.sleep(wait_s)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Invalid non-finite JSON constant: {value}")


class JudgeClient:
    def __init__(
        self,
        cfg: JudgeConfigSpec,
        backend: JudgeBackend | None = None,
        *,
        ledger: BudgetLedger | None = None,
    ):
        if min(cfg.concurrency, cfg.rpm, cfg.max_tokens) <= 0 or min(cfg.max_retries, cfg.schema_retries) < 0:
            raise ValueError("Invalid judge concurrency, rate limit, or retry count")
        self.cfg = cfg
        self.backend = backend if backend is not None else make_backend(cfg)
        self.cache_root = Path(cfg.cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_root / "responses.sqlite3"
        with closing(self._cache_connection()) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.ledger = ledger
        if self.backend.paid and ledger is None:
            default_rates = (2.0, 0.04, 8.0) if cfg.backend == "deepseek" else (None, None, None)
            overrides = (cfg.input_cny_per_million, cfg.cached_input_cny_per_million, cfg.output_cny_per_million)
            rates = tuple(rate if value is None else value for rate, value in zip(default_rates, overrides))
            if any(rate is None for rate in rates):
                raise ValueError("Paid compatible backends require all three CNY token prices")
            self.ledger = BudgetLedger(
                self.cache_root / "budget.sqlite3",
                max_total_tokens=cfg.budget.max_total_tokens,
                max_cost_cny=cfg.budget.max_cost_cny,
                input_cny_per_million=rates[0],
                cached_input_cny_per_million=rates[1],
                output_cny_per_million=rates[2],
            )
        self._rate_limit = _TokenBucket(cfg.rpm, cfg.concurrency)
        self._latches = tuple(Lock() for _ in range(64))
        self._budget_stopped = Event()
        self._provider_balance_exhausted = Event()
        self.receipt_root = None if cfg.receipt_root is None else Path(cfg.receipt_root)

    def _cache_connection(self):
        return sqlite3.connect(self.cache_path, timeout=20)

    def _cached(self, key):
        with closing(self._cache_connection()) as conn:
            row = conn.execute("SELECT result FROM responses WHERE key = ?", (key,)).fetchone()
        if row is not None:
            cached = json.loads(row[0])
            assert_no_secrets(cached, context="cached judge result")
            return JudgeResult(**{
                **cached, "cache_hit": True, "attempts": 0, "usage": None, "cost_cny_upper_bound": None,
            })
        return None

    def evaluate_many(self, jobs: Sequence[Callable[[], JudgeResult]]) -> list[JudgeResult]:
        """Run independent requests concurrently and preserve the input order."""
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as executor:
            return list(executor.map(lambda job: job(), jobs))

    def evaluate(
        self,
        prompt: str,
        images: Sequence[ImageAsset | Crop],
        *,
        schema_name: str,
        schema: dict,
        validator: Callable[[dict], None],
        rubric_sha: str | None = None,
        mode: int = 0,
        repeat_index: int = 0,
        score_logprobs: bool = False,
        prompt_version: str = PROMPT_VERSION,
    ) -> JudgeResult:
        if type(repeat_index) is not int or repeat_index < 0:
            raise ValueError("repeat_index must be a nonnegative integer")
        started = time.perf_counter()
        try:
            prepared = prepare_images(images, allowed_classes=self.cfg.allowed_upload_classes, external=self.backend.paid or getattr(self.backend, "external", False))
        except ImageRejected as exc:
            return JudgeResult("invalid", None, str(exc), rubric_sha)
        signature = {
            "schema": schema,
            "schema_name": schema_name,
            "backend": self.cfg.backend,
            "base_url": self.cfg.base_url,
            "model": self.backend.model,
            "revision": self.backend.revision,
            "prompt": prompt,
            "prompt_version": prompt_version,
            "rubric_sha": rubric_sha,
            "mode": mode,
            "repeat_index": repeat_index,
            "score_logprobs": score_logprobs,
            "temperature": self.cfg.temperature,
            "logprobs": self.cfg.logprobs,
            "top_logprobs": self.cfg.top_logprobs,
            "reasoning_effort": self.cfg.reasoning_effort,
            "response_tokens": self.cfg.max_tokens,
            "use_json_schema": self.cfg.use_json_schema,
            "images": [(p.label, p.asset_sha256, p.sha256) for p in prepared],
        }
        key = sha256_json(signature)
        with self._latches[int(key[:2], 16) % len(self._latches)]:
            cached = self._cached(key)
            if cached is not None:
                return cached
            call_images = tuple((p.label, p.png) for p in prepared)
            return self._request(
                prompt, call_images, schema_name, schema, validator, score_logprobs, rubric_sha, key, started,
                mode=mode, repeat_index=repeat_index, prompt_version=prompt_version,
            )

    def _write_receipt(self, key, *, attempt, prompt, images, name, raw, error, rubric_sha, mode, repeat_index,
                       prompt_version) -> None:
        """Archive one paid HTTP exchange under its cache key; requests are identified by image SHA only."""
        if self.receipt_root is None or raw is None:
            return
        record = {
            "schema": "semantic_judge_receipt_v1", "cache_key": key, "attempt": attempt,
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "request": {
                "backend": self.cfg.backend, "base_url": self.cfg.base_url, "model": self.backend.model,
                "revision": self.backend.revision, "schema_name": name, "mode": mode, "repeat_index": repeat_index,
                "rubric_sha": rubric_sha, "prompt_version": prompt_version, "prompt": prompt,
                "temperature": self.cfg.temperature, "max_tokens": self.cfg.max_tokens,
                "logprobs": self.cfg.logprobs, "top_logprobs": self.cfg.top_logprobs,
                "reasoning_effort": self.cfg.reasoning_effort,
                "images": [{"label": label, "sha256": sha256_bytes(png)} for label, png in images],
            },
            "error": error, "response": raw,
        }
        try:
            assert_no_secrets(record, context="judge receipt")
        except ValueError:
            # A provider error body can echo a credential; keep the receipt with that text redacted.
            record["response"] = {**raw, "text": _KEY_PATTERN.sub("sk-REDACTED", raw["text"])}
            record["error"] = error or "redacted_secret_in_response"
            assert_no_secrets(record, context="judge receipt")
        path = self.receipt_root / key[:2] / f"{key}-a{attempt:02d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")

    def _request(self, prompt, images, name, schema, validator, score_logprobs, rubric_sha, key, started, *,
                 mode, repeat_index, prompt_version):
        transport_retries, schema_retries, attempts = 0, 0, 0
        usage_total: dict[str, int] = {}
        cost = 0.0
        # UTF-8 byte counts bound text tokens. DeepSeek documents at most 1024 tokens/image.
        input_cap = len(prompt.encode("utf-8")) + len(json.dumps(schema).encode("utf-8"))
        input_cap += sum(1024 + len(label.encode("utf-8")) for label, _ in images) + 1024
        result = None
        while result is None:
            error, retry_kind, data = None, None, None
            if self._provider_balance_exhausted.is_set():
                return JudgeResult(
                    "invalid", None, "http_402", rubric_sha, key, False,
                    time.perf_counter() - started, attempts, usage_total or None,
                    cost if self.ledger is not None else None,
                )
            self._rate_limit.take()
            if self._provider_balance_exhausted.is_set():
                continue
            if self._budget_stopped.is_set():
                raise BudgetExceeded("Judge budget stopped")
            reservation = None
            raw = None
            try:
                if self.ledger is not None:
                    reservation = self.ledger.reserve(
                        cache_key=key, max_prompt_tokens=input_cap, max_completion_tokens=self.cfg.max_tokens,
                    )
                call_started = time.perf_counter()
                attempts += 1
                try:
                    reply = self.backend.complete(prompt=prompt, images=images, schema_name=name, schema=schema)
                except BackendError as exc:
                    usage, may_bill, raw = exc.usage, exc.may_have_billed, getattr(exc, "raw", None)
                    error = exc.code
                    if error == "http_402":
                        self._provider_balance_exhausted.set()
                    elif error in ("empty_response", "invalid_response", "response_truncated"):
                        retry_kind = "schema"
                    elif exc.retryable:
                        retry_kind = "transport"
                else:
                    usage, may_bill, raw = reply.usage, True, getattr(reply, "raw", None)
                    try:
                        assert_no_secrets(reply.text, context="provider response")
                    except ValueError:
                        error = "secret_in_response"
                    else:
                        try:
                            data = json.loads(reply.text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
                            validator(data)
                        except (ValueError, TypeError, OverflowError):
                            error, retry_kind, data = "schema_validation", "schema", None
                    if data is not None and score_logprobs:
                        from .logprob_score import attach_expected_scores
                        data = attach_expected_scores(reply.text, reply.logprobs, data)
                if reservation is not None:
                    metering = self.ledger.finish(
                        reservation, usage=usage, status=error or "ok",
                        elapsed_s=time.perf_counter() - call_started, may_have_billed=may_bill,
                    )
                    cost += metering["cost_cny_upper_bound"]
                    for k, v in (metering.get("usage") or {}).items():
                        usage_total[k] = usage_total.get(k, 0) + v
                elif usage:
                    for k, v in usage.items():
                        usage_total[k] = usage_total.get(k, 0) + v
                self._write_receipt(
                    key, attempt=attempts, prompt=prompt, images=images, name=name, raw=raw, error=error,
                    rubric_sha=rubric_sha, mode=mode, repeat_index=repeat_index, prompt_version=prompt_version,
                )
            except BudgetExceeded:
                self._budget_stopped.set()
                raise
            if retry_kind == "transport" and transport_retries < self.cfg.max_retries:
                time.sleep(min(0.5 * 2**transport_retries, 16.0))
                transport_retries += 1
                continue
            if retry_kind == "schema" and schema_retries < self.cfg.schema_retries:
                schema_retries += 1
                continue
            result = JudgeResult(
                "ok" if error is None else "invalid", data, error, rubric_sha, key, False,
                time.perf_counter() - started, attempts, usage_total or None,
                cost if self.ledger is not None else None,
            )
        if result.status == "ok":
            serialized = json.dumps(result.record(), ensure_ascii=False, allow_nan=False)
            with closing(self._cache_connection()) as conn, conn:
                conn.execute("INSERT OR IGNORE INTO responses(key, result) VALUES (?, ?)", (key, serialized))
        return result
