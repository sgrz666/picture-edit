"""Durable leases for allowlisted semantic RL jobs. This module stores state only."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import math
from pathlib import Path
import secrets
import sqlite3
import time

from .config import assert_no_secrets, sha256_bytes, sha256_json


KINDS = ("judge", "teacher", "dataset", "rollout")
_COMMAND_FIELDS = {"argv", "bash", "cmd", "command", "exec", "executable", "powershell", "script", "shell"}
_SECRET_FIELDS = {"api_key", "authorization", "credential", "credentials", "password", "secret", "access_token"}


def _json(value, context: str) -> str:
    assert_no_secrets(value, context=context)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be finite JSON") from exc


def _text(value, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    assert_no_secrets(value, context=name)


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError("Queue kind must be judge, teacher, dataset, or rollout")


def _check_fields(value) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Queue payload fields must be strings")
            name = key.strip().lower().replace("-", "_")
            if name in _COMMAND_FIELDS:
                raise ValueError("Queue payload cannot contain arbitrary command fields")
            if name in _SECRET_FIELDS:
                raise ValueError("Queue payload cannot contain secret fields")
            _check_fields(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_fields(item)


class FileJobQueue:
    """SQLite-backed FIFO with exclusive leases and an append-only transition audit.

    An expired lease can be reclaimed. Worker side effects are therefore at-least-once,
    and handlers must bind their own output paths. Policy-bound rollout jobs whose
    digest differs from the supplied current policy become terminal ``stale_policy``.
    Enqueue a new policy-bound job to replace one. Repeating an identical enqueue
    returns the existing ID, including after completion.
    """

    def __init__(self, path: Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK (kind IN ('judge','teacher','dataset','rollout')),
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    policy_version TEXT,
                    status TEXT NOT NULL CHECK (status IN ('pending','running','completed','failed','cancelled','stale_policy')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    worker_id TEXT,
                    lease_token TEXT,
                    lease_expires_at REAL,
                    result_json TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    CHECK ((status = 'running' AND worker_id IS NOT NULL AND lease_token IS NOT NULL AND lease_expires_at IS NOT NULL)
                           OR (status != 'running' AND lease_token IS NULL AND lease_expires_at IS NULL))
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS jobs_kind_status ON jobs(kind, status)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS job_events (
                    sequence INTEGER PRIMARY KEY,
                    job_id TEXT NOT NULL REFERENCES jobs(job_id),
                    event TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    worker_id TEXT,
                    detail_json TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS job_events_job_id ON job_events(job_id, sequence)")
            db.execute("""
                CREATE TRIGGER IF NOT EXISTS immutable_job_payload
                BEFORE UPDATE OF job_id, kind, payload_json, payload_sha256, policy_version ON jobs
                BEGIN
                    SELECT RAISE(ABORT, 'Job identity and payload are immutable');
                END
            """)

    @contextmanager
    def _transaction(self, *, write: bool = True):
        with closing(sqlite3.connect(self.path, timeout=30, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous = FULL")
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    @staticmethod
    def _event(db, job_id: str, event: str, now: float, *, worker_id: str | None = None, detail=None) -> None:
        db.execute("""
            INSERT INTO job_events (job_id, event, timestamp, worker_id, detail_json) VALUES (?, ?, ?, ?, ?)
        """, (job_id, event, now, worker_id, _json(detail or {}, "queue event")))

    @staticmethod
    def _row(db, job_id: str):
        row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return row

    @staticmethod
    def _record(row, *, include_lease: bool = False) -> dict:
        record = dict(row)
        encoded = record.pop("payload_json")
        payload = json.loads(encoded)
        identity = {"kind": record["kind"], "payload": payload, "policy_version": record["policy_version"]}
        if (record["payload_sha256"] != sha256_bytes(encoded.encode("utf-8"))
                or record["job_id"] != sha256_json(identity)):
            raise ValueError("Queue job payload integrity differs")
        result = record.pop("result_json")
        record.update(payload=payload, result=None if result is None else json.loads(result))
        if not include_lease:
            record.pop("lease_token")
        return record

    @staticmethod
    def _require_lease(row, token: str, now: float) -> None:
        if (row["status"] != "running" or not isinstance(token, str) or not token or not token.isascii()
                or not secrets.compare_digest(token, row["lease_token"]) or row["lease_expires_at"] <= now):
            raise ValueError("Queue lease is invalid, expired, or no longer active")

    def enqueue(self, kind: str, payload: dict, policy_version: str | None = None) -> str:
        """Bind a canonical payload and return its stable job ID."""
        _check_kind(kind)
        if not isinstance(payload, dict):
            raise ValueError("Queue payload must be an object")
        _check_fields(payload)
        encoded = _json(payload, "queue payload")
        payload = json.loads(encoded)
        if policy_version is not None:
            _text(policy_version, "policy_version")
        args = payload.get("args", ())
        ode = payload.get("ode") is True or (isinstance(args, (list, tuple)) and "--ode" in args)
        if kind == "rollout" and policy_version is None and (not ode or payload.get("on_policy") is True):
            raise ValueError("On-policy rollout jobs require a bound policy_version")
        payload_sha = sha256_bytes(encoded.encode("utf-8"))
        job_id = sha256_json({"kind": kind, "payload": payload, "policy_version": policy_version})
        with self._transaction() as db:
            now = time.time()
            added = db.execute("""
                INSERT INTO jobs (job_id, kind, payload_json, payload_sha256, policy_version, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?, ?) ON CONFLICT(job_id) DO NOTHING
            """, (job_id, kind, encoded, payload_sha, policy_version, now, now)).rowcount
            if added:
                self._event(db, job_id, "enqueued", now, detail={"payload_sha256": payload_sha})
            else:
                self._record(self._row(db, job_id))
        return job_id

    def _recover(self, db, kind: str, now: float) -> None:
        expired = db.execute("""
            SELECT job_id, worker_id, attempts, lease_expires_at FROM jobs
            WHERE kind = ? AND status = 'running' AND lease_expires_at <= ? ORDER BY rowid
        """, (kind, now)).fetchall()
        for row in expired:
            db.execute("""
                UPDATE jobs SET status = 'pending', worker_id = NULL, lease_token = NULL, lease_expires_at = NULL,
                    updated_at = ? WHERE job_id = ?
            """, (now, row["job_id"]))
            self._event(db, row["job_id"], "lease_expired", now, worker_id=row["worker_id"],
                        detail={"attempt": row["attempts"], "lease_expires_at": row["lease_expires_at"]})

    def claim(self, kind: str, worker_id: str, *, current_policy_version: str | None = None,
              lease_seconds: float = 3600) -> dict | None:
        """Recover expired leases and atomically claim the oldest compatible job of this kind."""
        _check_kind(kind)
        _text(worker_id, "worker_id")
        if current_policy_version is not None:
            _text(current_policy_version, "current_policy_version")
        if type(lease_seconds) not in (int, float) or not 0 < lease_seconds < math.inf:
            raise ValueError("Queue lease length must be positive and finite")
        with self._transaction() as db:
            now = time.time()
            self._recover(db, kind, now)
            while row := db.execute("""
                SELECT * FROM jobs WHERE kind = ? AND status = 'pending' ORDER BY rowid LIMIT 1
            """, (kind,)).fetchone():
                job = self._record(row)
                job_id, policy = job["job_id"], job["policy_version"]
                if kind == "rollout" and policy is not None:
                    if current_policy_version is None:
                        raise ValueError("Policy-bound rollout claims require current_policy_version")
                    if policy != current_policy_version:
                        db.execute("UPDATE jobs SET status = 'stale_policy', error = 'stale_policy', updated_at = ? WHERE job_id = ?",
                                   (now, job_id))
                        self._event(db, job_id, "stale_policy", now, worker_id=worker_id,
                                    detail={"policy_version": policy, "current_policy_version": current_policy_version})
                        continue
                token, expires = secrets.token_hex(24), now + lease_seconds
                db.execute("""
                    UPDATE jobs SET status = 'running', attempts = attempts + 1, worker_id = ?,
                        lease_token = ?, lease_expires_at = ?, updated_at = ? WHERE job_id = ?
                """, (worker_id, token, expires, now, job_id))
                self._event(db, job_id, "claimed", now, worker_id=worker_id,
                            detail={"attempt": job["attempts"] + 1, "lease_expires_at": expires})
                return self._record(self._row(db, job_id), include_lease=True)
        return None

    def get(self, job_id: str) -> dict | None:
        with self._transaction(write=False) as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._record(row) if row is not None else None

    def history(self, job_id: str) -> list[dict]:
        with self._transaction(write=False) as db:
            self._row(db, job_id)
            events = [dict(row) for row in db.execute(
                "SELECT * FROM job_events WHERE job_id = ? ORDER BY sequence", (job_id,),
            )]
        for event in events:
            event["detail"] = json.loads(event.pop("detail_json"))
        return events

    def _finish(self, job_id: str, token: str, status: str, *, result: str | None = None,
                error: str | None = None) -> dict:
        with self._transaction() as db:
            now = time.time()
            row = self._row(db, job_id)
            self._require_lease(row, token, now)
            db.execute("""
                UPDATE jobs SET status = ?, result_json = ?, error = ?, lease_token = NULL, lease_expires_at = NULL,
                    updated_at = ? WHERE job_id = ?
            """, (status, result, error, now, job_id))
            self._event(db, job_id, status, now, worker_id=row["worker_id"], detail={"error": error} if error else {})
            return self._record(self._row(db, job_id))

    def complete(self, job_id: str, lease_token: str, result) -> dict:
        return self._finish(job_id, lease_token, "completed", result=_json(result, "queue result"))

    def fail(self, job_id: str, lease_token: str, error: str) -> dict:
        _text(error, "queue error")
        return self._finish(job_id, lease_token, "failed", error=error)

    def retry(self, job_id: str, lease_token: str | None = None) -> dict:
        """Requeue a failed job or relinquish a currently owned running lease."""
        with self._transaction() as db:
            now = time.time()
            row = self._row(db, job_id)
            if lease_token is not None:
                self._require_lease(row, lease_token, now)
            elif row["status"] != "failed":
                raise ValueError("Queue retry requires a failed job or the active lease")
            db.execute("""
                UPDATE jobs SET status = 'pending', worker_id = NULL, lease_token = NULL, lease_expires_at = NULL,
                    result_json = NULL, error = NULL, updated_at = ? WHERE job_id = ?
            """, (now, job_id))
            self._event(db, job_id, "retried", now, worker_id=row["worker_id"], detail={"previous_status": row["status"]})
            return self._record(self._row(db, job_id))

    def cancel(self, job_id: str) -> dict:
        """Cancel pending work or revoke a running lease."""
        with self._transaction() as db:
            now = time.time()
            row = self._row(db, job_id)
            if row["status"] not in ("pending", "running"):
                raise ValueError("Queue cancellation requires a pending or running job")
            db.execute("""
                UPDATE jobs SET status = 'cancelled', lease_token = NULL, lease_expires_at = NULL,
                    updated_at = ? WHERE job_id = ?
            """, (now, job_id))
            self._event(db, job_id, "cancelled", now, worker_id=row["worker_id"], detail={"previous_status": row["status"]})
            return self._record(self._row(db, job_id))
