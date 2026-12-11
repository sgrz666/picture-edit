from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest


def test_canonical_queue_submission_is_immutable_and_idempotent(tmp_path):
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    path = tmp_path / "jobs.sqlite3"
    queue = FileJobQueue(path)
    assert queue.get("unknown-job") is None
    payload = {"config": "/example/config.yaml", "args": ["--output", "/example/out"]}
    job = queue.enqueue("dataset", payload)
    assert queue.enqueue("dataset", {"args": payload["args"].copy(), "config": payload["config"]}) == job
    payload["args"].append("changed-after-enqueue")
    reopened = FileJobQueue(path)
    lease = reopened.claim("dataset", "worker-1")
    assert lease["job_id"] == job and lease["kind"] == "dataset" and lease["status"] == "running"
    assert lease["payload"]["args"] == ["--output", "/example/out"]
    assert reopened.get(job).get("lease_token") is None
    assert reopened.complete(job, lease["lease_token"], {"rows": 3})["status"] == "completed"
    assert reopened.enqueue("dataset", lease["payload"]) == job
    assert reopened.claim("dataset", "worker-2") is None
    assert reopened.get(job)["result"] == {"rows": 3}
    assert [row["event"] for row in reopened.history(job)] == ["enqueued", "claimed", "completed"]


def test_only_one_concurrent_worker_claims_a_pending_job(tmp_path):
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    queue = FileJobQueue(tmp_path / "jobs.sqlite3")
    job = queue.enqueue("judge", {"sample": "receipt-1"})
    barrier = Barrier(4)

    def claim(index):
        barrier.wait()
        return queue.claim("judge", f"worker-{index}")

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(claim, range(4)))
    leases = [lease for lease in results if lease is not None]
    assert len(leases) == 1 and leases[0]["job_id"] == job
    assert queue.get(job)["attempts"] == 1


def test_policy_bound_rollout_is_blocked_and_old_policy_is_audited(tmp_path):
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    queue = FileJobQueue(tmp_path / "jobs.sqlite3")
    with pytest.raises(ValueError, match="policy_version"):
        queue.enqueue("rollout", {"args": ["--output", "/unbound"]})
    old = queue.enqueue("rollout", {"args": ["--output", "/old"]}, policy_version="old-policy")
    new = queue.enqueue("rollout", {"args": ["--output", "/new"]}, policy_version="new-policy")
    with pytest.raises(ValueError, match="current_policy_version"):
        queue.claim("rollout", "worker")
    assert queue.get(old)["status"] == "pending"

    lease = queue.claim("rollout", "worker", current_policy_version="new-policy")

    assert lease["job_id"] == new and lease["policy_version"] == "new-policy"
    assert queue.get(old)["status"] == "stale_policy" and queue.get(old)["attempts"] == 0
    event = queue.history(old)[-1]
    assert event["event"] == "stale_policy"
    assert event["detail"] == {"policy_version": "old-policy", "current_policy_version": "new-policy"}
    with pytest.raises(ValueError, match="retry"):
        queue.retry(old)

    ode = queue.enqueue("rollout", {"args": ["--ode", "--output", "/ode"]})
    assert queue.claim("rollout", "worker")["job_id"] == ode


def test_expired_lease_is_recovered_but_cancellation_revokes_live_worker(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import queue as module

    clock = [100.0]
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: clock[0]))
    queue = module.FileJobQueue(tmp_path / "jobs.sqlite3")
    job = queue.enqueue("teacher", {"case": "fixture"})
    first = queue.claim("teacher", "first", lease_seconds=5)
    assert first["lease_expires_at"] == 105.0
    clock[0] = 106.0
    with pytest.raises(ValueError, match="lease"):
        queue.complete(job, first["lease_token"], {})
    second = queue.claim("teacher", "second", lease_seconds=10)
    assert second["job_id"] == job and second["attempts"] == 2 and second["lease_token"] != first["lease_token"]
    assert queue.cancel(job)["status"] == "cancelled"
    with pytest.raises(ValueError, match="lease"):
        queue.fail(job, second["lease_token"], "superseded")
    assert queue.claim("teacher", "third") is None
    assert [event["event"] for event in queue.history(job)] == [
        "enqueued", "claimed", "lease_expired", "claimed", "cancelled",
    ]


def test_retry_is_explicit_and_running_retry_requires_the_current_lease(tmp_path):
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    queue = FileJobQueue(tmp_path / "jobs.sqlite3")
    job = queue.enqueue("judge", {"sample": "retry"})
    first = queue.claim("judge", "worker")
    with pytest.raises(ValueError, match="lease"):
        queue.retry(job, "wrong-token")
    with pytest.raises(ValueError, match="lease"):
        queue.retry(job, "错误令牌")
    assert queue.retry(job, first["lease_token"])["status"] == "pending"
    second = queue.claim("judge", "worker")
    assert queue.fail(job, second["lease_token"], "temporary_failure")["status"] == "failed"
    assert queue.retry(job)["status"] == "pending"
    assert queue.claim("judge", "worker")["attempts"] == 3
    assert any(e["detail"] == {"error": "temporary_failure"} for e in queue.history(job))


@pytest.mark.parametrize("kind,payload,match", [
    ("shell", {}, "kind"), ("judge", {"preview": {"command": "echo hello"}}, "command"),
    ("judge", {"args": ["sk-fake-key-for-queue-only"]}, "key"),
    ("judge", {"threshold": float("nan")}, "finite"),
])
def test_queue_rejects_unsafe_kind_execution_fields_and_secrets(tmp_path, kind, payload, match):
    from src.pose_control.qwen21_semantic_rl.queue import FileJobQueue

    queue = FileJobQueue(tmp_path / "jobs.sqlite3")
    with pytest.raises(ValueError, match=match):
        queue.enqueue(kind, payload)
    assert queue.claim("judge", "worker") is None
