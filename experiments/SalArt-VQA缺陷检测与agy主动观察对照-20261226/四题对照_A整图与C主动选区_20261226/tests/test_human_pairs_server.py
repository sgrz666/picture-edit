"""Check concurrency and fail-closed recovery without invoking the subscription."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("human_pairs20_runner", reason="Requires the frozen 20-pair runtime")
from human_pairs_server import Ledger, WorkerLedger, dispatch, groups


def test_pair_order_and_four_workers(tmp_path):
    db = tmp_path / "db"
    ledger = Ledger(db)
    barrier = threading.Barrier(4, timeout=8)
    order = []

    def work(seq):
        worker = WorkerLedger(db)
        with closing(worker.db):
            attempt = worker.begin(2, seq)
            if seq % 2:
                barrier.wait()
            order.append(seq)
            worker.finish({"execution_seq": seq, "attempt": attempt}, [], "scored")
        return "scored"

    dispatch(groups(2, set(range(1, 45)))[:4], work)
    assert sorted(order[:4]) == [45, 47, 49, 51]
    assert sorted(order) == list(range(45, 53))
    assert len(ledger.attempts()) == 8
    assert groups(2, set(range(1, 54))) == [[54], [55, 56]]


def test_reject_duplicate_pending_and_final(tmp_path):
    db = tmp_path / "db"
    Ledger(db).db.close()

    def reserve(_):
        worker = WorkerLedger(db)
        with closing(worker.db):
            try:
                return worker.begin(2, 43)
            except ValueError:
                return 0

    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(reserve, range(4))) == 1
    worker = WorkerLedger(db)
    with closing(worker.db):
        with pytest.raises(ValueError, match="First arm"):
            worker.begin(2, 44)
        worker.finish({"execution_seq": 43, "attempt": 1}, [], "network")
        assert worker.begin(2, 43) == 2
        worker.finish({"execution_seq": 43, "attempt": 2}, [], "scored")
        with pytest.raises(ValueError, match="Pending or answered"):
            worker.begin(2, 43)
        assert worker.begin(2, 44) == 1


def test_stop_on_violation():
    calls = []
    dispatch([[43, 44]], lambda seq: calls.append(seq) or "protocol_halt")
    assert calls == [43]


def test_no_prefix_replay_or_overbooking(tmp_path):
    db = tmp_path / "db"
    Ledger(db).db.close()
    worker = WorkerLedger(db)
    with closing(worker.db):
        with pytest.raises(ValueError, match="Outside"):
            worker.begin(2, 41)
        for s in (43, 45, 47, 49):
            worker.begin(2, s)
        with pytest.raises(ValueError, match="cap"):
            worker.begin(2, 51)
