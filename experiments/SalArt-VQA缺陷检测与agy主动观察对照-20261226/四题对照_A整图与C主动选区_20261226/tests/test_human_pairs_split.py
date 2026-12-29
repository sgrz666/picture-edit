"""Offline invariants for assigning the last five batches to another machine."""
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("human_pairs20_runner", reason="Frozen runtime needed")
from human_pairs_split import Ledger, fence, srv


def test_fence_does_not_touch_server_results(tmp_path):
    db = Ledger(tmp_path / "db").db
    db.execute("INSERT INTO attempts VALUES (5,139,1,'start','scored','{}')")
    db.commit()
    fence(db)
    fence(db)
    db.execute("INSERT INTO attempts VALUES (5,140,1,'start',NULL,NULL)")
    for n in range(141, 281):
        with pytest.raises(sqlite3.IntegrityError, match="assigned to Windows"):
            db.execute("INSERT INTO attempts VALUES (?,?,1,'start',NULL,NULL)", ((n-1)//28+1, n))
    assert db.execute("SELECT seq,disposition FROM attempts ORDER BY seq").fetchall() == [(139, 'scored'), (140, None)]
    db.close()


def test_assignment_refuses_pending_or_scored_in_range(tmp_path):
    db = Ledger(tmp_path / "db").db
    db.execute("INSERT INTO attempts VALUES (6,141,1,'start',NULL,NULL)")
    db.commit()
    with pytest.raises(ValueError, match="local range"):
        fence(db)
    db.close()


def test_pair_ownership():
    batches = [sum(srv.groups(i, {}), []) for i in range(1, 11)]
    assert sum(batches[:5], []) == list(range(1, 141))
    assert sum(batches[5:], []) == list(range(141, 281))
