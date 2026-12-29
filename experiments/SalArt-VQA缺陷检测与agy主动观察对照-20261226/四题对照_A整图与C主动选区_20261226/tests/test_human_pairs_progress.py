"""The dashboard reads only the assigned range. Scoring requires a completed batch."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("human_pairs20_runner", reason="Frozen runtime needed")
from human_pairs_merge import snapshot
from human_pairs_split import Ledger, fence
from human_pairs_progress import progress


def create(root, server=False):
    (root / "output").mkdir()
    (root / "report").mkdir()
    (root / "report/supervisor_status.jsonl").write_text(
        json.dumps({"state": "running_batch", "next_eligible_utc": None}), encoding="utf-8")
    ledger = Ledger(root / "output/ledger.sqlite")
    if server:
        fence(ledger.db)
    return ledger


def test_readback_separates_pending_retry_and_answer(tmp_path):
    ledger = create(tmp_path)
    with ledger.db:
        ledger.db.executemany("INSERT INTO attempts VALUES (6,?,?,'start',?,NULL)",
                              [(141, 1, "network"), (141, 2, "scored"), (142, 1, None), (143, 1, "scored")])
    info = progress(tmp_path, False)
    assert info["active"] == [142] and info["scored"] == 2 and not info["batches"]
    ledger.db.close()


def test_reject_cross_partition_and_duplicates(tmp_path):
    ledger = create(tmp_path)
    with ledger.db:
        ledger.db.execute("INSERT INTO attempts VALUES (5,140,1,'start','scored',NULL)")
    with pytest.raises(ValueError, match="wrong machine"):
        progress(tmp_path, False)
    ledger.db.close()


def test_export_cannot_include_unfinished_batch(tmp_path):
    from ac4_common import sha256_json
    ledger = create(tmp_path, server=True)
    ledger.bind(sha256_json({}))
    (tmp_path / "report/run_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete"):
        snapshot(tmp_path, 1, 1)
    with pytest.raises(ValueError, match="boundary"):
        snapshot(tmp_path, 1, 6)
    ledger.db.close()


def test_server_complete_requires_all_reports(tmp_path):
    ledger = create(tmp_path, server=True)
    with ledger.db:
        ledger.db.executemany("INSERT INTO attempts VALUES (?,?,1,'start','scored',NULL)",
                              [((n-1)//28+1, n) for n in range(1, 141)])
    assert progress(tmp_path, True)["state"] == "running_batch"
    for b in range(1, 6):
        ledger.save_report({"batch": b, "status": "complete"})
        (tmp_path / f"output/batch_{b:02d}_predictions.jsonl").touch()
    assert progress(tmp_path, True)["state"] == "partition_complete"
    ledger.db.close()
