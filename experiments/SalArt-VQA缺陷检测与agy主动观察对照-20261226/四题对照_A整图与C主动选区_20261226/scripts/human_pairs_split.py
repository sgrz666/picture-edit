"""Split the locked run across two hosts without replaying an arm or sharing credentials."""
import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import sys

import human_pairs_server as srv
from ac4_common import (DEFAULT_WORKSPACE_STORE, EXPECTED_CLI_SHA256, MODEL_ID, RUN_ROOT,
                        sha256_file, sha256_json, sha256_text)
from ac4_runner import resolve_agy_cli
from human_pairs20_inputs import SCHEDULE_PATH, read_json, require, schedule
from human_pairs20_resume import runtime_hashes, stage_examples
from human_pairs20_runner import CLI_FLAGS, TIMEOUT, Ledger, export
from human_pairs20_supervisor import RETRY_DELAYS, Status, single_instance, quota_reset, wait_until

LOCAL = RUN_ROOT / "runs" / "人物20对双机并发-20261229T081500Z"
PARENT = LOCAL.parent / "人物20对短路径续跑-20261228T130318Z"
CUT = 140
WORKERS = 6
GUARD = """CREATE TRIGGER salart_windows_6_to_10 BEFORE INSERT ON attempts
WHEN NEW.seq > 140 OR NEW.batch > 5
BEGIN SELECT RAISE(ABORT, 'Batches 6-10 assigned to Windows. Stop before model invocation.'); END"""


def fence(db):
    with db:
        db.execute("BEGIN IMMEDIATE")
        require(db.execute("SELECT count(*) FROM attempts WHERE seq>? OR batch>5", (CUT,)).fetchone()[0] == 0,
                "Server already reached the local range")
        if not db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND sql=?", (GUARD,)).fetchone():
            db.execute(GUARD)
    require(db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND sql=?", (GUARD,)).fetchone(),
            "Server boundary missing")


def assign():
    require(sys.platform == "linux" and srv.DB.is_file(), "Only on the running server")
    require(sha256_file(srv.ORIGIN / "output/ledger.sqlite") == srv.SOURCE, "Unexpected server origin")
    require(read_json(srv.RUN / "report/server_gate.json")["passed"], "Server gate missing")
    with closing(sqlite3.connect(srv.DB, timeout=30)) as db:
        fence(db)
    export(srv.RUN / "report/split.json", {
        "server": [1, CUT], "windows": [CUT+1, 280], "windows_name": LOCAL.name,
        "server_name": srv.RUN.name, "guard_sha256": sha256_text(GUARD), "entry": sha256_file(Path(__file__)),
        "schedule_sha256": sha256_file(SCHEDULE_PATH), "source": srv.SOURCE})
    print("Reserved 141..280 on Windows. No answers or reservations changed.")


def setup(path):
    require(os.name == "nt", "Windows only")
    srv.WORKERS = WORKERS
    srv.ORIGIN = PARENT
    srv.RUN = LOCAL
    srv.DB = LOCAL / "output/ledger.sqlite"
    srv.WORK = DEFAULT_WORKSPACE_STORE / ("p"+sha256_text(LOCAL.as_posix())[:8])
    manifest = read_json(PARENT / "report/preflight_inputs.json")
    require(sha256_file(PARENT / "output/ledger.sqlite") == srv.SOURCE and
            sha256_file(PARENT / "input/anon_inputs.json") == manifest["anon_inputs_sha256"] and
            sha256_file(SCHEDULE_PATH) == manifest["schedule_file_sha256"] and
            runtime_hashes() == manifest["recovery"]["source_hashes"], "Input or runtime drift")
    assignment = read_json(path)
    require(assignment["windows"] == [CUT+1, 280] and assignment["server"] == [1, CUT]
            and assignment["windows_name"] == LOCAL.name and assignment["source"] == srv.SOURCE
            and assignment["schedule_sha256"] == sha256_file(SCHEDULE_PATH)
            and assignment["guard_sha256"] == sha256_text(GUARD)
            and assignment["entry"] == sha256_file(Path(__file__)), "No matching split receipt")
    if not LOCAL.exists():
        LOCAL.mkdir()
        (LOCAL / "output").mkdir()
        srv.WORK.mkdir()
        for p in (PARENT / "input").rglob("*"):
            if p.is_file():
                dest = LOCAL / p.relative_to(PARENT)
                dest.parent.mkdir(exist_ok=True, parents=True)
                os.link(p, dest)
        entries = read_json(LOCAL / "input/anon_inputs.json")
        example = next(i for i, q, _ in schedule()[0][5] if q == "q1")
        export(LOCAL / "report/preflight_prompts_permissions.json", stage_examples(LOCAL, entries, srv.WORK, example))
        export(LOCAL / "report/split.json", assignment)
    require(read_json(LOCAL / "report/split.json") == assignment and srv.WORK.is_dir(), "Local assignment drift")
    return manifest


def run(status, manifest):
    config = dict(signature=LOCAL.name, model=MODEL_ID, cli_version="1.6.4", cli_sha256=EXPECTED_CLI_SHA256,
                  cli_flags=CLI_FLAGS, reasoning_tier="high", timeout_seconds=TIMEOUT, workers=WORKERS,
                  model_workspace_id=srv.WORK.name, code_sha256=runtime_hashes(), range=[CUT+1, 280],
                  preflight_inputs_sha256=sha256_json(manifest), entry_sha256=sha256_file(Path(__file__)),
                  server_runner_sha256=sha256_file(Path(srv.__file__)), schedule_sha256=sha256_file(SCHEDULE_PATH))
    ledger = Ledger(srv.DB)
    with ledger.db:
        ledger.db.execute("""CREATE TRIGGER IF NOT EXISTS remote_range BEFORE INSERT ON attempts
                             WHEN NEW.seq <= 140 OR NEW.batch <= 5
                             BEGIN SELECT RAISE(ABORT, 'Server range'); END""")
    ledger.bind(sha256_json(config))
    export(LOCAL / "report/run_config.json", config)
    entries = read_json(LOCAL / "input/anon_inputs.json")
    tasks = sum(schedule()[0], [])
    retries = 0
    while True:
        require(not ledger.db.execute("SELECT 1 FROM attempts WHERE seq<=140 OR disposition IS NULL OR "
                                      "disposition NOT IN ('scored','network','quota')").fetchone(),
                "Stopped or unresolved records")
        sessions = [b["record"]["session_sha256"] for _, b in ledger.attempts() if b["record"]["session_sha256"]]
        require(len(sessions) == len(set(sessions)), "Duplicate session")
        history = ledger.reports()
        completed = [r["batch"] for r in history if r["status"] == "complete"]
        batch = 6 + len(completed)
        require(completed == list(range(6, batch)), "Batch gap")
        if batch > 10:
            require(set(srv.scored(ledger)) == set(range(141, 281)), "Incomplete Windows coverage")
            status.write("windows_complete", 10)
            return 0
        cli = resolve_agy_cli()
        require(cli["version"] == config["cli_version"] and cli["sha256"] == EXPECTED_CLI_SHA256,
                "Windows CLI changed")
        if history and history[-1]["status"] in ("quota", "wait_for_quota"):
            target = quota_reset(history[-1], history, datetime.fromisoformat(history[-1]["finished_at_utc"]))
            if target > datetime.now(timezone.utc):
                status.write("waiting_quota", batch, next_eligible_utc=target.isoformat())
                wait_until(target)
        report = srv.execute(ledger, batch, cli, config, tasks, entries, status, None)
        state = report["status"]
        if state == "network" and retries < len(RETRY_DELAYS):
            target = datetime.now(timezone.utc) + timedelta(seconds=RETRY_DELAYS[retries])
            retries += 1
            status.write("waiting_network", batch, next_eligible_utc=target.isoformat())
            wait_until(target)
        elif state in ("complete", "quota", "wait_for_quota"):
            retries = 0
        else:
            status.write("network_paused" if state == "network" else "protocol_halt", batch, state)
            return 2


class LocalStatus(Status):
    def write(self, state, batch=None, detail=None, next_eligible_utc=None):
        if state == "running_batch":
            detail = f"Windows batches 6-10, up to {WORKERS} questions in parallel"
        super().write(state, batch, detail, next_eligible_utc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("assign", "windows"))
    args = parser.parse_args()
    if args.action == "assign":
        assign()
    else:
        manifest = setup(LOCAL.parent / (LOCAL.name+".json"))
        status = LocalStatus(LOCAL)
        with single_instance(LOCAL):
            try:
                raise SystemExit(run(status, manifest))
            except Exception as exc:
                status.write("windows_stopped", detail=type(exc).__name__)
                raise
