"""Locked node01 continuation. Each worker owns a question and runs its arms in order."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time

from ac4_common import (EXPECTED_CLI_SHA256, MODEL_ID, RUN_ROOT, sha256_bytes,
                        sha256_file, sha256_json, sha256_text)
from ac4_runner import resolve_agy_cli, verify_workspace_unchanged
from human_pairs20_inputs import read_json, require, schedule, SCHEDULE_PATH
from human_pairs20_resume import AUDITOR, runtime_hashes, stage_examples
from human_pairs20_runner import (CLI_FLAGS, TIMEOUT, Ledger, RETRYABLE, SHORT_RESERVE, WEEK_RESERVE,
                                  export, export_attempt, forecast, now, run_one, usage)
from human_pairs20_supervisor import (RETRY_DELAYS, Status, quota_reset, single_instance,
                                      verify_report_agreement, wait_until)

BASE = RUN_ROOT.parent
ORIGIN = BASE / "origin"
RUN = RUN_ROOT / "runs" / BASE.name
DB = RUN / "output/ledger.sqlite"
WORK = Path("/data/shangguanrz/vqa") / ("p" + sha256_text(RUN.as_posix())[:8])
PREFIX = 42
WORKERS = 4
LINUX = "043f28fec0cb2dcf11e48e3789bef1c3588ed820a852bb0f02ddcd666132c9b9"
SOURCE = "f30c6280c9a9ed55cdbf03e20d18c9f20348f6d98eb1a66e8b913a4969f0f38f"
INCIDENT = {
    "seq": 43, "ordinal": 1, "workspace": "25708859ae", "started": "2026-12-28T16:11:59.930643+00:00",
    "cli_log_sha256": "94aa9c30f913050478520c8b38f282a25d6980ab3a8c4689e71ff2e5dbda5673",
    "event": "2026-12-29T00:13:05.763599+08:00 unexpected EOF, retry in 4s",
    "shutdown": "2026-12-29T00:13:08.312+08:00 User32/1074", "exit": 1073807364,
    "result": "No final answer before shutdown. Reservation retained in source only.",
}


def source_records():
    path = ORIGIN / "output/ledger.sqlite"
    require(sha256_file(path) == SOURCE, "Unexpected Windows ledger")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        rows = db.execute("SELECT * FROM attempts ORDER BY seq,ordinal").fetchall()
        reports = db.execute("SELECT * FROM batches ORDER BY batch,invocation").fetchall()
    require(rows[-1] == (2, 43, 1, INCIDENT["started"], None, None), "Different shutdown reservation")
    expected = [(i, 1, "network" if i in (39, 41) else "scored") for i in range(1, 43)]
    expected.extend([(39, 2, "scored"), (41, 2, "scored")])
    require([(r[1], r[2], r[4]) for r in rows[:-1]] == sorted(expected), "Unreviewed source attempts")
    stopped = json.loads((ORIGIN / "report/supervisor_status.jsonl").read_text().splitlines()[-1])
    require(stopped["state"] == "recovery_stopped" and stopped["timestamp_utc"].startswith("2026-12-28T16:13:08.")
            and str(INCIDENT["exit"]) in next((ORIGIN / "logs").glob("*.err.txt")).read_text(),
            "Shutdown evidence mismatch")
    return rows[:-1], reports


def official():
    path = BASE / "independent_review.py"
    require(sha256_file(path) == AUDITOR, "Changed independent scorer")
    spec = importlib.util.spec_from_file_location("review", path)
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    review.EXPERIMENT, review.PARQUET = RUN_ROOT, BASE / "snapshot"
    rows, pairs, tasks, summary = review.official_inputs()
    require(tasks == sum(schedule()[0], []) and tasks[42:44] == [("S0242", "q3", a) for a in "AC"],
            "Frozen schedule changed")
    return review, rows, pairs, tasks, summary


def asset(run, aid, src, w):
    folder, kind = ("orig", "orig") if src == "image" else ("q3_overlay", "q3ov")
    tail = "full" if w is None else f"w{w}"
    return run / "input/assets" / aid / folder / f"{aid}_{kind}_{tail}.png"


def prepare():
    history, reports = source_records()
    original = read_json(ORIGIN / "report/run_config.json")
    manifest = read_json(ORIGIN / "report/preflight_inputs.json")
    tests = (BASE / "offline-tests.txt").read_text()
    require(re.search(r"\d+ passed", tests) and "failed" not in tests and "skipped" not in tests, "Tests failed")
    require(sha256_file(ORIGIN / "report/preflight_inputs.json") == original["preflight_inputs_sha256"]
            and sha256_file(SCHEDULE_PATH) == manifest["schedule_file_sha256"]
            and sha256_file(ORIGIN / "input/anon_inputs.json") == manifest["anon_inputs_sha256"]
            and runtime_hashes() == manifest["recovery"]["source_hashes"], "Runtime or inputs changed")
    review, rows, _, tasks, summary = official()
    entries = read_json(ORIGIN / "input/anon_inputs.json")
    require(set(entries) == set(rows), "Incomplete inputs")
    RUN.mkdir()
    WORK.mkdir(parents=True)
    for aid, entry in entries.items():
        row = rows[aid]
        require(entry["assets"]["path_profile"] == "compact-v1" and entry["prompts"] == {
            k: row[k] for k in ("system_prompt", "q1_prompt", "q2_prompt", "q3_prompt", "q4_prompt") if row[k]
        }, "Official prompt drift")
        for src in ("image", "q3_overlay_image"):
            meta = entry["assets"][src]
            require(sha256_bytes(row[src]) == meta["raw_sha256"], "Source mismatch")
            for w in [None, *range(1, 10)]:
                p = asset(ORIGIN, aid, src, w)
                digest = meta["full_png_sha256"] if w is None else meta["window_sha256"][str(w)]
                require(sha256_file(p) == digest and review.audit_pixels(row[src], p, w) ==
                        (None if w is None else meta["window_boxes"][str(w)]), "Pixel / crop mismatch")
                dest = asset(RUN, aid, src, w)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(p, dest)
    os.link(ORIGIN / "input/anon_inputs.json", RUN / "input/anon_inputs.json")
    example = next(aid for aid, q, _ in tasks if q == "q1")
    export(RUN / "report/preflight_prompts_permissions.json", stage_examples(RUN, entries, WORK, example))
    (RUN / "report/preflight_tests.txt").write_text(tests)
    manifest.update(run_workspace_id=WORK.name, server={"source": SOURCE, "retained": [1, PREFIX],
                    "incident": INCIDENT, "workers": WORKERS, "linux_sha256": LINUX,
                    "entry_sha256": sha256_file(Path(__file__)), "assets_verified": 800,
                    "quota_gap": "Windows shutdown interrupted the invocation covering 41-43. No closing snapshot."})
    export(RUN / "report/preflight_inputs.json", manifest)
    (RUN / "output").mkdir()
    ledger = Ledger(DB)
    with ledger.db:
        ledger.db.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?)", history)
        ledger.db.executemany("INSERT INTO batches VALUES (?,?,?)", reports)
    for _, bundle in ledger.attempts():
        export_attempt(RUN, bundle)
    for b, i, data in reports:
        export(RUN / f"report/batch_{b:02d}_invocation_{i:02d}.json", json.loads(data))
    export(RUN / "output/batch_01_predictions.jsonl", [json.loads(r[5])["record"] for r in history[:28]])
    answers, counts = inspect(ledger, review, rows, tasks, PREFIX)
    require(len(answers) == 42 and counts["successful_high_reads"] == 84, "Source prefix not verified")
    export(RUN / "report/server_ready.json", {"preflight": sha256_json(manifest), "prefix": counts,
                                              "official": summary, "next": PREFIX + 1})
    print("Ready: 42 verified sessions, 84 reads, 800 PNGs, next 43.", flush=True)


def inspect(ledger, review, rows, tasks, limit):
    configs = [read_json(ORIGIN / "report" / f) for f in ("initial_config.json", "run_config.json")]
    if limit > PREFIX:
        configs.append(read_json(RUN / "report/run_config.json"))
    for i, c in enumerate(configs):
        require(c["cli_sha256"] == (LINUX if i == 2 else EXPECTED_CLI_SHA256) and c["cli_version"] == "1.6.4"
                and c["model"] == MODEL_ID and c["cli_flags"] == CLI_FLAGS and c["timeout_seconds"] == TIMEOUT,
                "CLI mismatch")
    seen, answers, counts = set(), {}, Counter()
    for state, bundle in ledger.attempts():
        r, events = bundle["record"], bundle["events"]
        seq = r["execution_seq"]
        config = configs[0 if seq <= 36 else 1 if seq <= PREFIX else 2]
        key = aid, q, arm = (r["anon_id"], r["question_id"], r["arm"])
        require(0 < seq <= limit and key == tasks[seq-1] and r["batch"] == (seq-1)//28+1
                and r["run_signature"] == config["signature"] and r["config_sha256"] == sha256_json(config)
                and r["disposition"] == state, "Wrong task, batch or signature")
        session = r["session_sha256"]
        if session:
            require(session not in seen, "Duplicate session")
            seen.add(session)
        export_attempt(RUN, bundle)
        if state in RETRYABLE:
            require(not r["final_answer"] and not r["security_violation"], "Not a retryable interruption")
            continue
        require(state == "scored" and key not in answers and r["sequential_verified"], "Unverified answer")
        sid, files, windows = review.review_event_trace(events, arm)
        src = "q3_overlay_image" if q == "q3" else "image"
        require(session == sid and windows == r["observed_windows"] and r["image_source"] == src
                and sha256_bytes(rows[aid][src]) == r["source_image_sha256"]
                and sha256_text(rows[aid][q+"_prompt"]) == r["question_prompt_sha256"]
                and sha256_text(rows[aid]["system_prompt"]) == r["system_prompt_sha256"], "Trace drift")
        if seq > PREFIX:
            ws = WORK / "runs" / r["workspace_id"]
            require(ws.parent == WORK / "runs" and not ws.is_symlink(), "Workspace drift")
            verify_workspace_unchanged(ws, r["file_hashes"])
            settings = read_json(ws.with_suffix(".json"))
            allowed = {f"read_file({(ws / fn).as_posix()})" for fn in r["file_hashes"]}
            require(sha256_json(settings) == r["settings_sha256"] and settings["toolPermission"] == "request-review"
                    and set(settings["permissions"]["allow"]) == allowed and len(allowed) == (1 if arm == "A" else 10),
                    "Permission drift")
        for fn, w, ev in zip(files, [None, *windows], r["read_events"], strict=True):
            p = asset(RUN, aid, src, w) if seq <= PREFIX else ws / fn
            require(ev["file_rel"] == fn and ev["window_id"] == w and ev["requested_media_resolution"] == "high"
                    and sha256_file(p) == ev["file_sha256"] == r["file_hashes"][fn]
                    and ev["window_box"] == review.audit_pixels(rows[aid][src], p, w), "Read mismatch")
        choice = review.parse_raw_choice(r["raw_response_text"], q)
        require(choice == r["final_answer"] and r["is_valid"] == (choice is not None), "Answer drift")
        answers[key] = choice
        counts["scored"] += 1
        counts[arm + "_sessions"] += 1
        counts["successful_high_reads"] += len(files)
    require(list(answers) == tasks[:limit], "Holes in verified results")
    return answers, counts


class WorkerLedger(Ledger):
    """Single supervisor, one SQLite connection per worker, one reservation per sequence."""
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=30)

    def begin(self, batch, seq):
        require(PREFIX < seq <= 280 and batch == (seq-1)//28+1, "Outside server scope")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            prev = self.db.execute("SELECT ordinal,disposition FROM attempts WHERE seq=? ORDER BY ordinal DESC LIMIT 1",
                                   (seq,)).fetchone()
            require(not prev or prev[1] in RETRYABLE, "Pending or answered task")
            if seq % 2 == 0:
                require(self.db.execute("SELECT 1 FROM attempts WHERE seq=? AND disposition='scored'",
                                        (seq-1,)).fetchone(), "First arm missing")
            require(self.db.execute("SELECT count(*) FROM attempts WHERE disposition IS NULL").fetchone()[0]
                    < WORKERS, "Worker cap exceeded")
            ordinal = prev[0]+1 if prev else 1
            self.db.execute("INSERT INTO attempts VALUES(?,?,?,?,NULL,NULL)", (batch, seq, ordinal, now()))
        return ordinal


def groups(batch, done):
    start = (batch-1)*28+1
    return [pair for s in range(start, start+28, 2) if
            (pair := [seq for seq in (s, s+1) if seq not in done])]


def dispatch(pairs, perform):
    stop = threading.Event()

    def run_pair(pair):
        for seq in pair:
            if stop.is_set():
                return
            try:
                if perform(seq) != "scored":
                    stop.set()
                    return
            except Exception:
                stop.set()
                raise

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(run_pair, pairs))


def scored(ledger):
    return {bundle["record"]["execution_seq"]: bundle["record"] for state, bundle in ledger.attempts()
            if state == "scored"}


def get_quota(cli):
    for delay in (0, 15, 60, 120):
        time.sleep(delay)
        try:
            return usage(cli["executable_path"])
        except (ValueError, subprocess.SubprocessError, KeyError):
            if delay == 120:
                raise


def execute(ledger, batch, cli, config, tasks, entries, status, evidence):
    history = ledger.reports()
    pending = groups(batch, scored(ledger))
    remaining = sum(map(len, pending))
    previous = len(ledger.attempts())
    before = get_quota(cli)
    estimate = forecast(history, remaining)
    report = dict(batch=batch, started_at_utc=now(), status="abnormal_stop", workers=WORKERS,
                  signature=RUN.name, usage_before=before, forecast_fraction=estimate)
    seen = {b["record"]["session_sha256"] for _, b in ledger.attempts()}
    seen.add(read_json(ORIGIN / "report/parent_incident.json")["session_sha256"])

    def perform(seq):
        worker = WorkerLedger(DB)
        with closing(worker.db):
            return run_one(run_dir=RUN, workspace=WORK, cli=cli, config=config, entries=entries,
                           ledger=worker, batch=batch, seq=seq, task=tasks[seq-1], seen=seen)

    start = time.monotonic()
    try:
        if remaining and any(before[k]["remaining_fraction"] < estimate[k]+reserve
                             for k, reserve in (("weekly", WEEK_RESERVE), ("5h", SHORT_RESERVE))):
            report["status"] = "wait_for_quota"
        else:
            if batch == 2 and not (RUN / "report/server_gate.json").exists():
                require(not any(s > 44 for s in scored(ledger)), "Missing server gate")
                status.write("server_gate", batch)
                dispatch([p for p in pending if p[0] <= 44], perform)
                if {43, 44} <= scored(ledger).keys():
                    _, counts = inspect(ledger, *evidence, tasks, 44)
                    require(counts["successful_high_reads"] == 88, "First pair read gate failed")
                    export(RUN / "report/server_gate.json", {"passed": True, "counts": counts, "seq": [43, 44]})
            if batch > 2 or (RUN / "report/server_gate.json").exists():
                status.write("running_batch", batch, "Up to four questions concurrently")
                dispatch(groups(batch, scored(ledger)), perform)
            states = {s for (s,) in ledger.db.execute(
                "SELECT disposition FROM attempts ORDER BY rowid LIMIT -1 OFFSET ?", (previous,))}
            require(states <= {"scored", "quota", "network", "protocol_halt"}, "Unknown session state")
            report["status"] = next((s for s in ("protocol_halt", "quota", "network") if s in states), "complete")
    finally:
        done = scored(ledger)
        left = sum(groups(batch, done), [])
        report.update(remaining_sessions=len(left), new_sessions=len(ledger.attempts())-previous,
                      next_execution_seq=left[0] if left else None, finished_at_utc=now(),
                      wall_seconds=round(time.monotonic()-start, 3))
        if report["status"] == "complete" and left:
            report["status"] = "abnormal_stop"
        report["usage_after"] = get_quota(cli)
        index = ledger.save_report(report)
        export(RUN / f"report/batch_{batch:02d}_invocation_{index:02d}.json", report)
        print(f"Batch {batch}: {report['status']}, {len(done)}/280", flush=True)
    if report["status"] == "complete":
        results = [r for r in done.values() if r["batch"] == batch]
        require(len(results) == 28, "Incomplete batch")
        export(RUN / f"output/batch_{batch:02d}_predictions.jsonl", results)
    return report


def check(ledger):
    manifest = read_json(RUN / "report/preflight_inputs.json")
    require(read_json(RUN / "report/server_ready.json")["preflight"] == sha256_json(manifest)
            and manifest["server"]["entry_sha256"] == sha256_file(Path(__file__))
            and manifest["recovery"]["source_hashes"] == runtime_hashes()
            and sha256_file(RUN / "input/anon_inputs.json") == manifest["anon_inputs_sha256"]
            and sha256_file(SCHEDULE_PATH) == manifest["schedule_file_sha256"], "Snapshot drift")
    require(not ledger.db.execute("SELECT 1 FROM attempts WHERE disposition IS NULL OR disposition NOT IN "
                                  "('network','quota','scored')").fetchone(), "Unresolved or stopped attempt")
    historical, _ = source_records()
    require(ledger.db.execute("SELECT * FROM attempts WHERE seq<=42 ORDER BY seq,ordinal").fetchall() == historical,
            "Windows results changed")
    sessions = [b["record"]["session_sha256"] for _, b in ledger.attempts() if b["record"]["session_sha256"]]
    require(len(sessions) == len(set(sessions)), "Repeated session identifier")
    require(len(scored(ledger)) == sum(d == "scored" for d, _ in ledger.attempts()), "Repeated answer")
    return manifest


def configure_cli():
    require(sys.platform == "linux", "Linux profile only")
    executable = BASE / "binaries/agy"
    require(sha256_file(executable) == LINUX, "Linux binary drift")
    # Same private server network configuration as the installed agy launcher.
    sys.path.insert(0, "/data/shangguanrz/.config/rl-judge-20261215")
    from service import configure
    configure()
    os.environ["PATH"] = str(executable.parent) + os.pathsep + os.environ["PATH"]
    cli = resolve_agy_cli()
    require(cli["executable_path"] == str(executable) and cli["version"] == "1.6.4" and cli["sha256"] == LINUX,
            "CLI fingerprint mismatch")
    return cli


def run(status):
    ledger = Ledger(DB)
    manifest = check(ledger)
    review, rows, pairs, tasks, summary = official()
    entries = read_json(RUN / "input/anon_inputs.json")
    cli = configure_cli()
    config = dict(signature=RUN.name, model=MODEL_ID, cli_version=cli["version"], cli_sha256=LINUX,
                  cli_flags=CLI_FLAGS, reasoning_tier="high", timeout_seconds=TIMEOUT,
                  model_workspace_id=WORK.name, code_sha256=runtime_hashes(), profile=manifest["server"],
                  preflight_inputs_sha256=sha256_file(RUN / "report/preflight_inputs.json"),
                  preflight_tests_sha256=sha256_file(RUN / "report/preflight_tests.txt"),
                  preflight_prompt_settings_sha256=sha256_file(RUN / "report/preflight_prompts_permissions.json"))
    ledger.bind(sha256_json(config))
    export(RUN / "report/run_config.json", config)
    retries = 0
    while True:
        check(ledger)
        reports = ledger.reports()
        completed = [r["batch"] for r in reports if r["status"] == "complete"]
        batch = len(completed)+1
        require(completed == list(range(1, batch)), "Batch gap")
        if batch > 10:
            break
        last = reports[-1]
        if last["status"] in ("wait_for_quota", "quota"):
            target = quota_reset(last, reports, datetime.fromisoformat(last["finished_at_utc"]))
            if target > datetime.now(timezone.utc):
                status.write("waiting_quota", batch, next_eligible_utc=target.isoformat())
                wait_until(target)
        require(sha256_file(Path(cli["executable_path"])) == LINUX, "Binary changed")
        report = execute(ledger, batch, cli, config, tasks, entries, status, (review, rows))
        state = report["status"]
        if state == "network":
            if retries >= len(RETRY_DELAYS):
                status.write("network_paused", batch)
                return 3
            target = datetime.now(timezone.utc)+timedelta(seconds=RETRY_DELAYS[retries])
            retries += 1
            status.write("waiting_network", batch, next_eligible_utc=target.isoformat())
            wait_until(target)
        elif state in ("wait_for_quota", "quota", "complete"):
            retries = 0
        else:
            status.write("protocol_halt", batch, state)
            return 2
    status.write("auditing_final", 10)
    answers, counts = inspect(ledger, review, rows, tasks, 280)
    require(counts["successful_high_reads"] == 560, "Read count drift")
    summary.update(run=counts, scores=review.summarize(rows, pairs, answers), quota_batches=review.review_quota(RUN, 10),
                   server=manifest["server"], recovery=manifest["recovery"])
    export(RUN / "report/independent_review_final.json", summary)
    from human_pairs20_report import publish, cost
    analysis = RUN / "analysis"
    if not analysis.exists():
        publish(RUN, BASE / "snapshot", analysis)
    verify_report_agreement(RUN, analysis)
    records = scored(ledger)
    segments = {label: {arm: cost([r for i, r in records.items() if lo <= i <= hi and r["arm"] == arm])
                        for arm in "AC"} for label, lo, hi in (
                            ("windows_initial", 1, 36), ("windows_compact", 37, 42),
                            ("linux_gate", 43, 44), ("linux_parallel", 45, 280))}
    export(analysis / "timing_by_profile.json", segments)
    status.write("complete", 10, "42 inherited, 238 server sessions. Independently scored.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "status"))
    action = parser.parse_args().action
    os.umask(0o077)
    if action == "prepare":
        prepare()
        return 0
    require(DB.is_file(), "Missing ledger")
    if action == "status":
        with closing(sqlite3.connect(DB.as_uri()+"?mode=ro", uri=True)) as db:
            print("Scored:", db.execute("SELECT count(distinct seq) FROM attempts WHERE disposition='scored'").fetchone()[0])
            print("Unresolved:", db.execute("SELECT seq FROM attempts WHERE disposition IS NULL ORDER BY seq").fetchall())
        log = RUN / "report/supervisor_status.jsonl"
        print(log.read_text().splitlines()[-1] if log.exists() else "prepared")
        return 0
    with single_instance(RUN):
        status = Status(RUN)
        try:
            return run(status)
        except Exception as exc:
            status.write("server_stopped", detail=type(exc).__name__)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
