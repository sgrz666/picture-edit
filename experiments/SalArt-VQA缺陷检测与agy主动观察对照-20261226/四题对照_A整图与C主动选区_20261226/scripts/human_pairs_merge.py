"""Read-only snapshots of completed batches and joint scoring against official Parquet."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys

import human_pairs_server as srv
from human_pairs_split import LOCAL, PARENT, GUARD
from ac4_common import (DEFAULT_WORKSPACE_STORE, EXPECTED_CLI_SHA256, MODEL_ID,
                        sha256_bytes, sha256_file, sha256_json, sha256_text)
from ac4_runner import verify_workspace_unchanged
from human_pairs20_inputs import SNAPSHOT, read_json, require
from human_pairs20_report import cost, publish
from human_pairs20_resume import load_auditor
from human_pairs20_runner import CLI_FLAGS, Ledger, export, export_attempt
from human_pairs20_supervisor import verify_report_agreement


def snapshot(root, start, end):
    require(1 <= start <= end <= 10, "Invalid snapshot range")
    path = root / "output/ledger.sqlite"
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True, timeout=20)) as db:
        db.execute("BEGIN")
        if start == 1:
            require(end <= 5 and db.execute("SELECT 1 FROM sqlite_master WHERE sql=?", (GUARD,)).fetchone(),
                    "Missing server split boundary")
        else:
            require(start == 6 and not db.execute("SELECT 1 FROM attempts WHERE seq<=140").fetchone(),
                    "Local scope mismatch")
        reports = db.execute("SELECT * FROM batches WHERE batch BETWEEN ? AND ? ORDER BY batch,invocation",
                             (start, end)).fetchall()
        attempts = db.execute("SELECT * FROM attempts WHERE batch BETWEEN ? AND ? ORDER BY seq,ordinal",
                              (start, end)).fetchall()
        config = read_json(root / "report/run_config.json")
        require(db.execute("SELECT sha FROM config").fetchall() == [(sha256_json(config),)], "Config mismatch")
    expected = list(range((start-1)*28+1, end*28+1))
    require([r[1] for r in attempts if r[4] == "scored"] == expected, "Incomplete or duplicate answers")
    require(all(r[4] in ("scored", "network", "quota") and r[5] and r[0] == (r[1]-1)//28+1 for r in attempts),
            "Stopped, unresolved or misassigned attempt")
    for b in range(start, end+1):
        invocations = [json.loads(data) for batch, _, data in reports if batch == b]
        require(invocations and invocations[-1]["status"] == "complete"
                and invocations[-1].get("usage_before") and invocations[-1].get("usage_after"),
                f"Batch {b} has no final quota snapshot")
        published = [json.loads(line) for line in
                     (root / f"output/batch_{b:02d}_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        require(published == [json.loads(row[5])["record"] for row in attempts if row[0] == b and row[4] == "scored"],
                "Batch export drift")
    return {"attempts": attempts, "reports": reports, "config": config, "start": start, "end": end}


class FrozenAttempts:
    def __init__(self, part):
        self.part = part

    def attempts(self):
        return [(r[4], json.loads(r[5])) for r in self.part["attempts"]]


def server(end):
    require(sys.platform == "linux", "Run on node01")
    part = snapshot(srv.RUN, 1, end)
    review, rows, _, tasks, _ = srv.official()
    _, counts = srv.inspect(FrozenAttempts(part), review, rows, tasks, 28*end)
    require(counts["successful_high_reads"] == end*56, "Read count drift")
    part.update(counts=counts, quota=review.review_quota(srv.RUN, end),
                split=read_json(srv.RUN / "report/split.json"))
    path = srv.RUN / f"report/verified_through_{end:02d}.json"
    export(path, part)
    print(sha256_file(path), path.name, counts)


def verify(parts, review, rows, tasks):
    configs = [read_json(next(PARENT.parent.glob("*T112217Z/report/run_config.json"))),
               read_json(PARENT / "report/run_config.json"), parts[0]["config"]]
    if len(parts) == 2:
        configs.append(parts[1]["config"])
    for i, config in enumerate(configs):
        require(config["model"] == MODEL_ID and config["cli_version"] == "1.6.4"
                and config["cli_sha256"] == (srv.LINUX if i == 2 else EXPECTED_CLI_SHA256)
                and config["cli_flags"] == CLI_FLAGS and config["timeout_seconds"] == 300, "CLI policy drift")
    seen = {read_json(PARENT / "report/parent_incident.json")["session_sha256"]}
    answers, reads = {}, 0
    for part in parts:
        expected = list(range((part["start"]-1)*28+1, part["end"]*28+1))
        require([r[1] for r in part["attempts"] if r[4] == "scored"] == expected, "Selection gap")
        for batch, seq, ordinal, started, state, data in part["attempts"]:
            bundle = json.loads(data)
            r, events = bundle["record"], bundle["events"]
            key = aid, q, arm = (r["anon_id"], r["question_id"], r["arm"])
            index = 0 if seq <= 36 else 1 if seq <= 42 else 2 if seq <= 140 else 3
            config = configs[index]
            require(r["execution_seq"] == seq and r["batch"] == batch == (seq-1)//28+1 and key == tasks[seq-1]
                    and r["attempt"] == ordinal and r["run_signature"] == config["signature"]
                    and r["config_sha256"] == sha256_json(config) and r["disposition"] == state, "Identity drift")
            session = r["session_sha256"]
            if session:
                require(session not in seen, "Duplicate session across machines")
                seen.add(session)
            if state in srv.RETRYABLE:
                require(not r["final_answer"] and not r["security_violation"], "Invalid retry")
                continue
            require(state == "scored" and key not in answers and r["sequential_verified"], "Unverified result")
            sid, files, windows = review.review_event_trace(events, arm)
            src = "q3_overlay_image" if q == "q3" else "image"
            require(sid == session and r["observed_windows"] == windows and r["image_source"] == src
                    and r["source_image_sha256"] == sha256_bytes(rows[aid][src])
                    and r["system_prompt_sha256"] == sha256_text(rows[aid]["system_prompt"])
                    and r["question_prompt_sha256"] == sha256_text(rows[aid][q+"_prompt"]), "Input or trace drift")
            if index != 2:
                base = DEFAULT_WORKSPACE_STORE / config["model_workspace_id"] / "runs"
                ws = base / r["workspace_id"]
                require(ws.resolve().parent == base.resolve(), "Wrong workspace")
                settings = read_json(ws / "settings.json" if index == 0 else ws.with_suffix(".json"))
                if index == 0:
                    ws = ws / "ws"
                verify_workspace_unchanged(ws, r["file_hashes"])
                allow = {f"read_file({(ws / fn).as_posix()})" for fn in r["file_hashes"]}
                require(settings["toolPermission"] == "request-review" and len(allow) == (1 if arm == "A" else 10)
                        and set(settings["permissions"]["allow"]) == allow
                        and sha256_json(settings) == r["settings_sha256"], "Permission mismatch")
                export_attempt(PARENT if index < 2 else LOCAL, bundle)
            for name, w, ev in zip(files, [None, *windows], r["read_events"], strict=True):
                p = srv.asset(PARENT, aid, src, w) if index == 2 else ws / name
                require(ev["file_rel"] == name and ev["window_id"] == w and
                        ev["file_sha256"] == sha256_file(p) == r["file_hashes"][name] and
                        ev["requested_media_resolution"] == "high" and ev["state"] == "DONE" and not ev["error"]
                        and ev["window_box"] == review.audit_pixels(rows[aid][src], p, w), "Read drift")
            choice = review.parse_raw_choice(r["raw_response_text"], q)
            require(choice == r["final_answer"] and r["is_valid"] == (choice is not None), "Parsed choice differs")
            answers[key] = choice
            reads += len(files)
    require(reads == 2*len(answers), "Read count mismatch")
    return answers, reads


def merge(server_path, sha, local_end):
    require(sha256_file(server_path) == sha, "Transfer mismatch")
    remote = read_json(server_path)
    require(remote["split"] == read_json(LOCAL / "report/split.json") and remote["start"] == 1
            and 1 <= remote["end"] <= 5 and remote["counts"]["scored"] == remote["end"]*28,
            "Server proof mismatch")
    parts = [remote]
    if local_end >= 6:
        parts.append(snapshot(LOCAL, 6, local_end))
    audit = load_auditor(next(PARENT.parent.glob("*T112217Z")))
    rows, pairs, tasks, summary = audit.official_inputs()
    answers, reads = verify(parts, audit, rows, tasks)
    used = {aid for aid, _, _ in answers}
    selected = {pid: sides for pid, sides in pairs.items() if set(sides.values()) <= used}
    require(len(selected)*14 == len(answers), "Split scene pair")
    complete = len(answers) == 280
    label = "全量验收" if complete else "阶段验收"
    run = LOCAL.parent / (f"人物20对双机{label}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    run.mkdir()
    (run / "output").mkdir()
    ledger = Ledger(run / "output/ledger.sqlite")
    ledger.bind(sha256_json([part["config"] for part in parts]))
    for part in parts:
        with ledger.db:
            ledger.db.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?)", part["attempts"])
            ledger.db.executemany("INSERT INTO batches VALUES (?,?,?)", part["reports"])
        for b, i, data in part["reports"]:
            export(run / f"report/batch_{b:02d}_invocation_{i:02d}.json", json.loads(data))
    for _, bundle in ledger.attempts():
        export_attempt(run, bundle)
    for aid in used:
        for p in (PARENT / "input/assets" / aid).rglob("*.png"):
            target = run / p.relative_to(PARENT)
            target.parent.mkdir(exist_ok=True, parents=True)
            os.link(p, target)
    summary.update(run={"scored": len(answers), "successful_high_reads": reads, "pairs": len(selected)},
                   scores=audit.summarize(rows, selected, answers), split=remote["split"],
                   origin_gap=srv.INCIDENT, server_snapshot_sha256=sha,
                   quota_batches=audit.review_quota(run, 10) if complete else remote["quota"])
    evidence = "independent_review_final" if complete else "independent_review_partial"
    export(run / f"report/{evidence}.json", summary)
    report = run / "analysis"
    publish(run, SNAPSHOT, report)
    metrics = read_json(report / "metrics.json")
    q4 = metrics["q4_paired"]
    require(metrics["sessions"] == len(answers) and q4["pairs"] == len(selected)
            and all(q4[a] == summary["scores"][a]["pair_q4_both_correct"] for a in "AC")
            and abs(q4["delta_pp"]-summary["scores"]["q4_pair_delta_pp"]) < 1e-9, "Paired scores differ")
    if complete:
        verify_report_agreement(run, report)
    segments = {}
    for label, lo, hi in (("windows_initial", 1, 36), ("windows_short", 37, 42), ("linux_gate", 43, 44),
                          ("linux_parallel", 45, 140), ("windows_parallel", 141, 280)):
        records = [r for seq, r in srv.scored(ledger).items() if lo <= seq <= hi]
        if records:
            segments[label] = {arm: cost([r for r in records if r["arm"] == arm]) for arm in "AC"}
    export(report / "timing_by_profile.json", segments)
    print(run, summary["run"], q4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-server", type=int, choices=range(1, 6))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--local-through", type=int, default=5, choices=range(5, 11))
    args = parser.parse_args()
    if args.export_server:
        server(args.export_server)
    else:
        require(args.snapshot and args.sha256, "Pass the authenticated node01 snapshot and its SHA256")
        merge(args.snapshot, args.sha256, args.local_through)
