"""Resume the audited SalArt 20-pair prefix in a fresh run; never mutate the stopped run."""
import argparse
import hashlib
from contextlib import closing
import importlib.util
import json
import os
from pathlib import Path
import re
import sqlite3

from ac4_common import DEFAULT_WORKSPACE_STORE, sha256_file, sha256_json, sha256_text, write_json
from ac4_runner import stage_persistent_workspace, verify_workspace_unchanged
from human_pairs20_inputs import SNAPSHOT, SCHEDULE_PATH, read_json, require, schedule
from human_pairs20_runner import Ledger, code_manifest, export, export_attempt
from human_pairs20_supervisor import Status, single_instance, supervise, verify_report_agreement

# Deliberately restrict this recovery to the independently checked, answerless incident.
PARENT_DB = "8d3fb0fcf80b6b74907eac95dcefec8b9a8b62142cc41a33a531b8b41f6661a4"
AUDITOR = "d8c2b9f8d09e910a6d1ceabcdb57f8cc158682d764ac8712edd9dd2d0def7f4b"
PREFIX = 36


def load_auditor(parent):
    path = Path(read_json(parent / "report/automation_config.json")["independent_review_script"])
    require(sha256_file(path) == AUDITOR, "Independent reviewer changed")
    spec = importlib.util.spec_from_file_location("review_pairs", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit


def read_parent(parent):
    path = parent / "output/ledger.sqlite"
    require(sha256_file(path) == PARENT_DB, "Unexpected or altered parent ledger")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as source:
        history = source.execute("SELECT batch,seq,ordinal,started,disposition,bundle FROM attempts ORDER BY seq,ordinal").fetchall()
        reports = source.execute("SELECT batch,invocation,report FROM batches ORDER BY batch,invocation").fetchall()
    require([r[1] for r in history] == list(range(1, PREFIX + 2)), "Unexpected stop point")
    require([r[4] for r in history] == ["scored"] * PREFIX + ["protocol_halt"], "Invalid prefix")
    require([json.loads(r[-1])["status"] for r in reports] == ["complete", "protocol_halt"], "Invalid batch history")
    for entry in history:
        bundle = json.loads(entry[-1])
        r = bundle["record"]
        require(r == read_json(parent / "output/attempts" / (r["run_id"] + ".json")), "Attempt file mismatch")
        log = (parent / r["event_log_relpath"]).read_text(encoding="utf-8")
        require(bundle["events"] == [json.loads(line) for line in log.splitlines()], "Event log mismatch")
    incident = json.loads(history[-1][-1])["record"]
    require(incident["execution_seq"] == 37 and incident["security_violation"]
            and not incident["raw_response_text"] and incident["final_answer"] is None
            and "cli_outside_workspace_access" in incident["failure_reason"], "Not the reviewed path incident")
    return history[:-1], reports, incident


def runtime_hashes():
    return {**code_manifest(), **{p.name: sha256_file(p) for p in Path(__file__).parent.glob("human_pairs20_*.py")}}


def stage_examples(run, entries, workspace, example):
    samples = []
    for q in ("q1", "q2", "q3", "q4"):
        for arm in "AC":
            t = stage_persistent_workspace(
                ws_parent_dir=workspace / "preflight", canonical_root=run / "input/assets",
                run_signature="preview_" + run.name, anon_id=example, question_id=q, arm=arm,
                asset_meta=entries[example]["assets"], prompts_entry=entries[example]["prompts"],
                require_high_resolution=True)
            ws = t["ws_dir"]
            verify_workspace_unchanged(ws, t["file_hashes"])
            prompt = t["prompt_text"].replace(ws.as_posix(), "<ISOLATED_WORKSPACE>")
            settings = json.loads(json.dumps(t["settings"]).replace(ws.as_posix(), "<ISOLATED_WORKSPACE>"))
            paths = {f"<ISOLATED_WORKSPACE>/{name}" for name in t["file_hashes"]}
            require(len(paths) == (1 if arm == "A" else 10)
                    and set(settings["permissions"]["allow"]) == {f"read_file({p})" for p in paths}
                    and all(prompt.count(p) == 1 for p in paths), "Path/permission mismatch")
            samples.append(dict(question_id=q, arm=arm, image_source=t["image_source"], files=t["file_hashes"],
                                prompt_sha256=sha256_text(prompt), prompt=prompt, settings=settings))
    return samples


def prepare_child(parent, run, transcript):
    require(parent.parent == run.parent and not run.exists(), "Use a fresh sibling run directory")
    tests = transcript.read_text(encoding="utf-8-sig")
    require(re.search(r"\d+ passed", tests) and "failed" not in tests, "Missing successful offline tests")
    history, reports, incident = read_parent(parent)
    audit = load_auditor(parent)
    rows, _, sessions, _ = audit.official_inputs()
    _, counts, _ = audit.review_scored(parent, rows, sessions, PREFIX)
    require(counts["scored"] == PREFIX and counts["successful_high_reads"] == 72, "Prefix not verified")
    batches, ids = schedule()
    require(sessions == sum(batches, []), "Official scheduling mismatch")
    manifest = read_json(parent / "report/preflight_inputs.json")
    entries_path = parent / "input/anon_inputs.json"
    require(manifest["schedule_file_sha256"] == sha256_file(SCHEDULE_PATH)
            and manifest["anon_inputs_sha256"] == sha256_file(entries_path), "Original input drift")
    entries = read_json(entries_path)
    require(set(entries) == set(ids), "Input coverage mismatch")
    workspace = DEFAULT_WORKSPACE_STORE / ("p" + sha256_text(run.as_posix())[:8])
    run.mkdir()
    workspace.mkdir()
    for aid in ids:
        entry = entries[aid]
        official = rows[aid]
        require(entry["prompts"] == {k: official[k] for k in
                ("system_prompt", "q1_prompt", "q2_prompt", "q3_prompt", "q4_prompt") if official[k]},
                f"Question mismatch {aid}")
        for source, folder, suffix in (("image", "orig", "orig"), ("q3_overlay_image", "q3_overlay", "q3ov")):
            info = entry["assets"][source]
            require(info["raw_sha256"] == hashlib.sha256(official[source]).hexdigest(), aid)
            dest = run / "input/assets" / aid / folder
            dest.mkdir(parents=True)
            for win in range(10):
                tail = f"w{win}" if win else "full"
                name = f"{aid}_{suffix}_{tail}.png"
                original = parent / "input/assets" / aid / folder / name
                digest = info["window_sha256"][str(win)] if win else info["full_png_sha256"]
                require(sha256_file(original) == digest, f"Asset mismatch {name}")
                os.link(original, dest / name)
        entry["assets"]["path_profile"] = "compact-v1"
    export(run / "input/anon_inputs.json", entries)
    examples = stage_examples(run, entries, workspace, sessions[PREFIX][0])
    sample_path = run / "report/preflight_prompts_permissions.json"
    write_json(sample_path, examples)
    require(read_json(sample_path) == examples, "Preflight examples did not round-trip")
    (run / "report/preflight_tests.txt").write_text(tests, encoding="utf-8")
    lineage = {"parent": parent.name, "parent_db_sha256": PARENT_DB,
               "parent_config_sha256": sha256_json(read_json(parent / "report/run_config.json")),
               "auditor_sha256": AUDITOR, "prefix_counts": counts, "retained": [1, PREFIX],
               "stopped_attempt": incident["run_id"], "stopped_session": incident["session_sha256"],
               "restart_seq": PREFIX + 1, "path_profile": "compact-v1", "source_hashes": runtime_hashes()}
    manifest.update(anon_inputs_sha256=sha256_file(run / "input/anon_inputs.json"),
                    run_workspace_id=workspace.name, recovery=lineage)
    export(run / "report/preflight_inputs.json", manifest)
    (run / "output").mkdir()
    ledger = Ledger(run / "output/ledger.sqlite")
    with ledger.db:
        ledger.db.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?)", history)
        ledger.db.executemany("INSERT INTO batches VALUES (?,?,?)", reports)
    for _, bundle in ledger.attempts():
        export_attempt(run, bundle)
    for batch, invocation, report in reports:
        export(run / f"report/batch_{batch:02d}_invocation_{invocation:02d}.json", json.loads(report))
    export(run / "output/batch_01_predictions.jsonl", [json.loads(r[-1])["record"] for r in history[:28]])
    export(run / "report/parent_incident.json", incident)
    export(run / "report/parent_first_slot_gate.json", read_json(parent / "report/first_slot_gate.json"))
    require(sha256_file(parent / "output/ledger.sqlite") == PARENT_DB, "Source changed")
    export(run / "report/resume_ready.json", {"manifest_sha256": sha256_json(manifest), "next": 37})
    print("Audited 36 sessions; prepared 244 pending, first S0242 q2 C.", flush=True)


def check_child(run):
    manifest = read_json(run / "report/preflight_inputs.json")
    lineage = manifest["recovery"]
    require(read_json(run / "report/resume_ready.json")["manifest_sha256"] == sha256_json(manifest)
            and lineage["source_hashes"] == runtime_hashes(), "Recovery manifest or source changed")
    parent = run.parent / lineage["parent"]
    history, _, incident = read_parent(parent)
    ledger = Ledger(run / "output/ledger.sqlite")
    require(ledger.db.execute("SELECT * FROM attempts WHERE seq<=? ORDER BY seq,ordinal",
                              (PREFIX,)).fetchall() == history, "Imported records differ")
    require(not ledger.db.execute("SELECT seq FROM attempts WHERE disposition IS NULL").fetchall(),
            "Unresolved response in ledger")
    seen = {incident["session_sha256"]}
    scores = []
    for state, bundle in ledger.attempts():
        require(state in ("scored", "quota", "network"), "Stopped run requires review, do not restart")
        r = bundle["record"]
        if r["session_sha256"]:
            require(r["session_sha256"] not in seen, "Repeated session")
            seen.add(r["session_sha256"])
        if state == "scored":
            scores.append(r["execution_seq"])
    require(scores == list(range(1, len(scores) + 1)), "Results are not a consecutive prefix")
    return parent, ledger, manifest


def final_review(run, status):
    from human_pairs20_report import publish
    parent, ledger, manifest = check_child(run)
    audit = load_auditor(parent)
    rows, pairs, sessions, summary = audit.official_inputs()
    answers, counts, _ = audit.review_scored(parent, rows, sessions, PREFIX)
    config = read_json(run / "report/run_config.json")
    config_hash = sha256_json(config)
    root = DEFAULT_WORKSPACE_STORE / manifest["run_workspace_id"] / "runs"
    workspaces = set()
    for state, bundle in ledger.attempts():
        r, events = bundle["record"], bundle["events"]
        seq = r["execution_seq"]
        if seq <= PREFIX or state != "scored":
            continue
        key = (r["anon_id"], r["question_id"], r["arm"])
        aid, q, arm = key
        require(key == sessions[seq-1] and key not in answers and r["run_signature"] == run.name
                and r["config_sha256"] == config_hash, "Order, record identity or signature mismatch")
        session, files, windows = audit.review_event_trace(events, arm)
        require(r["session_sha256"] == session and r["observed_windows"] == windows, "Trace mismatch")
        src = "q3_overlay_image" if q == "q3" else "image"
        require(r["image_source"] == src and sha256_text(rows[aid][q + "_prompt"]) == r["question_prompt_sha256"]
                and sha256_text(rows[aid]["system_prompt"]) == r["system_prompt_sha256"]
                and hashlib.sha256(rows[aid][src]).hexdigest() == r["source_image_sha256"], "Input mismatch")
        ws = root / r["workspace_id"]
        require(ws.parent == root and ws not in workspaces, "Workspace mismatch")
        workspaces.add(ws)
        verify_workspace_unchanged(ws, r["file_hashes"])
        settings = read_json(ws.with_suffix(".json"))
        allowed = {f"read_file({(ws / filename).as_posix()})" for filename in r["file_hashes"]}
        require(sha256_json(settings) == r["settings_sha256"] and settings["toolPermission"] == "request-review"
                and allowed == set(settings["permissions"]["allow"]) and len(allowed) == (1 if arm == "A" else 10),
                "Permissions mismatch")
        for file, w, read in zip(files, [None, *windows], r["read_events"], strict=True):
            require(read["file_sha256"] == sha256_file(ws / file)
                    and read["window_box"] == audit.audit_pixels(rows[aid][src], ws / file, w), "Pixel mismatch")
        choice = audit.parse_raw_choice(r["raw_response_text"], q)
        require(choice == r["final_answer"] and r["is_valid"] == (choice is not None), "Answer mismatch")
        answers[key] = choice
        counts["scored"] += 1
        counts[arm + "_sessions"] += 1
        counts["successful_high_reads"] += len(files)
    require(list(answers) == sessions and counts["successful_high_reads"] == 560, "Incomplete final coverage")
    summary.update(run=counts, scores=audit.summarize(rows, pairs, answers),
                   quota_batches=audit.review_quota(run, 10), recovery=manifest["recovery"])
    export(run / "report/independent_review_final.json", summary)
    result = run / "analysis"
    if not result.exists():
        publish(run, SNAPSHOT, result)
    verify_report_agreement(run, result)
    status.write("complete", 10, "280 sessions, 560 successful reads; 36 inherited, 244 new")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-from", type=Path)
    mode.add_argument("--continue-run", action="store_true")
    parser.add_argument("--tests", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.prepare_from:
        require(args.tests is not None, "Pass --tests with the offline transcript")
        prepare_child(args.prepare_from.resolve(), run, args.tests)
        return 0
    status = Status(run)
    with single_instance(run):
        try:
            check_child(run)
            status.write("resume_checked", detail="Preserving source signatures and original halt evidence")
            rc = supervise(run, DEFAULT_WORKSPACE_STORE, status)
            if rc:
                return rc
            status.write("auditing_final", 10)
            final_review(run, status)
            return 0
        except Exception as exc:
            status.write("recovery_stopped", detail=type(exc).__name__)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
