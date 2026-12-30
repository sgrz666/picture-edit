"""Audit two confirmed transport failures. Retain the original ledger and immutable run config."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import human100_b as b
from human_pairs20_inputs import require, read_json
from human_pairs20_runner import Ledger, export
from human_pairs20_supervisor import single_instance, Status

ORIGINAL = b.DB
PREFIX = "7a0be06c9034612b27ce8f2e59bdb47e21df3bafb381e828c0f56655ad032849"
LOGS = {
    276: ("190429","4827d66d64de9247c566c79c32ea396d16cbcd3871b2ba7f9a9c8ba9f0ab5a87","agent executor error: generating and executing: request failed:"),
    278: ("190436","4a3a25fabd9c0bec9dbd86140f72beb74e23ca57de7239b722b8b548d82cc38d","Not sending user message: Eligibility check failed:"),
}
CHILD = ORIGINAL.with_name("network_resume.sqlite")


def history():
    require(b.sha256_file(ORIGINAL)==PREFIX,"Different interruption")
    with closing(sqlite3.connect(ORIGINAL.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        attempts=db.execute("SELECT * FROM attempts ORDER BY rowid").fetchall()
        reports=db.execute("SELECT * FROM batches ORDER BY rowid").fetchall()
        sha=db.execute("SELECT sha FROM config").fetchone()[0]
    require(b.sha256_json(read_json(b.RUN/"report/run_config.json"))==sha,"Config drift")
    require(len(attempts)==109 and len(reports)==7,"Wrong boundary")
    rows=[]
    for batch,n,ordinal,stamp,state,blob in attempts:
        require(ordinal==1 and state==("protocol_halt" if n in LOGS else "network" if n in (273,277) else "scored"),
                "Unexpected state")
        if n in LOGS:
            data=json.loads(blob)
            r=data["record"]
            stamp_log,digest,signal=LOGS[n]
            log=Path.home()/".gemini/antigravity-cli/log"/f"cli-20261230_{stamp_log}.log"
            require(b.sha256_file(log)==digest,"Changed diagnostic")
            text=log.read_text(encoding="utf8",errors="replace")
            require(f"workspaceDirs=[{b.WORK/r['workspace_id']}]" in text and
                    any(signal in line and "EOF" in line for line in text.splitlines()), "No transport proof")
            end=data["events"][-1]["result"]
            require(end["status"]=="ERROR" and end["response_len"]==0 and not end["denied_actions"]
                    and not r["raw_response_text"] and not r["final_answer"] and not r["security_violation"]
                    and not r["malformed_stream_lines"] and not r["extra_failures"]
                    and all(e["requested_media_resolution"]=="high" and not e["error"] for e in r["read_events"])
                    and r["observed_windows"]==([6] if n==276 else []), "Unsafe replay")
            # Record a reviewed disposition in the derived ledger only. The existing
            # per-attempt export and event stream are unchanged and still checked on resume.
            state="network"
        rows.append((batch,n,ordinal,stamp,state,blob))
    return sha,rows,reports


def select():
    require(b.h.WIN,"Windows only")
    b.DB=CHILD


def prepare():
    sha,rows,reports=history()
    if not CHILD.exists():
        ledger=Ledger(CHILD)
        with ledger.db:
            ledger.db.execute("INSERT INTO config VALUES (?)",(sha,))
            ledger.db.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?)",rows)
            ledger.db.executemany("INSERT INTO batches VALUES (?,?,?)",reports)
        ledger.db.close()
    with closing(sqlite3.connect(CHILD.as_uri()+"?mode=ro",uri=True)) as db:
        require(db.execute("SELECT * FROM attempts ORDER BY rowid LIMIT 109").fetchall()==rows,
                "Prior evidence mismatch")
    export(b.RUN/"report/reviewed_transport.json",
           dict(parent=PREFIX,retained=105,empty_responses=[273,276,277,278],
                diagnostics={str(n):list(v) for n,v in LOGS.items()},reviewed_as_network=[276,278]))


if __name__=="__main__":
    select()
    if sys.argv[1]=="run":
        with single_instance(b.RUN):
            prepare()
            status=Status(b.RUN)
            try:
                b.run(status)
            except Exception as exc:
                status.write("halted",detail=type(exc).__name__)
                raise
    elif sys.argv[1]=="status":
        with closing(sqlite3.connect(CHILD.as_uri()+"?mode=ro",uri=True)) as db:
            print(db.execute("SELECT disposition,count(*) FROM attempts GROUP BY disposition").fetchall())
        print((b.RUN/"report/supervisor_status.jsonl").read_text(encoding="utf8").splitlines()[-1])
