"""Verify the B partition against official pixels and event traces before merging."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import human100_b as b
from human100_results import auditor, check_record
from human_pairs20_inputs import read_json, require, load_official
from ac4_common import sha256_file, sha256_json
from ac4_runner import verify_workspace_unchanged


def audit(partial=False):
    reviewed=set()
    if b.h.WIN:
        import human100_b_resume as resume
        if resume.CHILD.exists():
            resume.select()
            resume.prepare()
            reviewed=set(resume.LOGS)
    tasks=b.local_tasks()
    entries=b.inputs(tasks)
    rows,shards=load_official(b.h.SNAP,sorted(entries))
    review=auditor()
    config=read_json(b.RUN/"report/run_config.json")
    require(config["entry"]==sha256_file(Path(b.__file__)) and config["code"]==b.h.runtime_hashes()
            and config["shards"]==shards and config["plan_sha256"]==b.PLAN_SHA
            and config["host"]==b.HOST and config["cli_version"]=="1.6.4"
            and config["model"]==b.MODEL_ID and config["flags"]==b.CLI_FLAGS
            and config["cli_sha256"]==(b.EXPECTED_CLI_SHA256 if b.h.WIN else b.h.s.LINUX),
            "Runtime drift")
    with closing(sqlite3.connect(b.DB.as_uri()+"?mode=ro",uri=True,timeout=10)) as db:
        db.execute("BEGIN")
        require(db.execute("SELECT sha FROM config").fetchall()==[(sha256_json(config),)],"Ledger drift")
        data=db.execute("SELECT seq,ordinal,disposition,bundle FROM attempts ORDER BY seq,ordinal").fetchall()
        reports=[json.loads(r[0]) for r in db.execute("SELECT report FROM batches ORDER BY batch,invocation")]
    seen=set()
    got={}
    for n,ordinal,state,blob in data:
        if partial and not state:
            continue
        require(state in ("scored","network","quota") and n in tasks,"Unresolved attempt or wrong partition")
        item=json.loads(blob)
        r=item["record"]
        t=tasks[n]
        aid,q=t["aid"],t["q"]
        recorded="protocol_halt" if n in reviewed and ordinal==1 and state=="network" else state
        require(r["execution_seq"]==n and r["attempt"]==ordinal and r["disposition"]==recorded and
                (r["anon_id"],r["question_id"],r["arm"])==(aid,q,"B") and
                r["config_sha256"]==sha256_json(config) and r["run_signature"]==config["signature"],"Slot drift")
        if r["session_sha256"]:
            require(r["session_sha256"] not in seen,"Session reuse")
            seen.add(r["session_sha256"])
        if state!="scored":
            require(not r["security_violation"] and r["final_answer"] is None,"Invalid retry")
            continue
        require(n not in got and r["sequential_verified"],"Duplicate/unverified")
        session,files,windows=review.review_event_trace(item["events"],"B")
        require(windows==t["windows"]==r["observed_windows"] and session==r["session_sha256"],"Trace drift")
        require(files==["img_full.png",*(f"img_w{w}.png" for w in windows)],"Order drift")
        ws=b.WORK/r["workspace_id"]
        require(ws.resolve().parent==b.WORK and set(files)==set(r["file_hashes"]),"Workspace mismatch")
        verify_workspace_unchanged(ws,r["file_hashes"])
        settings=read_json(ws.with_suffix(".json"))
        require(settings["toolPermission"]=="request-review" and sha256_json(settings)==r["settings_sha256"]
                and settings["permissions"]["allow"]==[f"read_file({(ws/f).as_posix()})" for f in files],
                "Permission mismatch")
        require(b.sha256_text(b.fixed_prompt(aid,q,entries[aid],ws))==r["prompt_sha256"],"Prompt changed")
        check_record(r,rows[aid],review)
        raw=rows[aid]["overlay" if q=="q3" else "original"]
        for file,w,ev in zip(files,[None,*windows],r["read_events"],strict=True):
            require(ev["file_rel"]==file and ev["file_sha256"]==sha256_file(ws/file)
                    and ev["requested_media_resolution"]=="high" and ev["window_id"]==w
                    and ev["window_box"]==review.audit_pixels(raw,ws/file,w),"Incorrect pixels or resolution")
        got[n]=r
    if not partial:
        require(set(got)==set(tasks) and reports and all(x["usage_before"] and x["usage_after"] for x in reports),
                "Missing results or quota")
        require(sum(len(x["states"]) for x in reports)==len(data),"Missing quota evidence")
        require(read_json(b.RUN/"report/completed.json")["config"]==config,"No final evidence")
        path=b.RUN/"report"/f"{b.HOST}_verified.json"
        b.export(path,dict(config=config,records=list(got.values()),quota=reports))
        print(sha256_file(path))
    else:
        print("Verified",len(got),"B sessions",len(got)*3,"high reads")
    return list(got.values())


if __name__=="__main__":
    audit(partial="--partial" in sys.argv)
