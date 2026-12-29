"""Complete the frozen human 100 subset. Windows owns batches 6-10, node01 owns 1-5."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

import human_pairs_server as s
from ac4_common import (DEFAULT_WORKSPACE_STORE, EXPECTED_CLI_SHA256, MODEL_ID, RUN_ROOT,
                        sha256_file, sha256_json, sha256_text)
from ac4_runner import resolve_agy_cli, stage_persistent_workspace, verify_workspace_unchanged
from human_pairs20_inputs import DATA, SNAPSHOT, load_official, schedule, require, read_json
from human_pairs20_runner import (CLI_FLAGS, Ledger, TIMEOUT, export, export_attempt, now, run_one)
from human_pairs20_supervisor import Status, single_instance, wait_until
from human_pairs20_resume import runtime_hashes, stage_examples
from crops import export_full_and_nine_crops

NAME = "人物100张补测60张-20261229T090400Z"
RUN = RUN_ROOT / "runs" / NAME
WIN = os.name == "nt"
HOST = "windows" if WIN else "server"
WORK = (DEFAULT_WORKSPACE_STORE if WIN else Path("/data/shangguanrz/vqa")) / ("p"+sha256_text(NAME+HOST)[:8])
DB = RUN / "output/ledger.sqlite"
OLD = RUN_ROOT / "runs/人物20对双机全量验收-20261229T085424Z"
OLD_SHA = "1b9f927265e2428eb48da24f69998985822a5f4f2da556ba1f2ef318430be590"
SOURCE = DATA / "human_ac4_100_public.json"
SOURCE_SHA = "b40486389c6e5082e2e719da252168a6acb4cb35c1d536f312f94369fb42f5e5"
LIMIT = 6 if WIN else 4
SNAP = SNAPSHOT if WIN else s.BASE / "snapshot"


def plan():
    require(sha256_file(SOURCE) == SOURCE_SHA, "Human subset drift")
    batches = read_json(SOURCE)["batches"]
    ids = sum(batches, [])
    paired = set(schedule()[1])
    require(len(ids) == len(set(ids)) == 100 and paired <= set(ids), "Sample coverage")
    tasks = {}
    for b, group in enumerate(batches, 1):
        extra = [i for i in group if i not in paired]
        require(len(extra) == 6, "Invalid split")
        slots = []
        for q in ("q1", "q2", "q3", "q4"):
            order = sorted(extra, key=lambda i: sha256_text(f"20261226|human60|{i}|{q}"))
            slots.extend((i, q, "AC" if n%2 == 0 else "CA") for n, i in enumerate(order))
        slots.sort(key=lambda x: sha256_text(f"20261226|human60|order|{x[0]}|{x[1]}"))
        for j, (i, q, arms) in enumerate(slots):
            for k, a in enumerate(arms):
                tasks[281+(b-1)*48+j*2+k] = (i, q, a)
    require(len(tasks) == len(set(tasks.values())) == 480, "Task overlap")
    return ids, tasks


def assigned(tasks, windows):
    return {n: k for n, k in tasks.items() if (n > 520) == windows}


def batch(seq):
    return (seq-281)//48+1


def prepare(tasks):
    require(not RUN.exists() and not WORK.exists(), "Existing run, use resume")
    ids = sorted({t[0] for t in tasks.values()})
    rows, shards = load_official(SNAP, ids)
    require(Counter(r["image_role"] for r in rows.values()) == {"artifact":15,"clean_reference":15},
            "Unbalanced host")
    RUN.mkdir(parents=True)
    WORK.mkdir(parents=True)
    (WORK / "runs").mkdir()
    entries = {}
    for aid, row in rows.items():
        require(not row["pair_id"] and row["q1_answer"] in ("no","yes"), "Unexpected eligibility")
        entry = entries[aid] = {"prompts": {k:row[k] for k in
                ("system_prompt","q1_prompt","q2_prompt","q3_prompt","q4_prompt")}, "assets":{"path_profile":"compact-v1"}}
        for field,src,folder,suffix in (("original","image","orig","orig"),("overlay","q3_overlay_image","q3_overlay","q3ov")):
            p = RUN / "input/assets" / aid / folder
            info = export_full_and_nine_crops(row[field], p, prefix=f"{aid}_{suffix}")
            entry["assets"][src] = dict(raw_sha256=info["raw_bytes_sha256"],full_png_sha256=info["full_sha256"],
                full_dimensions=[info["width"],info["height"]],
                window_sha256={i:v["sha256"] for i,v in info["windows"].items()},
                window_boxes={i:v["box"] for i,v in info["windows"].items()})
    export(RUN / "input/anon_inputs.json", entries)
    export(RUN / "report/samples.json",stage_examples(RUN,entries,WORK,ids[0]))
    export(RUN / "report/plan.json",tasks)
    export(RUN / "report/source.json",dict(shards=shards,subset=SOURCE_SHA,inputs=sha256_json(entries)))
    (RUN / "output").mkdir()
    Ledger(DB).db.close()
    print("Prepared 30 images, 240 sessions",flush=True)


class Reservation(s.WorkerLedger):
    def begin(self,b,seq):
        require(281<=seq<=760 and (seq>520)==WIN and b==batch(seq), "Assignment violation")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            last=self.db.execute("SELECT ordinal,disposition FROM attempts WHERE seq=? ORDER BY ordinal DESC LIMIT 1",
                                 (seq,)).fetchone()
            require(not last or last[1] in ("quota","network"),"Already reserved")
            if seq%2==0:
                require(self.db.execute("SELECT 1 FROM attempts WHERE seq=? AND disposition='scored'",(seq-1,)).fetchone(),
                        "Missing first arm")
            ordinal=1 if not last else last[0]+1
            self.db.execute("INSERT INTO attempts VALUES(?,?,?,?,NULL,NULL)",(b,seq,ordinal,now()))
        return ordinal


def next_wave(tasks,done,limit):
    first = next((n for n in tasks if n not in done),None)
    if first is None:
        return []
    pairs = []
    for n in range(first-(first%2==0),761,2):
        if n not in tasks or batch(n)!=batch(first):
            break
        todo=[x for x in (n,n+1) if x not in done]
        if todo:
            pairs.append(todo)
        if len(pairs)==limit:
            break
    return pairs


def run(tasks,status):
    cli = resolve_agy_cli() if WIN else s.configure_cli()
    expected=EXPECTED_CLI_SHA256 if WIN else s.LINUX
    require(cli["version"]=="1.6.4" and cli["sha256"]==expected,"CLI drift")
    manifest=read_json(RUN/"report/source.json")
    entries=read_json(RUN/"input/anon_inputs.json")
    require(sha256_json(entries)==manifest["inputs"] and
            sha256_json(tasks)==sha256_json({int(k):v for k,v in read_json(RUN/"report/plan.json").items()}),
            "Input drift")
    config=dict(signature=NAME+"-"+HOST,host=HOST,model=MODEL_ID,cli_version="1.6.4",cli_sha256=expected,
                cli_flags=CLI_FLAGS,timeout_seconds=TIMEOUT,model_workspace_id=WORK.name,workers=LIMIT,
                code=runtime_hashes(),entry=sha256_file(Path(__file__)),inputs=manifest,plan=sha256_json(tasks))
    ledger=Ledger(DB)
    ledger.bind(sha256_json(config))
    export(RUN/"report/run_config.json",config)
    require(not ledger.db.execute("SELECT 1 FROM attempts WHERE disposition IS NULL OR disposition NOT IN "
                                  "('network','quota','scored')").fetchone(), "Unresolved attempt")
    seen=set()
    for _,bundle in ledger.attempts():
        export_attempt(RUN,bundle)
        seen.add(bundle["record"]["session_sha256"])
    s.WORKERS=LIMIT
    errors=0
    while True:
        done=s.scored(ledger)
        if len(done)==240:
            break
        require(sha256_file(Path(cli["executable_path"]))==expected,"CLI changed")
        status.write("checking_quota",detail=f"{len(done)}/240")
        before=s.get_quota(cli)
        # Keep 3% of the short window, 5% of the week. Scale the last wave to available capacity.
        cap=min(int((before[k]["remaining_fraction"]-reserve)/unit)
                for k,reserve,unit in (("5h",.03,.009),("weekly",.05,.0025)))
        if cap<2:
            resets=[datetime.fromisoformat(before[k]["reset_time"].replace("Z","+00:00"))
                    for k,t in (("5h",.048),("weekly",.055)) if before[k]["remaining_fraction"]<=t]
            target=max(datetime.now(timezone.utc)+timedelta(seconds=90),max(resets)+timedelta(seconds=20))
            status.write("waiting_quota",detail=f"{len(done)}/240",next_eligible_utc=target.isoformat())
            wait_until(target)
            continue
        count=min(2*LIMIT, cap//2)
        pairs=next_wave(tasks,done,count)
        b=batch(pairs[0][0])
        status.write("running",b,f"{len(done)}/240")
        for n in sum(pairs,[]):
            i,q,a=tasks[n]
            t=stage_persistent_workspace(ws_parent_dir=WORK/"runs",canonical_root=RUN/"input/assets",
                run_signature=config["signature"],anon_id=i,question_id=q,arm=a,asset_meta=entries[i]["assets"],
                prompts_entry=entries[i]["prompts"],require_high_resolution=True)
            verify_workspace_unchanged(t["ws_dir"],t["file_hashes"])
        def perform(n):
            worker=Reservation(DB)
            with closing(worker.db):
                return run_one(run_dir=RUN,workspace=WORK,cli=cli,config=config,entries=entries,ledger=worker,
                               batch=b,seq=n,task=tasks[n],seen=seen)
        prev=len(ledger.attempts())
        start=now()
        s.dispatch(pairs,perform)
        after=s.get_quota(cli)
        states=[r[0] for r in ledger.db.execute("SELECT disposition FROM attempts ORDER BY rowid LIMIT -1 OFFSET ?",(prev,))]
        report=dict(batch=b,usage_before=before,usage_after=after,started=start,finished=now(),seqs=pairs,states=states)
        idx=ledger.save_report(report)
        export(RUN/f"report/batch_{b:02d}_{idx:03d}.json",report)
        require(states and set(states)<={"scored","quota","network"},"Protocol halt")
        sessions=[x["record"]["session_sha256"] for _,x in ledger.attempts() if x["record"]["session_sha256"]]
        require(len(set(sessions))==len(sessions),"Duplicate session")
        if "quota" in states:
            reset=min(datetime.fromisoformat(after[k]["reset_time"].replace("Z","+00:00"))
                      for k in ("5h","weekly") if after[k]["reset_time"])
            target=max(datetime.now(timezone.utc)+timedelta(seconds=120), reset+timedelta(seconds=20))
            status.write("waiting_quota",b,next_eligible_utc=target.isoformat())
            wait_until(target)
        elif "network" in states:
            errors+=1
            require(errors<=3,"Network retry limit")
            time.sleep(30*errors)
        else:
            errors=0
    require(set(done)==set(tasks),"Coverage mismatch")
    export(RUN/"report/completed.json",dict(host=HOST,config=config,attempts=ledger.attempts(),quota=ledger.reports()))
    status.write("complete",detail="240 scored")


if __name__=="__main__":
    os.umask(0o077)
    local=assigned(plan()[1],WIN)
    if sys.argv[1]=="prepare":
        prepare(local)
    elif sys.argv[1]=="run":
        require(DB.is_file(),"Run prepare first")
        with single_instance(RUN):
            status=Status(RUN)
            try:
                run(local,status)
            except Exception as exc:
                status.write("halted",detail=str(exc)[:80])
                raise
    elif sys.argv[1]=="status":
        with closing(sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)) as db:
            print(db.execute("select disposition,count(*) from attempts group by disposition").fetchall())
        p=RUN/"report/supervisor_status.jsonl"
        if p.exists():
            print(p.read_text(encoding="utf-8").splitlines()[-1])
