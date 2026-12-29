"""Resume only the two audited human100 ledgers, with an unchanged prompt and corrected label check."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

import human100 as h
from ac4_prompts import build_ac4_prompt
from human_pairs20_inputs import require, read_json
from human_pairs20_runner import export

PARENT = h.RUN
CHILD = PARENT.parent / "人物100张补测60张词界续跑-20261229T142220Z"
PARENT_SHA = ("7c402693e9e268fc82e326cc5e00484da222f7b129dc7efa2a5c54f7dd6ab67b" if h.WIN else
              "8912c6c73b3a04d16725aacc03139bb7982e7d7bcf268f273ed33278abfc708a")
PREFIX = 36 if h.WIN else 64


def source():
    db=PARENT/"output/ledger.sqlite"
    require(h.sha256_file(db)==PARENT_SHA,"Parent changed")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)) as c:
        parent=read_json(PARENT/"report/run_config.json")
        require(c.execute("SELECT sha FROM config").fetchall()==[(h.sha256_json(parent),)],"Invalid parent config")
        rows=c.execute("SELECT * FROM attempts ORDER BY seq,ordinal").fetchall()
        reports=c.execute("SELECT * FROM batches ORDER BY batch,invocation").fetchall()
    tasks=h.assigned(h.plan()[1],h.WIN)
    require([r[1] for r in rows]==list(tasks)[:PREFIX] and all(r[4]=="scored" for r in rows),"Unexpected stop")
    code=h.runtime_hashes()
    code["ac4_prompts.py"]="c3d7105f0e9be3b7586df194796531dc52f178ac23d3fea315b643b1adb4cc86"
    require(parent["code"]==code and parent["entry"]==h.sha256_file(Path(h.__file__))
            and parent["plan"]==h.sha256_json(tasks) and parent["model_workspace_id"]==h.WORK.name,
            "Unexpected parent runtime")
    for row in rows:
        item=json.loads(row[-1])
        r=item["record"]
        require(r["config_sha256"]==h.sha256_json(parent) and r["execution_seq"]==row[1]
                and r["run_signature"]==parent["signature"] and r["sequential_verified"]
                and (r["anon_id"],r["question_id"],r["arm"])==tasks[row[1]],"Wrong inherited record")
    return parent,rows,reports


def select_child():
    # Workspace tokens include the new signature. Existing parent files remain read-only.
    h.NAME=CHILD.name
    h.RUN=CHILD
    h.DB=CHILD/"output/ledger.sqlite"


def prepare():
    parent,rows,reports=source()
    tasks=h.assigned(h.plan()[1],h.WIN)
    entries=read_json(PARENT/"input/anon_inputs.json")
    require(h.sha256_json(entries)==parent["inputs"]["inputs"],"Prompt drift")
    # Exercise both paths on every frozen question before any new subscription calls.
    for i,q,a in tasks.values():
        p=entries[i]["prompts"]
        text=build_ac4_prompt(arm=a,system_prompt=p["system_prompt"],question_prompt=p[q+"_prompt"],
                              full_image_path="/ws/img_full.png",window_paths={w:f"/ws/img_w{w}.png" for w in range(1,10)},
                              require_high_resolution=True)
        require(text.endswith("[Question]\n"+p[q+"_prompt"]),"Official question changed")
    CHILD.mkdir()
    (CHILD/"output").mkdir()
    for p in (PARENT/"input").rglob("*"):
        if p.is_file():
            dst=CHILD/p.relative_to(PARENT)
            dst.parent.mkdir(parents=True,exist_ok=True)
            os.link(p,dst)
    export(CHILD/"report/plan.json",tasks)
    export(CHILD/"report/source.json",dict(parent["inputs"],recovery={
        "retained":PREFIX,"parent":parent,"parent_db":PARENT_SHA,
        "resume_entry":h.sha256_file(Path(__file__)),"checked_prompts":len(tasks)}))
    ledger=h.Ledger(h.DB)
    with ledger.db:
        ledger.db.executemany("INSERT INTO attempts VALUES (?,?,?,?,?,?)",rows)
        ledger.db.executemany("INSERT INTO batches VALUES (?,?,?)",reports)
    for b,i,payload in reports:
        export(CHILD/f"report/batch_{b:02d}_{i:03d}.json",json.loads(payload))
    ledger.db.close()
    print(f"Verified {PREFIX} inherited records, checked all 240 prompts",flush=True)


def check():
    parent,rows,reports=source()
    lineage=read_json(CHILD/"report/source.json")["recovery"]
    require(lineage["parent"]==parent and lineage["parent_db"]==PARENT_SHA
            and lineage["resume_entry"]==h.sha256_file(Path(__file__)),"Recovery manifest drift")
    with closing(sqlite3.connect(h.DB.as_uri()+"?mode=ro",uri=True)) as c:
        require(c.execute("SELECT * FROM attempts ORDER BY seq,ordinal LIMIT ?",(PREFIX,)).fetchall()==rows,
                "Inherited records changed")
        require(c.execute("SELECT * FROM batches ORDER BY batch,invocation LIMIT ?",(len(reports),)).fetchall()
                ==reports,"Quota history changed")


if __name__=="__main__":
    os.umask(0o077)
    select_child()
    action=sys.argv[1]
    if action=="run":
        with h.single_instance(PARENT):
            if not CHILD.exists():
                prepare()
            with h.single_instance(CHILD):
                status=h.Status(CHILD)
                try:
                    check()
                    h.run(h.assigned(h.plan()[1],h.WIN),status)
                except Exception as exc:
                    status.write("halted",detail=str(exc)[:80])
                    raise
    elif action=="status":
        with closing(sqlite3.connect(h.DB.as_uri()+"?mode=ro",uri=True)) as c:
            print(c.execute("SELECT disposition,count(*) FROM attempts GROUP BY disposition").fetchall())
        p=CHILD/"report/supervisor_status.jsonl"
        if p.exists():
            print(p.read_text(encoding="utf-8").splitlines()[-1])
    elif action in ("join","export","collect"):
        check()
        import human100_results as results
        {"join":results.wait_for_results,"export":results.remote_export,"collect":results.collect}[action]()
