"""Fixed, content-blind two-window control on the 380 original A/C slots."""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time

import human100 as h
from ac4_common import (RUN_ROOT, MODEL_ID, EXPECTED_CLI_SHA256, GLOBAL_SEED, assert_no_secrets,
                        materialize_immutable_image, sha256_json, sha256_file, sha256_text, sanitize_object)
from ac4_runner import build_task_settings, verify_workspace_unchanged, resolve_agy_cli, sanitized_env
from ac4_prompts import FORBIDDEN_PROMPT_TOKENS, HIGH_RESOLUTION_INSTRUCTION
from ac4_validator import validate_ac4_events
from human_pairs20_runner import (Ledger, CLI_FLAGS, TIMEOUT, now, export, export_attempt, decode_events,
                                  interrupted_without_final)
from human_pairs20_inputs import require, read_json, load_official
from human_pairs20_supervisor import single_instance, Status, wait_until
from crops import select_arm_b_windows
from prompts import build_prompt

NAME="人物100张B组预定双窗与ABC汇总-20261230T104000Z"
RUN=RUN_ROOT/"runs"/NAME
HOST=h.HOST
AC=RUN_ROOT/"runs"/"人物100张补测60张词界续跑-20261229T142220Z"
AC_SHA="6fc00b2a62771f8fb26d6539ddb164972253d03baa04068923faa157a7e00cab"
AC_FILE=AC/"analysis100/predictions.jsonl"
WORK=h.WORK.parent/("b"+sha256_text(NAME+HOST)[:8])
DB=RUN/"output/ledger.sqlite"
PLAN=RUN/"data/plan.json"
PLAN_SHA="a186765f469c7a7dc287cdcbf4912552dde88d2b649379eac069443fee268262"
WORKERS=h.LIMIT


def freeze():
    require(h.WIN and sha256_file(AC_FILE)==AC_SHA,"Input predictions changed")
    ids,_=h.plan()
    windows={i:select_arm_b_windows(i,GLOBAL_SEED) for i in sorted(ids)}
    records=[json.loads(line) for line in AC_FILE.read_text(encoding="utf8").splitlines()]
    a={(r["anon_id"],r["question_id"]):r for r in records if r["arm"]=="A"}
    tasks=[]
    for r in records:
        if r["arm"]!="C":
            continue
        i,q=r["anon_id"],r["question_id"]
        pair=a.pop((i,q))
        for field in ("system_prompt_sha256","question_prompt_sha256","full_png_sha256","source_image_sha256"):
            require(pair[field]==r[field],"A and C inputs disagree")
        host="server" if "服务器" in r["run_signature"] or r["run_signature"].endswith("-server") else "windows"
        tasks.append(dict(seq=len(tasks)+1,aid=i,q=q,host=host,windows=windows[i],
                          full=r["full_png_sha256"],raw=r["source_image_sha256"],
                          system=r["system_prompt_sha256"],question=r["question_prompt_sha256"]))
    require(not a and len(tasks)==380 and len(windows)==100,"Incomplete A/C coverage")
    require(Counter(t["host"] for t in tasks)=={"server":169,"windows":211},"Host drift")
    export(PLAN,dict(ac_sha256=AC_SHA,seed=GLOBAL_SEED,windows=windows,tasks=tasks))
    print(sha256_file(PLAN))


def local_tasks():
    require(sha256_file(PLAN)==PLAN_SHA,"Wrong schedule")
    plan=read_json(PLAN)
    require(plan["ac_sha256"]==AC_SHA and plan["seed"]==GLOBAL_SEED,"Source drift")
    tasks={t["seq"]:t for t in plan["tasks"] if t["host"]==HOST}
    for n,t in tasks.items():
        require(t["windows"]==select_arm_b_windows(t["aid"],GLOBAL_SEED),"Wrong windows")
    return tasks


def fixed_prompt(i,q,entry,ws):
    pair=select_arm_b_windows(i,GLOBAL_SEED)
    p=entry["prompts"]
    prompt=build_prompt(arm="B",system_prompt=p["system_prompt"],question_prompt=p[q+"_prompt"],
        full_image_path=(ws/"img_full.png").as_posix(),fixed_windows=pair,
        window_paths={w:(ws/f"img_w{w}.png").as_posix() for w in pair})
    header="[Image Observation Instructions]\n"
    prompt=prompt.replace(header,header+HIGH_RESOLUTION_INSTRUCTION+"\n",1)
    prefix,sep,question=prompt.rpartition("\n[Question]\n")
    require(sep and question==p[q+"_prompt"],"Official question drift")
    prompt=prefix.rstrip()+"\nFor every read_file call, copy the listed absolute Path exactly, including all directories. Never shorten or reconstruct it.\n"+sep+question
    for token in FORBIDDEN_PROMPT_TOKENS:
        match=(re.search(r"arm[^\S\r\n]+"+token[-1].lower()+r"(?![a-z])",prompt.lower())
               if token.startswith("Arm ") else token.lower() in prompt.lower())
        require(not match,f"Forbidden leakage token {token}")
    assert_no_secrets(prompt)
    return prompt


def stage(t,entry,signature):
    i,q=t["aid"],t["q"]
    overlay=q=="q3"
    src="q3_overlay_image" if overlay else "image"
    folder,kind=("q3_overlay","q3ov") if overlay else ("orig","orig")
    photo=entry["assets"][src]
    require(photo["full_png_sha256"]==t["full"] and photo["raw_sha256"]==t["raw"]
            and sha256_text(entry["prompts"]["system_prompt"])==t["system"]
            and sha256_text(entry["prompts"][q+"_prompt"])==t["question"],"A/C mismatch")
    token=sha256_text(f"{signature}|{i}|{q}|fixed")[:10]
    ws=WORK/token
    require(ws.resolve()==ws and ws.parent==WORK and not ws.is_symlink(),"Bad workspace")
    ws.mkdir(exist_ok=True)
    files={}
    for w in (None,*t["windows"]):
        suffix=f"w{w}" if w else "full"
        name="img_"+suffix+".png"
        digest=photo["window_sha256"][str(w)] if w else photo["full_png_sha256"]
        original=Path(entry["root"])/i/folder/f"{i}_{kind}_{suffix}.png"
        if not (ws/name).exists():
            materialize_immutable_image(original,ws/name,digest)
        files[name]=digest
    verify_workspace_unchanged(ws,files)
    paths=[(ws/name).as_posix() for name in files]
    settings=build_task_settings(paths)
    settings["permissions"]["allow"]=[f"read_file({path})" for path in paths]
    settings["permissions"]["deny"].append("view_file")
    settings_path=ws.with_suffix(".json")
    export(settings_path,settings)
    prompt=fixed_prompt(i,q,entry,ws)
    require(len(files)==3 and all(prompt.count(path)==1 for path in paths),"Unverified file list")
    return dict(ws_dir=ws,task_dir=ws,full_rel="img_full.png",settings_path=settings_path,
                settings=settings,file_hashes=files,image_source=src,source_image_raw_sha256=t["raw"],
                full_png_sha256=t["full"],prompt_text=prompt,prompt_sha256=sha256_text(prompt),
                allowed_window_files={f"img_w{w}.png":w for w in t["windows"]})


def inputs(tasks):
    paired=RUN_ROOT/"runs"/"人物20对短路径续跑-20261228T130318Z" if h.WIN else h.s.BASE/"origin"
    entries={}
    for root in (paired,AC):
        for aid,row in read_json(root/"input/anon_inputs.json").items():
            require(aid not in entries,"Duplicate ID")
            entries[aid]=dict(row,root=str(root/"input/assets"))
    return {t["aid"]:entries[t["aid"]] for t in tasks.values()}


class Worker(h.s.WorkerLedger):
    def begin(self,b,seq):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row=self.db.execute("SELECT ordinal,disposition FROM attempts WHERE seq=? ORDER BY ordinal DESC LIMIT 1",(seq,)).fetchone()
            require(row is None or row[1] in ("quota","network"),"Pending or answered")
            ordinal=row[0]+1 if row else 1
            self.db.execute("INSERT INTO attempts VALUES(?,?,?,?,NULL,NULL)",(b,seq,ordinal,now()))
        return ordinal


def check_order(outcome,expected):
    return outcome.sequential_verified and outcome.observed_windows==expected and len(outcome.read_events)==3


def perform(seq,batch,ledger,config,entries,t,cli,seen):
    aid,q,arm=t["aid"],t["q"],"B"
    asset=entries[aid]["assets"]
    run_dir=RUN
    staged=stage(t,entries[aid],config["signature"])
    verify_workspace_unchanged(staged["ws_dir"], staged["file_hashes"])
    ordinal = ledger.begin(batch, seq)
    run_id = f"fixed100_{seq:03d}_{aid}_{q}_{arm}_a{ordinal:02d}"
    command = [cli["executable_path"], "-p", staged["prompt_text"], *CLI_FLAGS,
               "--settings", str(staged["settings_path"]), "--print-timeout", f"{TIMEOUT}s"]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(command, cwd=staged["ws_dir"], env=sanitized_env(), stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=TIMEOUT + 30, check=False)
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc, stdout, stderr = -1, exc.stdout, (exc.stderr or b"") + b"\nTimed out waiting for agy"
    wall = round(time.monotonic() - t0, 3)
    events, malformed = decode_events(stdout)
    stderr = (stderr or b"").decode("utf-8", errors="replace")
    # Reuse the three-read serial trace checks, then constrain order to the assigned pair.
    outcome = validate_ac4_events(
        events, arm="C", question_id=q, expected_model=MODEL_ID, workspace_root=staged["ws_dir"],
        full_filename=staged["full_rel"], allowed_window_files=staged["allowed_window_files"],
        prior_session_sha256s=seen, require_high_resolution=True,
    )
    protocol_error = outcome.pause_batch
    extra = []
    try:
        verify_workspace_unchanged(staged["ws_dir"], staged["file_hashes"])
    except RuntimeError:
        extra.append("workspace_modified")
    if malformed:
        extra.append("malformed_stream")
    interrupt = interrupted_without_final(rc, stderr, events)
    # A transport interruption is resumable only when no final answer or security violation was returned.
    logged_bad_resolution = any(read.get("requested_media_resolution") != "high" for read in outcome.read_events)
    if interrupt and not extra and not outcome.security_violation and not logged_bad_resolution:
        disposition = interrupt
    elif protocol_error or rc != 0 or extra or not check_order(outcome,t['windows']):
        disposition = "protocol_halt"
    else:
        disposition = "scored"
    serial_outcome = asdict(outcome)
    safe_events = serial_outcome.pop("desensitized_events")
    photo = asset[staged["image_source"]]
    for read in serial_outcome["read_events"]:
        read["file_sha256"] = staged["file_hashes"].get(read["file_rel"])
        window = read["window_id"]
        read["window_box"] = photo["window_boxes"].get(str(window))
    record = sanitize_object(serial_outcome, staged["ws_dir"])
    raw = serial_outcome["raw_response_text"]
    if raw is not None and record["raw_response_text"] == raw.replace("\\", "/"):
        record["raw_response_text"] = raw
    record.update({
        "run_id": run_id, "run_signature": config["signature"], "config_sha256": sha256_json(config),
        "execution_seq": seq, "batch": batch, "attempt": ordinal, "anon_id": aid, "question_id": q, "arm": arm,
        "session_sha256": outcome.conversation_id_sha256, "image_source": staged["image_source"],
        "source_image_sha256": staged["source_image_raw_sha256"], "full_png_sha256": staged["full_png_sha256"],
        "file_hashes": staged["file_hashes"], "workspace_id": staged["task_dir"].name,
        "system_prompt_sha256": sha256_text(entries[aid]["prompts"]["system_prompt"]),
        "question_prompt_sha256": sha256_text(entries[aid]["prompts"][f"{q}_prompt"]),
        "prompt_sha256": staged["prompt_sha256"], "settings_sha256": sha256_json(staged["settings"]),
        "wall_seconds": wall, "timestamp_utc": now(), "returncode": rc, "disposition": disposition,
        "event_log_relpath": f"logs/events/{run_id}.jsonl", "malformed_stream_lines": malformed,
        "stderr_sha256": sha256_text(stderr), "stderr_line_count": len(stderr.splitlines()),
        "extra_failures": extra,
    })
    ledger.finish(record, safe_events, disposition)
    export_attempt(run_dir, {"record": record, "events": safe_events})
    if outcome.conversation_id_sha256:
        seen.add(outcome.conversation_id_sha256)
    print(f"Session {seq}/380, batch {batch}, arm {arm}: {disposition}; "
          f"reads={len(outcome.read_events)}, wall={wall:.1f}s", flush=True)
    return disposition

def validate(tasks,entries,signature):
    rows,shards=load_official(h.SNAP,sorted(entries))
    require(len(rows)==len(entries),"Coverage error")
    for aid,entry in entries.items():
        r=rows[aid]
        for k,v in entry["prompts"].items():
            require(r[k]==v,"Parquet prompt drift")
        require({t["q"] for t in tasks.values() if t["aid"]==aid}<=
                {q for q in ("q1","q2","q3","q4") if r[q+"_answer"]},"Missing label")
    samples={}
    for n,t in tasks.items():
        staged=stage(t,entries[t["aid"]],signature)
        if t["q"] not in samples:
            samples[t["q"]]=staged["prompt_text"].replace(staged["ws_dir"].as_posix(),"<WORKSPACE>")
    export(RUN/"report/samples.json",samples)
    return shards


def run(status):
    tasks=local_tasks()
    entries=inputs(tasks)
    signature=NAME+"-"+HOST
    WORK.mkdir(parents=True,exist_ok=True)
    cli=resolve_agy_cli() if h.WIN else h.s.configure_cli()
    digest=EXPECTED_CLI_SHA256 if h.WIN else h.s.LINUX
    require(cli["version"]=="1.6.4" and cli["sha256"]==digest,"Unexpected CLI")
    shards=validate(tasks,entries,signature)
    config=dict(signature=signature,host=HOST,workers=WORKERS,model=MODEL_ID,cli_version="1.6.4",
        cli_sha256=digest,flags=CLI_FLAGS,timeout=TIMEOUT,plan_sha256=PLAN_SHA,source=AC_SHA,
        shards=shards,entry=sha256_file(Path(__file__)),code=h.runtime_hashes(),workspace=WORK.name)
    DB.parent.mkdir(exist_ok=True)
    ledger=Ledger(DB)
    ledger.bind(sha256_json(config))
    export(RUN/"report/run_config.json",config)
    require(not ledger.db.execute("SELECT 1 FROM attempts WHERE disposition IS NULL OR disposition NOT IN ('network','quota','scored')").fetchone(),"Unresolved or halted attempt")
    seen=set()
    for _,bundle in ledger.attempts():
        export_attempt(RUN,bundle)
        seen.add(bundle["record"]["session_sha256"])
    h.s.WORKERS=WORKERS
    retry=0
    before=None
    while True:
        done=h.s.scored(ledger)
        todo=[n for n in tasks if n not in done]
        if not todo:
            break
        require(sha256_file(Path(cli["executable_path"]))==digest,"CLI drift")
        if not before:
            before=h.s.get_quota(cli)
        # Shrink the dispatch near either quota reserve.
        limits={"5h":(.03,.008),"weekly":(.05,.0025)}
        cap={k:int((before[k]["remaining_fraction"]-reserve)/unit) for k,(reserve,unit) in limits.items()}
        if min(cap.values())<1:
            reset=max(datetime.fromisoformat(before[k]["reset_time"].replace("Z","+00:00"))
                      for k in limits if cap[k]<1)
            target=max(datetime.now(timezone.utc)+timedelta(seconds=90),reset+timedelta(seconds=25))
            status.write("waiting_quota",detail=f"{len(done)}/{len(tasks)}",next_eligible_utc=target.isoformat())
            wait_until(target)
            before=None
            continue
        wave=todo[:min(3*WORKERS,min(cap.values())) if done else 1]
        batch=len(ledger.reports())+1
        start=now()
        status.write("running",batch,f"{len(done)}/{len(tasks)}, next {wave[0]}")
        previous=len(ledger.attempts())
        def one(n):
            worker=Worker(DB)
            with closing(worker.db):
                return perform(n,batch,worker,config,entries,tasks[n],cli,seen)
        h.s.dispatch([[n] for n in wave],one)
        states=[r[0] for r in ledger.db.execute("SELECT disposition FROM attempts ORDER BY rowid LIMIT -1 OFFSET ?",(previous,))]
        after=h.s.get_quota(cli)
        report=dict(batch=batch,started=start,finished=now(),seqs=wave,states=states,usage_before=before,usage_after=after)
        ledger.save_report(report)
        export(RUN/f"report/wave_{batch:03d}.json",report)
        require(states and set(states)<={"scored","network","quota"},"Protocol violation")
        sessions=[b["record"]["session_sha256"] for _,b in ledger.attempts() if b["record"]["session_sha256"]]
        require(len(set(sessions))==len(sessions),"Repeated session")
        before=after
        if "quota" in states:
            reset=min(datetime.fromisoformat(after[k]["reset_time"].replace("Z","+00:00")) for k in limits if after[k]["reset_time"])
            target=max(datetime.now(timezone.utc)+timedelta(seconds=120),reset+timedelta(seconds=20))
            status.write("waiting_quota",batch,next_eligible_utc=target.isoformat())
            wait_until(target)
            before=None
        elif "network" in states:
            retry+=1
            require(retry<=3,"Network retry limit")
            time.sleep(30*retry)
            before=None
        else:
            retry=0
    require(set(done)==set(tasks),"Unexpected scored tasks")
    export(RUN/"report/completed.json",dict(config=config,quota=ledger.reports(),attempts=ledger.attempts()))
    status.write("complete",detail=f"{len(done)} scored")


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["freeze","run","status"])
    action=parser.parse_args().action
    if action=="freeze":
        freeze()
    elif action=="status":
        if DB.exists():
            with closing(sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)) as db:
                print(db.execute("SELECT disposition,count(*) FROM attempts GROUP BY disposition").fetchall())
        path=RUN/"report/supervisor_status.jsonl"
        if path.exists():
            print(path.read_text(encoding="utf8").splitlines()[-1])
    else:
        (RUN/"report").mkdir(parents=True,exist_ok=True)
        with single_instance(RUN):
            status=Status(RUN)
            status.write("checking_inputs")
            try:
                run(status)
            except Exception as exc:
                status.write("halted",detail=type(exc).__name__)
                raise
