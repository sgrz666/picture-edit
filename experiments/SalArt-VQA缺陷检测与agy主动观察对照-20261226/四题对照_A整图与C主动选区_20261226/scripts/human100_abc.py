"""Verify A/B/C and build a matched, offline comparison. No model calls."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import re
import subprocess
import time

import human100_b as b
from human100_b_verify import audit
from human100_results import auditor, check_record
from human_pairs_progress import REMOTE, OPTIONS
from human_pairs20_inputs import read_json, require, load_official
from human_pairs20_runner import export
from ac4_common import sha256_file, sha256_json, QUESTIONS
from ac4_scoring import evaluate_ac4_predictions
from human100_gallery import asset

OUT=b.RUN/"analysisABC"
SERVER=f"{REMOTE}/ac4/runs/{b.NAME}"
PAIRS=("AB","BC","AC")
ARMS="ABC"


def fetch_verified():
    cmd=(f'cd {REMOTE} && OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/runtime" '
         'python3 -B ac4/abc_1230/human100_b_verify.py')
    digest=subprocess.check_output(["ssh",*OPTIONS,"sg",cmd],text=True,timeout=600).strip()
    require(re.fullmatch("[0-9a-f]{64}",digest),"Incorrect server digest")
    path=b.RUN/"report/server_verified.json"
    if not path.exists():
        tmp=path.with_suffix(f".{time.time_ns()}.json")
        subprocess.run(["scp",*OPTIONS,"-q",f"sg:{SERVER}/report/server_verified.json",str(tmp)],check=True,timeout=300)
        require(sha256_file(tmp)==digest,"Interrupted copy")
        path.hardlink_to(tmp)
    require(sha256_file(path)==digest,"Server proof mismatch")
    return read_json(path)


def collect():
    require(b.h.WIN and sha256_file(b.AC_FILE)==b.AC_SHA,"Frozen A/C results changed")
    remote=fetch_verified()
    local=audit()
    old=[json.loads(line) for line in b.AC_FILE.read_text(encoding="utf8").splitlines()]
    records=old+sorted(local+remote["records"],key=lambda r:r["execution_seq"])
    require(len(records)==1140 and len({x["session_sha256"] for x in records})==1140,"Duplicate session")
    plan=read_json(b.PLAN)
    require(sha256_file(b.PLAN)==b.PLAN_SHA and remote["config"]["plan_sha256"]==b.PLAN_SHA,"Plan drift")
    tasks={t["seq"]:t for t in plan["tasks"]}
    ids=b.h.plan()[0]
    raw,shards=load_official(b.h.SNAP,ids)
    lookup=read_json(b.h.DATA/"private/ac4_answer_map.json")["by_anon_id"]
    labels={i:{**lookup[i],**{k:v for k,v in row.items() if k not in ("original","overlay")}}
            for i,row in raw.items()}
    review=auditor()
    predictions={}
    counts=Counter()
    for r in records:
        key=aid,q,a=r["anon_id"],r["question_id"],r["arm"]
        require(key not in predictions and r["model"]==b.MODEL_ID and r["sequential_verified"],"Invalid record")
        check_record(r,raw[aid],review)
        predictions[key]=r
        if a=="B":
            t=tasks[r["execution_seq"]]
            require((aid,q)==(t["aid"],t["q"]) and t["windows"]==r["observed_windows"]
                    and t["windows"]==plan["windows"][aid] and r["run_signature"]==b.NAME+"-"+t["host"],
                    "Wrong fixed windows, image or host")
        windows=r["observed_windows"]
        require(len(windows)==len(set(windows))==(0 if a=="A" else 2),"Read count mismatch")
        for w,ev in zip([None,*windows],r["read_events"],strict=True):
            _,digest=asset(aid,q=="q3",w)
            require(ev["file_sha256"]==digest and ev["window_id"]==w and ev["state"]=="DONE"
                    and ev["requested_media_resolution"]=="high" and not ev["error"],"Image evidence mismatch")
            counts[a]+=1
    require(counts=={"A":380,"B":1140,"C":1140},"Missing reads")
    require(set(predictions)=={(i,q,a) for i in ids for q in QUESTIONS if raw[i][q+"_answer"] is not None
                               for a in ARMS},"Wrong task set")
    for i,q,a in predictions:
        r=predictions[i,q,a]
        require(all(r[k]==predictions[i,q,"A"][k] for k in ("source_image_sha256","full_png_sha256",
                     "question_prompt_sha256","system_prompt_sha256")),"Inputs changed between arms")
    metrics=compute(records,labels,ids)
    old_metrics=read_json(b.AC_FILE.parent/"metrics.json")
    for k,m in old_metrics["metrics_table"].items():
        require(metrics["arms"]["A"]["correct"][k]==m["A_correct"] and
                metrics["arms"]["C"]["correct"][k]==m["C_correct"] and
                metrics["comparisons"]["AC"]["metrics"][k]["diff_right_minus_left"]==m["diff_C_minus_A"],
                "A/C score drift")
    export(OUT/"metrics.json",metrics)
    export(OUT/"predictions.jsonl",records)
    export(OUT/"verification.json",dict(shards=shards,plan=b.PLAN_SHA,ac=b.AC_SHA,reads=counts,sessions=1140,
                                      server=sha256_file(b.RUN/"report/server_verified.json"),
                                      windows=sha256_file(b.RUN/"report/windows_verified.json")))
    from human100_abc_html import render
    render(metrics,records,labels,OUT)
    print("Verified 1140 sessions, 2660 reads and all three comparisons",flush=True)


def compute(records,labels,ids):
    answers={(r["anon_id"],r["question_id"],r["arm"]):r["final_answer"] if r["is_valid"] else None for r in records}
    cohorts={"artifact":"artifact","real":"clean_reference","generated":"paired_generated_counterpart"}
    result={"comparisons":{},"arms":{}}
    for pair in PAIRS:
        # Existing paired evaluator takes names A and C. Remap copies only, then restore
        # actual arm labels for every exported table, interval, and error transition.
        remap=dict(zip(pair,"AC"))
        mapped=[dict(r,arm=remap[r["arm"]]) for r in records if r["arm"] in pair]
        score=evaluate_ac4_predictions(mapped,labels,ids)
        require(score["scope"]["missing_slots_count"]==0,"Missing question")
        comp={"metrics":score["metrics_table"],"q1":score["q1_detection"]["C_minus_A"],
              "paired_q4":score["q4_paired_both_sides"]}
        for name,m in comp["metrics"].items():
            role,scope=name.split("_")
            qs=QUESTIONS if scope=="all4" else QUESTIONS[1:] if scope=="all3" else (scope,)
            selected=[i for i in ids if (role=="overall" or labels[i]["image_role"]==cohorts[role])
                      and all(labels[i][q+"_answer"] is not None for q in qs)]
            flags=Counter(tuple(all(answers[i,q,a]==labels[i][q+"_answer"] for q in qs) for a in pair)
                          for i in selected)
            require(m["total"]==len(selected) and m["A_correct"]==flags[True,True]+flags[True,False]
                    and m["C_correct"]==flags[True,True]+flags[False,True]
                    and m["A_wrong_C_right"]==flags[False,True] and m["A_right_C_wrong"]==flags[True,False],
                    f"Parquet score mismatch {pair}/{name}")
        for a,v in remap.items():
            data=dict(q1=score["q1_detection"]["per_arm"][v],
                      cost=score["cost_and_latency"][v]["overall_all_questions"],
                      correct={k:m[v+"_correct"] for k,m in comp["metrics"].items()},
                      paired=comp["paired_q4"][v+"_both_correct"])
            require(result["arms"].setdefault(a,data)==data,"Inconsistent arm scores")
            if v=="C":
                coverage=score["q1_gt_box_coverage"]
                result.setdefault("coverage",{})[a]={k:v for k,v in coverage.items() if not isinstance(v,list)}
        result["comparisons"][pair]=comp
    # Rename two-arm evaluator output keys to unambiguous left / right names.
    def translate(obj):
        if isinstance(obj,dict):
            return {re.sub(r"(?<![a-zA-Z])([AC])(?![a-zA-Z])",
                           lambda m:"left" if m[1]=="A" else "right",k):translate(v) for k,v in obj.items()}
        return obj
    result["comparisons"]=translate(result["comparisons"])
    result["definition"]="Pair XY: left=X, right=Y, diff=Y-X. Stratified paired bootstrap, 10000, seed 20261226."
    return result


def join():
    while not (b.RUN/"report/completed.json").exists():
        status=json.loads((b.RUN/"report/supervisor_status.jsonl").read_text(encoding="utf8").splitlines()[-1])
        require(status["state"]!="halted","Local partition halted")
        time.sleep(60)
    for _ in range(720):
        try:
            cmd=f"test -s {SERVER}/report/completed.json && echo complete || tail -1 {SERVER}/report/supervisor_status.jsonl"
            state=subprocess.check_output(["ssh",*OPTIONS,"sg",cmd],text=True,timeout=40).strip()
            if state=="complete":
                collect()
                return
            require(json.loads(state)["state"]!="halted","Server halted")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
        time.sleep(90)
    raise RuntimeError("Server did not finish in time")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("collect","join"))
    {"collect":collect,"join":join}[p.parse_args().action]()
