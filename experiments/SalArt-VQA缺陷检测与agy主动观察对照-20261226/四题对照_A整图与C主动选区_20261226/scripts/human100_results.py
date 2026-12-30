"""Audit each completed shard and combine with the immutable 20-pair results once."""
from collections import Counter
from pathlib import Path
from html import escape
import importlib.util
import io
import json
import subprocess
import sys
import time

from PIL import Image
from ac4_common import sha256_bytes, sha256_file, sha256_json, sha256_text, QUESTIONS
from ac4_scoring import evaluate_ac4_predictions
from ac4_runner import verify_workspace_unchanged
from human_pairs20_inputs import require, load_official, read_json
from human_pairs20_resume import AUDITOR, load_auditor
from human_pairs20_runner import export
from human_pairs_progress import REMOTE, OPTIONS
import human100 as h

OUT = h.RUN/"analysis100"
REMOTE_RUN = f"{REMOTE}/ac4/runs/{h.NAME}"


def auditor():
    if h.WIN:
        return load_auditor(next(h.RUN.parent.glob("*T112217Z")))
    path=h.s.BASE/"independent_review.py"
    require(sha256_file(path)==AUDITOR, "Reviewer drift")
    spec=importlib.util.spec_from_file_location("review",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_local(proof,rows,partial=False):
    tasks=h.assigned(h.plan()[1],h.WIN)
    config=proof["config"]
    review=auditor()
    require(config["host"]==h.HOST and config["plan"]==sha256_json(tasks)
            and config["cli_sha256"]==(h.EXPECTED_CLI_SHA256 if h.WIN else h.s.LINUX)
            and config["model"]==h.MODEL_ID and config["entry"]==sha256_file(Path(h.__file__))
            and config["code"]==h.runtime_hashes(), "Different runner or model")
    answers={}
    seen=set()
    reads=0
    inherited={}
    if "recovery" in config["inputs"]:
        import resume_human100 as recovery
        recovery.check()
        parent,history,_=recovery.source()
        require(config["inputs"]["recovery"]["parent"]==parent, "Wrong parent signature")
        inherited={r[1]:json.loads(r[5]) for r in history}
    for state,item in proof["attempts"]:
        r=item["record"]
        seq=r["execution_seq"]
        aid,q,arm=tasks[seq]
        expected=config
        if seq in inherited:
            require(item==inherited[seq], "Inherited attempt drift")
            expected=parent
        require(r["config_sha256"]==sha256_json(expected) and r["run_signature"]==expected["signature"]
                and r["disposition"]==state and r["batch"]==h.batch(seq)
                and (r["anon_id"],r["question_id"],r["arm"])==tasks[seq],"Signature or slot mismatch")
        if r["session_sha256"]:
            require(r["session_sha256"] not in seen,"Repeated session")
            seen.add(r["session_sha256"])
        if state in ("network","quota"):
            require(not r["final_answer"] and not r["security_violation"],"Invalid retry")
            continue
        require(state=="scored" and r["sequential_verified"] and seq not in answers,"Duplicate or failed slot")
        events=item["events"]
        session,files,windows=review.review_event_trace(events,arm)
        require(session==r["session_sha256"] and windows==r["observed_windows"],"Trace mismatch")
        ws=h.WORK/"runs"/r["workspace_id"]
        require(ws.resolve().parent==h.WORK/"runs","Workspace mismatch")
        verify_workspace_unchanged(ws,r["file_hashes"])
        settings=read_json(ws.with_suffix(".json"))
        allow={f"read_file({(ws/name).as_posix()})" for name in r["file_hashes"]}
        require(len(allow)==(1 if arm=="A" else 10) and allow==set(settings["permissions"]["allow"])
                and settings["toolPermission"]=="request-review" and sha256_json(settings)==r["settings_sha256"],
                "Permissions changed")
        raw=rows[aid]["overlay" if q=="q3" else "original"]
        require(sha256_bytes(raw)==r["source_image_sha256"],"Wrong source")
        for name,w,ev in zip(files,[None,*windows],r["read_events"],strict=True):
            require(ev["file_rel"]==name and ev["window_id"]==w and ev["requested_media_resolution"]=="high"
                    and ev["state"]=="DONE" and not ev["error"] and ev["file_sha256"]==sha256_file(ws/name)
                    and ev["window_box"]==review.audit_pixels(raw,ws/name,w),"Read evidence differs")
        reads+=len(files)
        answers[seq]=r
    if not partial:
        require(set(answers)==set(tasks) and reads==480 and all(x["usage_before"] and x["usage_after"]
                for x in proof["quota"]) and {x["batch"] for x in proof["quota"]}=={h.batch(n) for n in tasks},
                "Incomplete partition")
    return list(answers.values())


def check_record(r,row,review):
    q=r["question_id"]
    choice=review.parse_raw_choice(r["raw_response_text"],q)
    require(choice==r["final_answer"] and (choice is not None)==r["is_valid"]
            and sha256_text(row["system_prompt"])==r["system_prompt_sha256"]
            and sha256_text(row[q+"_prompt"])==r["question_prompt_sha256"]
            and sha256_bytes(row["overlay" if q=="q3" else "original"])==r["source_image_sha256"],
            "Prompt, image or answer mismatch")
    return choice


def validate(records,rows):
    review=auditor()
    expected={(i,q,a) for i,r in rows.items() for q in QUESTIONS if r[q+"_answer"] is not None for a in "AC"}
    require(len(records)==len(expected)==760 and len({r["session_sha256"] for r in records})==760
            and {r["execution_seq"] for r in records}==set(range(1,761)), "Incomplete or duplicate session")
    answers={}
    for r in records:
        i,q,a=(r[k] for k in ("anon_id","question_id","arm"))
        require((i,q,a) in expected and (i,q,a) not in answers, "Duplicate or ineligible answer")
        require(r["sequential_verified"] and len(r["read_events"])==(1 if a=="A" else 3)
                and all(e["requested_media_resolution"]=="high" and e["state"]=="DONE"
                        and not e["error"] for e in r["read_events"]), "Read protocol")
        answers[i,q,a]=check_record(r,rows[i],review)
    return answers


def score(rows,ids,records):
    import duckdb
    answers=validate(records,rows)
    with duckdb.connect() as db:
        kinds=dict(db.execute("SELECT row_id,artifact_type FROM read_parquet(?)",
                   [[str(h.SNAP/s["path"]) for s in read_json(h.DATA/"ac4_dataset_freeze.json")["shards"]]]).fetchall())
    for row in rows.values():
        row["artifact_type"]=kinds[row["row_id"]]
        row["has_pair"]=bool(row["pair_id"])
        with Image.open(io.BytesIO(row["original"])) as im:
            row["image_width"],row["image_height"]=im.size
    metrics=evaluate_ac4_predictions(records,rows,ids)
    summary=metrics["metrics_table"]
    for key,m in summary.items():
        group,criterion=key.split("_")
        roles={"artifact":"artifact","generated":"paired_generated_counterpart","real":"clean_reference"}
        qs=QUESTIONS if criterion=="all4" else QUESTIONS[1:] if criterion=="all3" else (criterion,)
        chosen=[i for i,row in rows.items() if (group=="overall" or row["image_role"]==roles[group])
                and all(row[q+"_answer"] is not None for q in qs)]
        require(len(chosen)==m["total"],"Denominator mismatch")
        for a in "AC":
            direct=sum(all(answers[i,q,a]==rows[i][q+"_answer"] for q in qs) for i in chosen)
            require(direct==m[a+"_correct"],f"Direct Parquet score mismatch {key}")
    paired=metrics["q4_paired_both_sides"]
    require(paired["pairs_total"]==20 and paired["A_both_correct"]==5 and paired["C_both_correct"]==8,
            "Changed paired score")
    return metrics,answers


def report(metrics,rows,answers):
    names={"artifact_all4":"缺陷图四题全对","artifact_q1":"缺陷图检出","artifact_q2":"缺陷部位",
           "artifact_q3":"缺陷选框","artifact_q4":"缺陷描述","real_q1":"真实照片判为无缺陷",
           "real_all4":"真实照片四题全对","generated_all3":"生成参考图后三题全对",
           "overall_q1":"全部有效 Q1","overall_q2":"全部 Q2","overall_q3":"全部 Q3",
           "overall_q4":"全部 Q4","overall_all3":"全部后三题全对","overall_all4":"有四题的图片全对"}
    lines=["# SalArt-VQA 人物 100 张双机评测","",
           "50 张缺陷图、30 张真实照片和 20 张配对生成参考图。生成参考图没有 Q1。两组各有 380 次独立会话，逐题对照官方 Parquet 人工答案。A 只读整图，C 读整图后自选两个不同窗口。两组均使用 agy 1.6.4 和 gemini-helium-high。","",
           "| 指标 | A 整图 | C 主动选区 | 差值（百分点） | 95% 配对区间（百分点） |",
           "|---|---:|---:|---:|---:|"]
    for key,title in names.items():
        m=metrics["metrics_table"][key]
        n=m["total"]
        values=[f"{m[a+'_correct']}/{n} ({100*m[a+'_rate']:.1f}%)" for a in "AC"]
        lines.append(f"| {title} | {values[0]} | {values[1]} | {100*m['diff_C_minus_A']:+.1f} | "
                     f"{100*m['ci95_low']:+.1f} 至 {100*m['ci95_high']:+.1f} |")
    lines+=["","## Q1 检出与误报",""]
    for a,m in metrics["q1_detection"]["per_arm"].items():
        lines.append(f"- {a} 检出 {m['tp']}/50，真实照片误报 {m['fp_explicit_yes']}/30，"
                     f"精确率 {m['precision']:.1%}，召回率 {m['recall']:.1%}，F1 {m['f1']:.1%}。")
    lines+=["","原有 20 对的 Q4 双侧全对为 A 5/20、C 8/20。新增 60 张没有配对，不扩大这项指标的分母。"
            "100 张的主要指标为 50 张缺陷图四题全对。区间按配对关系重采样 10,000 次。"
            "本实验不能分离自主选区与多看两幅局部的作用，high 表示请求参数，实际后端分辨率未知。","",
            "| 图片 | 官方 Q1–Q4 | A | C |","|---|---|---|---|"]
    for i in sorted(rows):
        fmt=lambda xs:" / ".join(x if x else "—" for x in xs)
        lines.append("| "+i+" | "+fmt(rows[i][q+"_answer"] for q in QUESTIONS)+" | "+
                     " | ".join(fmt(answers.get((i,q,a),"—") or "无效" for q in QUESTIONS) for a in "AC")+" |")
    return "\n".join(lines)+"\n"


def remote_export():
    require(not h.WIN,"Server only")
    rows,_=load_official(h.SNAP,sorted({x[0] for x in h.assigned(h.plan()[1],False).values()}))
    evidence=read_json(h.RUN/"report/completed.json")
    records=audit_local(evidence,rows)
    path=h.RUN/"report/server_verified.json"
    export(path,dict(records=records,quota=evidence["quota"],config=evidence["config"]))
    print(sha256_file(path))


def collect():
    require(h.WIN,"Collect on Windows")
    remote_path=h.RUN/"report/server_verified.json"
    if not remote_path.exists():
        entry=("scripts_resume_142335/human100_finish.py" if
               "recovery" in read_json(h.RUN/"report/source.json") else "scripts/human100_results.py")
        cmd=(f'cd {REMOTE} && PYTHONPATH="$PWD/runtime" OPENBLAS_NUM_THREADS=1 '
             f'python3 -B ac4/{entry} export')
        digest=subprocess.check_output(["ssh",*OPTIONS,"sg",cmd],timeout=600,text=True).strip()
        tmp=remote_path.with_suffix(f".{time.time_ns()}.json")
        subprocess.run(["scp",*OPTIONS,"-q",f"sg:{REMOTE_RUN}/report/server_verified.json",str(tmp)],check=True,timeout=300)
        require(sha256_file(tmp)==digest,"Transfer failed")
        remote_path.hardlink_to(tmp)
    ids,tasks=h.plan()
    rows,shards=load_official(h.SNAP,ids)
    evidence=read_json(h.RUN/"report/completed.json")
    records=audit_local(evidence,rows)
    remote=read_json(remote_path)
    require(remote["config"]["plan"]==sha256_json(h.assigned(tasks,False)),"Incorrect server partition")
    records+=remote["records"]
    for r in records:
        require(tasks[r["execution_seq"]]==(r["anon_id"],r["question_id"],r["arm"]),"Order drift")
    old=h.OLD/"analysis/predictions.jsonl"
    require(sha256_file(old)==h.OLD_SHA,"Previous results changed")
    records.extend(json.loads(line) for line in old.read_text(encoding="utf-8").splitlines())
    records.sort(key=lambda r:r["execution_seq"])
    metrics,answers=score(rows,ids,records)
    text=report(metrics,rows,answers)
    export(OUT/"metrics.json",metrics)
    export(OUT/"predictions.jsonl",records)
    export(OUT/"verification.json",dict(sessions=760,high_reads=1520,original=h.OLD_SHA,
           server=sha256_file(remote_path),shards=shards,subset=h.SOURCE_SHA,windows_quota=evidence["quota"],
           server_quota=remote["quota"],checked_metrics=list(metrics["metrics_table"])))
    path=OUT/"人物100张评测结果.md"
    if not path.exists():
        with path.open("x",encoding="utf-8",newline="\n") as file:
            file.write(text)
    require(path.read_text(encoding="utf-8")==text,"Existing report differs")
    print("Verified 100 images / 760 sessions / 1520 high reads",flush=True)


def wait_for_results():
    """Finite join for the two active jobs. No model invocation or scheduler."""
    while not (h.RUN/"report/completed.json").exists():
        p=h.RUN/"report/supervisor_status.jsonl"
        if p.exists() and json.loads(p.read_text(encoding="utf-8").splitlines()[-1])["state"]=="halted":
            raise RuntimeError("Windows worker halted")
        time.sleep(60)
    for _ in range(720):
        try:
            cmd=f"test -s {REMOTE_RUN}/report/completed.json && echo complete || tail -1 {REMOTE_RUN}/report/supervisor_status.jsonl"
            state=subprocess.check_output(["ssh",*OPTIONS,"sg",cmd],timeout=35,text=True).strip()
            if state=="complete":
                collect()
                return
            require(json.loads(state)["state"]!="halted","Server worker halted")
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            pass
        time.sleep(90)
    raise RuntimeError("Recheck server progress")


if __name__=="__main__":
    {"export":remote_export,"collect":collect,"join":wait_for_results}[sys.argv[1]]()
