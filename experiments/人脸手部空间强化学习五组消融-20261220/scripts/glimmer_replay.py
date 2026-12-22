"""Offline replay of the locked face-hand calibration. No training writes."""
import argparse
import base64
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220")
sys.path.insert(0, str(ROOT / "code-snapshot-20261221"))
from src.pose_control.qwen21_semantic_rl.judge.group_reward.response_validator import validate_group_response
from src.pose_control.qwen21_semantic_rl.judge.group_reward.rank_compiler import compile_group_rankings
from src.pose_control.qwen21_semantic_rl.judge.group_reward.score_compiler import compile_expected_scores


def validate(data, manifest):
    validate_group_response(data, manifest)
    compile_expected_scores(data, score_mode="expected", strict_anatomy_gate=True,
                            protocol_version=manifest["protocol_version"])
    compile_group_rankings(data, manifest["read_order"])


def compare(a, b):
    def ranks(row):
        return {c: i for i, group in enumerate(row["rank_groups"]) for c in group}
    result = {}
    for row in a:
        dim = row["dimension"]
        x = ranks(row)
        y = ranks(next(r for r in b if r["dimension"] == dim))
        pairs = [(x[i]-x[j])*(y[i]-y[j]) for i,j in itertools.combinations(sorted(x.keys() & y.keys()), 2)]
        result[dim] = dict(gemini_first=sorted(k for k in x if x[k]==0),
                           local_first=sorted(k for k in y if y[k]==0),
                           agree=sum(p>0 for p in pairs), reverse=sum(p<0 for p in pairs),
                           tied_either=pairs.count(0), common=len(x.keys() & y.keys()))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "rank", "full"])
    ap.add_argument("--control", action="store_true")
    args = ap.parse_args()
    arm = "control_18img" if args.control else "treatment_20img"
    root = ROOT / "phase1-calibration-20261221/judge_1345_v2" / arm
    w = root / "judge_workspace"
    m = json.loads((w/"manifest.json").read_text())
    for name, sha in m["file_sha256"].items():
        if hashlib.sha256((w/name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    ref = json.loads((root/"judge_results/response_raw.json").read_text())
    validate(ref, m)
    prompt = (w/"judge_prompt.md").read_text()
    names = re.findall(r"^- `([^`]+\.png)`$", prompt, re.M)
    if len(set(names)) != len(names) or len(names) != (18 if args.control else 20) or set(names) != {n for n in m["file_sha256"] if n.endswith(".png")}:
        raise ValueError(names)
    print(arm, m["group_id"], len(names), "images verified, Gemini accepted", flush=True)
    if args.mode == "check":
        return
    out = ROOT/"glimmer-20261222"/(arm+"-"+args.mode+"-"+str(time.time_ns()))
    out.mkdir(parents=True)
    print(out, flush=True)
    prompt = re.sub(r"必须用 read_file.*?无需读取文本文件。", "所有图片已按路径附在消息内，逐图查看，不调用工具。", prompt, flags=re.S)
    if args.mode == "rank":
        prompt = prompt.split("先独立打分")[0] + """
仅做排序诊断。参考目标骨架、源图、局部细节，比较动作、身份、手部结构与清晰度。
只输出 JSON 对象，键为 overall、p1:face、p2:face、p1:left_hand、p1:right_hand、p2:left_hand、p2:right_hand。
每个值是一维数组，将 C01 到 C08 八个编号从最好排到最差，各出现一次。"""
    else:
        prompt += "\n仅输出完整 JSON，遵循以下 schema，证据简短。\n" + json.dumps(json.loads((w/"schema.json").read_text()), ensure_ascii=False, separators=(",",":"))
    (out/"prompt.txt").write_text(prompt)
    parts = [dict(type="text", text=prompt)]
    for name in sorted(names,key=lambda n:n.startswith("candidates/")):
        parts += [dict(type="text",text=name),dict(type="image_url", image_url=dict(
            url="data:image/png;base64,"+base64.b64encode((w/name).read_bytes()).decode()))]
    body = dict(model="glimmer",messages=[dict(role="user",content=parts)],temperature=0,
                seed=42, max_tokens=4096 if args.mode=="rank" else 32768,
                response_format={"type":"json_object"})
    start = time.monotonic()
    req = urllib.request.Request("http://127.0.0.1:18302/v1/chat/completions",
                                 json.dumps(body).encode(),{"Content-Type":"application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=3600) as r:
            raw = json.load(r)
    except urllib.error.HTTPError as e:
        (out/"error.txt").write_bytes(e.read())
        raise
    raw["elapsed_s"] = time.monotonic()-start
    (out/"raw.json").write_text(json.dumps(raw, ensure_ascii=False))
    choice = raw["choices"][0]
    print(raw["elapsed_s"],raw["usage"],choice["finish_reason"],flush=True)
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete generation")
    data = json.loads(choice["message"]["content"])
    if args.mode=="rank":
        dims = {"overall"} | {p+":"+r for p in ("p1","p2") for r in ("face","left_hand","right_hand")}
        if set(data)!=dims or any(sorted(v)!=sorted(m["read_order"]) for v in data.values()):
            raise ValueError("invalid rank list")
        rows = [dict(dimension=k,rank_groups=[[i] for i in v]) for k,v in data.items()]
    else:
        validate(data,m)
        rows = data["rankings"]
    stats = compare([r for r in ref["rankings"] if r["dimension"] in {x["dimension"] for x in rows}], rows)
    (out/"comparison.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__ == "__main__":
    main()
