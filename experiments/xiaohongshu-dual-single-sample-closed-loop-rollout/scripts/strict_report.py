"""Render the two verified judge runs with original scores and image-level leg checks."""
from collections import Counter
import argparse
from html import escape
from pathlib import Path
from statistics import mean
import re

from compare_judges import bind, read, write
from strict_rejudge import jobs, proof
from src.pose_control.qwen21_semantic_rl.config import sha256_json
from src.pose_control.qwen21_semantic_rl.judge import strict


# Frozen visual review of the original batch only. Never passed to either judge.
LEG_CASES = {42, 45, 46, 47, 48, 49}
SEEDS = range(42, 50)
MODELS = {"qwen": "Qwen3-VL", "deepseek": "DeepSeek Flash"}
NAMES = ["左侧身体", "右侧身体", "左侧脸", "右侧脸", "左侧人物左手", "左侧人物右手",
         "右侧人物左手", "右侧人物右手", "双手交互", "姿态", "身份", "服装", "背景"]
LEG_FLAGS = {"extra_leg", "extra_foot", "detached_leg", "detached_foot", "residual_limb", "duplicated_limb"}


def checked(path, proofs):
    doc = read(path / "verified.json")
    if (doc["protocol"] != strict.VERSION or doc["inputs"] != sha256_json(proofs)
            or read(path / "inputs.json") != proofs
            or doc["signature"] != sha256_json([strict.VERSION, doc["revision"], proofs])):
        raise ValueError("Input or protocol mismatch")
    result = {}
    for seed in SEEDS:
        logs = {s: read(path / f"{seed}-{s}.json") for s in strict.PARTS}
        if any(x["status"] != "ok" or x["rubric_sha"] != doc["signature"] for x in logs.values()):
            raise ValueError("Unverified stage")
        value = strict.adjudicate({s: x["data"] for s, x in logs.items()})
        if value != doc["results"][str(seed)]:
            raise ValueError("Score replay differs")
        result[seed] = value
    return result


def stats(batch):
    found = {i for i, row in batch.items() if set(row["structure_flags"]) & LEG_FLAGS}
    table = {}
    for group in ("body", "face", "hand", "interaction"):
        values = [v for row in batch.values() for k, v in row["regions"].items() if k.endswith(group)]
        valid = [v for v in values if v["score"] is not None]
        table[group] = dict(total=len(values), valid=len(valid), missing=len(values) - len(valid),
                            errors=dict(Counter(v["raw_error"] for v in values)),
                            severe=sum(v["score"] <= 1 for v in valid),
                            raw_severe=sum(v["raw_score"] is not None and v["raw_score"] <= 1 for v in valid))
        for key in ("raw_score", "score"):
            scores = [v[key] for v in valid if v[key] is not None]
            table[group][key] = mean(scores) if scores else None
    return dict(hits=sorted(LEG_CASES & found), missed=sorted(LEG_CASES - found),
                false_positives=sorted(found - LEG_CASES), regions=table,
                decisions=dict(Counter(r["decision"] for r in batch.values())))


def fmt(x):
    return "—" if x is None else str(x)


def page(results, summary, old, proofs):
    html = ["""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>双人人体结构与脸手复评</title>
<style>
body{margin:32px auto;padding:0 4vw;max-width:1160px;color:#212f39;background:#fafaf7;
font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2{line-height:1.35}a{color:#126052}header,article{border-top:3px solid #28574e;padding:18px 0}
.layout{display:grid;grid-template-columns:36% 1fr;align-items:start;gap:22px}
.sticky{position:sticky;top:8px}img{max-width:100%;display:block}
table{width:100%;border-collapse:collapse;text-align:left}
td,th{padding:7px 5px;border-bottom:1px solid #d3dcd7;vertical-align:top}
small,th{color:#546066}summary{cursor:pointer}b{color:#963222}.warn{background:#fff0e3}
details{max-width:330px;overflow-wrap:anywhere}nav{display:flex;flex-wrap:wrap;gap:12px}
nav a{background:white;padding:8px 12px;border:1px solid #bbc9c3}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:20px 0}
@media(max-width:800px){.layout{display:block}.sticky{position:static}.grid{grid-template-columns:repeat(2,1fr)}
td,th{font-size:13px}body{margin-top:14px}}
</style><body id="top"><header><small>单样本双人闭环　/　同图复评　/　种子 42–49</small>
<h1>两位评分器能发现多余的腿吗？</h1>
<p>先看生成图与下半身，再分别检查脸、手与接触，最后看源图和目标骨架。预先目检的 6 张腿部异常图为 42、45、46、47、48、49。43 和 44 只作为腿部对照，仍可能有其他缺陷。</p>
<table><tr><th>模型</th><th>腿部检出</th><th>腿部误报</th><th>脸部 ≤ 1</th><th>手部 ≤ 1</th></tr>"""]
    for key, model in MODELS.items():
        s = summary[key]
        html.append(f'<tr><td>{model}</td><td>{len(s["hits"])}/6</td><td>{len(s["false_positives"])}/2</td>')
        for kind in ("face", "hand"):
            item = s["regions"][kind]
            html.append(f'<td>{item["raw_severe"]} → {item["severe"]} / {item["valid"]}</td>')
        html.append("</tr>")
    html.append("""</table><p>箭头左侧是模型原判，右侧是按错误类别限制最高分后的结果，分母只含可判项。
腿部按图统计多腿、多脚、残肢或脱离的腿脚，不验证每条腿的归属。脸手没有独立人工真值，严重低分数不代表准确率。</p>
<p>上一轮 SDPose 记录中，32 只手有 29 只太小，另 3 只未匹配。扩大裁剪只增加了周边信息。
两边对同一部位相差至少 2 分时，建议优先查看原图。浅橙色为严重低分，横线表示无法判断。</p>
<p>严格分用于筛查。任何严重缺陷都会把整图分限制在 1 分以内，不适合直接用来排序或替代训练奖励。
<a href="../comparison/review.html">查看旧版评分</a></p></header><nav>""")
    for seed in SEEDS:
        html.append(f'<a href="#s{seed}">{seed}</a>')
    html.append("</nav>")
    for i, seed in enumerate(SEEDS):
        path = f"../rollout.attempt-01/rollouts/{i:04d}/image.png"
        note = "腿部异常" if seed in LEG_CASES else "未见明显多腿"
        html.append(f'<article id="s{seed}"><h2>种子 {seed}　<small>目检 · {note}</small></h2>'
                    f'<div class="layout"><div class="sticky"><a href="{path}"><img alt="候选 {seed}" src="{path}"></a>'
                    '<small>点击图片查看原图。点击表内分数展开判断依据。</small></div>'
                    '<div><table><tr><th>旧分 → 新原分 → 严格分</th><th>Qwen3-VL</th><th>DeepSeek</th></tr>')
        for name, label in zip([n for group in strict.PARTS.values() for n in group], NAMES, strict=True):
            html.append(f"<tr><td>{label}</td>")
            for k in MODELS:
                row = results[k][seed]["regions"][name]
                first = old[k][i]["data"]
                previous = {x["region_id"].replace(":", "_"): x["score"] for x in first["regions"]}
                prev = previous.get("p1_p2_interaction" if name == "interaction" else name, first["preservation"].get(name))
                value = f'{fmt(prev)} → {fmt(row["raw_score"])} → {fmt(row["score"])}'
                css = ' class="warn"' if row["score"] in (0, 1) else ""
                reason = ", ".join(row["errors"]) or row["raw_error"]
                html.append(f'<td{css}><details><summary>{value}</summary><small>{escape(reason)}</small>'
                            f'<p>{escape(row["evidence"])}</p></details></td>')
            html.append("</tr>")
        html.append("<tr><th>整图</th>")
        for k in MODELS:
            row = results[k][seed]
            html.append(f'<td>{old[k][i]["data"]["overall"]} → {row["overall_raw"]} → {row["overall"]}</td>')
        html.append('</tr></table></div></div><details style="max-width:none"><summary>查看实际送评的脸手区域</summary><div class="grid">')
        for stage in ("face", "hands"):
            for image in proofs[f"{seed}-{stage}"]["images"][1:]:
                x,y,_,_ = [int(v) for v in re.findall(r"\d+", image["label"].split("[")[-1])]
                w,h = image["size"]
                left, top = x*544//1000, y*736//1000
                html.append(f'<div><small>{escape(image["label"].split()[1])} · {w}×{h}</small>'
                            f'<div style="overflow:hidden;aspect-ratio:{w}/{h}"><img alt="局部图" src="{path}" '
                            f'style="max-width:none;width:{54400/w}%;transform:translate({-100*left/544}%,{-100*top/736}%)"></div></div>')
        html.append('</div></details><p><a href="#top">返回总览</a></p></article>')
    return "\n".join(html) + "</body></html>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    root = folder.parent
    directory, _, images, _, _, _ = bind(root)
    baseline = read(root / "comparison/deepseek.json")
    if baseline["images"] != [im.sha256 for im in images]:
        raise ValueError("Old scores refer to different candidates")
    old = {"qwen": [x["critique"] for x in read(directory / "credit.json")["candidates"]],
           "deepseek": baseline["results"]}
    proofs = {f"{seed}-{stage}": proof(prompt, stage, assets) for seed, stage, prompt, assets in jobs(root)}
    results = {k: checked(folder / k, proofs) for k in MODELS}
    summary = {k: stats(rows) for k, rows in results.items()}
    report = page(results, summary, old, proofs)
    write(folder / "comparison.json", summary)
    with (folder / "review.html").open("x", encoding="utf8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
