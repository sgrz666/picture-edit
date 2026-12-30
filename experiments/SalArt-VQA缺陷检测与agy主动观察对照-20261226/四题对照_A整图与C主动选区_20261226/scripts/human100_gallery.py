"""Build a local-only gallery using the exact 100-image AC4 inputs and answered windows."""
from functools import lru_cache
from html import escape
import json
from pathlib import Path
from urllib.parse import quote, unquote
import re
import zipfile

from ac4_common import sha256_file
from human_pairs20_inputs import read_json, require
import resume_human100 as resume

ROOT = resume.CHILD
OUT = ROOT / "analysis100"
ROLES = {"artifact": "缺陷图", "clean_reference": "真实照片",
         "paired_generated_counterpart": "生成参考图"}
LABELS = {"q1":"有无缺陷", "q2":"部位", "q3":"候选框", "q4":"具体描述"}


@lru_cache(None)
def asset(aid, overlay, window):
    folder, prefix = ("q3_overlay", "q3ov") if overlay else ("orig", "orig")
    suffix = "full" if window is None else f"w{window}"
    name = Path(aid) / folder / f"{aid}_{prefix}_{suffix}.png"
    sources = [resume.h.OLD / "input/assets", ROOT / "input/assets", ROOT / "server-assets"]
    paths = [base / name for base in sources if (base / name).is_file()]
    require(len(paths)==1, f"Expected one image for {name}")
    path = paths[0]
    url = "../../" + quote(path.relative_to(ROOT.parent).as_posix())
    return url, sha256_file(path)


def image_link(aid, overlay, window):
    url, _ = asset(aid,overlay,window)
    label = f"窗 {window}" if window else ("Q3 官方框图" if overlay else "整图")
    return (f'<a target="_blank" href="{url}"><img loading="lazy" alt="{aid} {label}" '
            f'src="{url}"><span>{label}</span></a>')


def card(row):
    aid = row["anon_id"]
    role = row["image_role"]
    body, tags = [], []
    for q, d in row["questions"].items():
        if not d["applicable"]:
            continue
        state = {(True,True):"都对", (True,False):"C 退步", (False,True):"C 纠错", (False,False):"都错"}[
            d["A_correct"], d["C_correct"]]
        tags.append(q + state)
        answers = "".join(f'<td class="ok{int(d[a+"_correct"])}">{escape(d[a+"_pred"] or "无效")}</td>'
                          for a in "AC")
        windows = "".join(image_link(aid, q=="q3", w) for w in d["C_windows"])
        reason = "".join(f'<p><b>{a}</b> {escape(d[a+"_reason"] or "无有效解释")}</p>' for a in "AC")
        gold = escape(str(d["gold_detail"] or d["gold"]))
        body.append(f'<tr><td>{q.upper()} {LABELS[q]}</td><td>{escape(d["gold"])}</td>{answers}'
                    f'<td>{state}</td><td class="windows">{windows}</td></tr>'
                    f'<tr><td colspan="6"><details><summary>人工标注与模型解释</summary>'
                    f'<p><b>标注</b> {gold}</p>{reason}</details></td></tr>')
    return (f'<article id="{aid}" data-role="{role}" data-tags="{"|".join(tags)}">'
            f'<h2>{aid} · {ROLES[role]}</h2><section><div class="full">{image_link(aid,False,None)}'
            f'{image_link(aid,True,None)}</div><div class="scroll"><table><thead><tr><th>题目</th>'
            f'<th>人工</th><th>A</th><th>C</th><th>对照</th><th>C 依次查看</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div></section></article>')


def overview(metrics):
    table=metrics["metrics_table"]
    det=metrics["q1_detection"]["per_arm"]
    four=table["artifact_all4"]
    q1=table["artifact_q1"]
    def delta(m):
        return f'{100*m["diff_C_minus_A"]:+.1f}'
    def ci(m):
        return f'{100*m["ci95_low"]:+.1f} 至 {100*m["ci95_high"]:+.1f}'
    def bars(m, arm):
        rate=m[arm+"_rate"]
        return (f'<td><div class="meter"><i class="{arm}" style="width:{rate*100:.2f}%"></i></div>'
                f'{m[arm+"_correct"]}/{m["total"]} · {rate:.1%}</td>')
    groups = [
        ("缺陷图 · 50 张", "artifact", ("四题全对","Q1 检出","Q2 部位","Q3 选框","Q4 描述","后三题全对")),
        ("真实照片 · 30 张", "real", ("四题全对","Q1 正确排除","Q2 排除","Q3 排除","Q4 排除","后三题全对")),
        ("生成参考图 · 20 张", "generated", (None,None,"Q2 排除","Q3 排除","Q4 排除","后三题全对")),
        ("全部适用图片", "overall", ("四题全对","Q1 是否有缺陷","Q2 部位","Q3 选框","Q4 描述","后三题全对"))]
    results=[]
    for label,role,titles in groups:
        results.append(f'<tr class="group"><th colspan="5">{label}</th></tr>')
        for suffix,title in zip(("all4","q1","q2","q3","q4","all3"),titles):
            if title is None:
                continue
            m=table[role+"_"+suffix]
            results.append(f'<tr><td>{title}</td>{bars(m,"A")}{bars(m,"C")}<td>{delta(m)}</td><td>{ci(m)}</td></tr>')
    labels=(("漏检 / 50","fn_missed_or_invalid","d"),("误报 / 30","fp_explicit_yes","d"),
            ("准确率","accuracy",".1%"),("精确率","precision",".1%"),("召回率","recall",".1%"),("F1","f1",".3f"))
    rows="".join(f'<tr><td>{a}</td>'+"".join(f'<td>{det[a][k]:{fmt}}</td>' for _,k,fmt in labels)+"</tr>" for a in "AC")
    token=[metrics["cost_and_latency"][a]["overall_all_questions"]["tokens"]["total_tokens"]["sum"] for a in "AC"]
    p=metrics["q4_paired_both_sides"]
    conclusion=("区间包含零，现有样本不足以确认四题全对率有稳定变化。" if four["ci95_includes_zero"]
                else "区间不含零，差异方向以本批样本为限。")
    coverage=metrics["q1_gt_box_coverage"]
    q4=table["artifact_q4"]
    return f"""<main>
<h2>主动选区后，漏检减少，具体描述的正确数持平</h2>
<p>在 50 张缺陷图上，C 比 A 净多检出 {q1['C_correct']-q1['A_correct']} 张，Q4 描述两组都答对 {q4['A_correct']} 张。
30 张真实照片里，Q1 误报从 {det['A']['fp_explicit_yes']} 张降至 {det['C']['fp_explicit_yes']} 张。每题平均可见 token 增加 {token[1]/token[0]-1:.1%}。</p>
<h2>01　缺陷图四题全对率 <small>主要指标 · 50 张</small></h2>
<div class="hero"><div>A　只看整图<strong>{four['A_correct']}/50 · {four['A_rate']:.0%}</strong></div>
<div>C　自主选区<strong>{four['C_correct']}/50 · {four['C_rate']:.0%}</strong></div>
<div>C − A<strong>{delta(four)} 个百分点</strong></div></div>
<p>有 {four['A_wrong_C_right']} 张图只有 C 答对了全部四题，另有 {four['A_right_C_wrong']} 张只有 A 全对。
差值的 95% 配对区间为 {ci(four)} 个百分点。{conclusion}</p>
<h2>02　检出与误报 <small>Q1 · 80 张</small></h2>
<div class="scroll"><table><thead><tr><th>组别</th>{''.join(f'<th>{s}</th>' for s,_,_ in labels)}</tr></thead>
<tbody>{rows}</tbody></table></div>
<p>50 张缺陷图中，C 找回了 A 漏掉的 {q1['A_wrong_C_right']} 张，也漏掉了 A 检出的 {q1['A_right_C_wrong']} 张。
原先 20 张配对缺陷图的检出数从 11 增至 15，新增 30 张缺陷图从 20 增至 21。
30 张真实照片用来计算误报。20 张生成参考图没有官方 Q1，不进入这张表。精确率受样本中缺陷图比例影响。</p>
<p>用官方 Q3 正确框回查 Q1 选区，C 的两个窗口合起来完整覆盖了 {coverage['full_coverage_count']}/50 个缺陷框，
其中 {coverage['full_coverage_yet_q1_wrong_count']} 张仍然漏检。框仅用于事后统计，Q1 没有看到框图。</p>
<p>例如 <a href="#S0886">S0886</a>，C 在 Q1 判断有异常，解释却指向水的形状。人工标注是左手缺指。
<a href="#S0706">S0706</a> 中，C 漏掉了镜中拇指与下颌的相对位置矛盾。Q1 只看有无缺陷，不能单独证明模型找对了缺陷。</p>
<h2>03　分题成绩 <small>差值及区间单位为百分点</small></h2>
<div class="scroll"><table class="scores"><thead><tr><th>指标</th><th>A 整图</th><th>C 主动选区</th><th>C − A</th><th>95% 配对区间</th></tr></thead>
<tbody>{''.join(results)}</tbody></table></div>
<p>另看原有 20 对，Q4 要求同一场景的缺陷图和生成参考图都答对。A 为 {p['A_both_correct']}/20，C 为 {p['C_both_correct']}/20。
新增 60 张没有配对。上表按场景关联分组，配对重采样 10,000 次，缺陷图按有无配对分层，各分项用于探索。
检出率差值的区间包含零。Q4 描述中，C 纠正 {q4['A_wrong_C_right']} 张，又答错 {q4['A_right_C_wrong']} 张 A 答对的图。</p>
<details><summary>评测条件、成本和适用范围</summary>
<p>SalArt-VQA v1 · 5 个原始 Parquet 分片 · 760 次独立作答 · 1,520 次成功读图。每题另开会话，按人工答案计分。
四题全对指同一张图的四个独立答案均正确。每组均使用 agy 1.6.4 的 gemini-helium-high，A 是整图受限基线，无法等同原生 API。</p>
<p>A 读图 380 次，C 读图 1,140 次。两组均明确请求 high，无法核实后端实际分辨率。CLI 可见总 token 分别为 {token[0]:,} 和 {token[1]:,}，
相差 {token[1]/token[0]-1:+.1%}。这项成本含上下文和工具开销，不能直接折算订阅扣费。
窗口宽高为整图的一半，按九宫格从左至右、从上至下编号。实验无法拆分额外读图与自主选区各自的效果。</p></details>
<h2 id="cases">04　逐图复核</h2><p>选定题号和答题变化，可定位到该题的纠错或退步样本。点击整图或窗口可查看原始尺寸。展开行可读人工标注和模型解释。</p>
</main>"""


def portable(page):
    """Keep the exact PNG bytes, shorten the paths, and include only referenced images."""
    files = {}
    def localize(match):
        path = (OUT / unquote(match[1])).resolve(strict=True)
        require(path.is_relative_to(ROOT.parent) and path.suffix == ".png", "Unexpected asset")
        name = "images/" + path.name
        require(files.setdefault(name, path)==path, "Filename conflict")
        return '"' + name + '"'
    html = re.sub(r'"(\.\./\.\./[^"]+\.png)"',localize,page)
    require(html.count('src="images/')==960 and html.count('href="images/')==960,"Broken links")
    dest=OUT/"SalArt-VQA-100.zip"
    if not dest.exists():
        with zipfile.ZipFile(dest,"x") as z:
            z.writestr("index.html",html.encode("utf-8"),compress_type=zipfile.ZIP_DEFLATED)
            for name,path in sorted(files.items()):
                z.write(path,name)
            z.write(OUT/"人物100张评测结果.md","results.md",compress_type=zipfile.ZIP_DEFLATED)
            z.write(OUT/"metrics.json","metrics.json",compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        require(z.testzip() is None and z.read("index.html")==html.encode("utf-8")
                and set(z.namelist())==set(files)|{"index.html","results.md","metrics.json"},"Invalid archive")
    print("Portable files verified",len(files))


def build():
    metrics = read_json(OUT/"metrics.json")
    records = [json.loads(line) for line in (OUT/"predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    require(len(records)==760 and len(metrics["per_image"])==100, "Incomplete study")
    reads = 0
    for r in records:
        for ev in r["read_events"]:
            _, digest = asset(r["anon_id"],r["question_id"]=="q3",ev["window_id"])
            require(digest==ev["file_sha256"], "Image differs from actual input")
            reads += 1
    require(reads==1520, "Incomplete evidence")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>SalArt-VQA 人物 100 张复核</title>
<style>
body{background:#f2f5f5;color:#193238;font:16px/1.6 system-ui,sans-serif;margin:auto;padding:2vw;max-width:1320px}
h1,h2{line-height:1.35}h2{margin:0 0 18px;font-size:19px}
header{background:#143a42;color:white;padding:16px 24px}
nav{position:sticky;top:0;background:#e2eeec;display:flex;gap:10px;flex-wrap:wrap;padding:13px;align-items:center}
select,input{font:inherit;padding:5px 10px;border:1px solid #8da7a6;background:white;border-radius:5px}
article{background:white;margin:20px 0;padding:22px;scroll-margin-top:100px}section{display:grid;grid-template-columns:40% 1fr;gap:18px}
table{border-collapse:collapse;width:100%;min-width:530px}td,th{padding:5px;text-align:center}
tr:nth-child(even) td{border-bottom:1px solid #dce3e5;text-align:left}th{background:#eff3f4}
.scroll{overflow:auto}summary{font-size:14px;color:#40656b;cursor:pointer}details p{word-break:break-word}
.ok1{color:#086546;font-weight:bold}.ok0{color:#b13116;font-weight:bold}article:target{outline:3px solid #008671}main a{text-decoration:underline;font-size:inherit;font-weight:600}
a{display:inline-block;color:#17626b;text-decoration:none;text-align:center;font-size:13px}
img{display:block;width:100%;object-fit:contain}.windows img{width:76px;height:76px}.windows a{margin:0 3px}
.full a{display:block;margin-bottom:14px}.full img{max-height:360px}
@media(max-width:1040px){section{display:block}.full{display:flex;align-items:center;gap:2%;justify-content:center}.full a{width:49%}nav{position:static}}
main{background:white;padding:2vw}main h2{margin:25px 0 10px}main h2:first-child{margin-top:0}
small{font-weight:400;color:#51626c;font-size:14px}
main td,main th,main tr:nth-child(even) td{border-bottom:1px solid #dee7e9;padding:9px;text-align:right}
main td:first-child,main th:first-child{text-align:left}
main .group th{background:#dbe9e7;color:#17413d;text-align:left}
.hero{display:flex;flex-wrap:wrap;gap:15px}.hero div{flex:1;background:#eff3f5;padding:16px;min-width:185px}
.hero div:nth-child(2){background:#def4eb}.hero strong{display:block;font-size:clamp(21px,2.6vw,35px)}
.meter{display:inline-block;width:34%;height:8px;background:#e4e8eb;margin-right:12px;text-align:left}
.meter i{display:block;height:100%}.A{background:#456b9b}.C{background:#008671}
.scores{min-width:780px}.scores td:nth-child(2),.scores td:nth-child(3){width:25%}main summary{font-size:16px}
body{font-variant-numeric:tabular-nums}main p{max-width:90ch}nav{z-index:5}
</style><header><h1>SalArt-VQA · 人物 100 张</h1>
<p>A 只看整图，C 先看整图，再依次选择两个不同窗口。Q3 使用官方框图，其余题使用原图。生成参考图没有 Q1。点击图片查看实际输入。</p>
<div>STATS</div><a href="#cases" style="color:#b9f2df;padding-top:12px;font-size:16px">跳到逐图复核 ↓</a></header>OVERVIEW
<nav><input aria-label="图片编号" placeholder="搜索编号，如 S0445" id="query" size="19">
<select aria-label="图片类型" id="role"><option value="">全部图片</option>ROLES</select>
<select aria-label="题目" id="q"><option value="">任意题目</option><option>Q1</option><option>Q2</option><option>Q3</option><option>Q4</option></select>
<select aria-label="答题变化" id="flip"><option value="">全部结果</option><option>C 纠错</option><option>C 退步</option><option>都对</option><option>都错</option></select>
<button id="clear" type="button" style="font:inherit;padding:5px 12px;cursor:pointer">重置</button>
<b id="count" aria-live="polite"></b></nav>"""
    stats = []
    for k,title in (("artifact_all4","缺陷图四题全对"),("artifact_q1","缺陷检出"),("real_q1","真实照片判对")):
        m = metrics["metrics_table"][k]
        stats.append(f'{title}　A {m["A_correct"]}/{m["total"]} · C {m["C_correct"]}/{m["total"]}')
    page=page.replace("STATS","　｜　".join(stats)).replace("ROLES","".join(
        f'<option value="{key}">{label}</option>' for key,label in ROLES.items()))
    page=page.replace("OVERVIEW",overview(metrics))
    page+="".join(card(row) for row in sorted(metrics["per_image"],key=lambda x:x["anon_id"]))
    page+="""<script>
const val=id=>document.getElementById(id).value;
function filter(){
 let count=0;
 for(const item of document.querySelectorAll('article')){
 const matches=item.dataset.tags.split('|').some(t=>t.startsWith(val('q').toLowerCase())&&t.endsWith(val('flip')));
 item.hidden=!(item.id.includes(val('query').trim().toUpperCase())&&(!val('role')||item.dataset.role===val('role'))&&matches);
 if(!item.hidden)count++;
 }
 document.getElementById('count').textContent=count+' / 100 张';
}
document.getElementById('clear').onclick=()=>{for(const e of document.querySelectorAll('nav input,nav select'))e.value='';filter()};
document.querySelectorAll('main a').forEach(a=>a.addEventListener('click',()=>document.getElementById('clear').click()));
document.querySelector('nav').addEventListener('input',filter);filter();
</script></html>"""
    dest=OUT/"人物100张评测与逐图复核.html"
    if not dest.exists():
        with dest.open("x",encoding="utf-8",newline="\n") as f:
            f.write(page)
    require(dest.read_text(encoding="utf-8")==page,"Existing gallery differs")
    print("100 images, 1520 read hashes verified")
    portable(page)


if __name__=="__main__":
    build()
