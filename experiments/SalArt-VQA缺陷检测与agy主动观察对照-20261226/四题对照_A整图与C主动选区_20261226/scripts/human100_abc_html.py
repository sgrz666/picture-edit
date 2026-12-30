"""Write a filterable ABC comparison and a self-contained offline ZIP with exact PNGs."""
from html import escape
from pathlib import Path
import re
from urllib.parse import unquote
from zipfile import ZipFile, ZIP_DEFLATED

from human100_gallery import asset, ROLES
from human_pairs20_inputs import require, read_json
from human_pairs20_runner import export

ARMS="ABC"
PAIRS=("AB","BC","AC")
QUESTIONS={"q1":"检测","q2":"部位","q3":"定位","q4":"描述"}
NAMES={"A":"只看整图","B":"预定双窗","C":"自主选区"}
GROUPS=[
    ("缺陷图 · 50 张","artifact",["四题全对","Q1 检出","Q2 部位","Q3 选框","Q4 描述","后三题全对"]),
    ("真实照片 · 30 张","real",["四题全对","Q1 正确排除","Q2 正确排除","Q3 正确排除","Q4 正确排除","后三题全对"]),
    ("生成参考图 · 20 张","generated",[None,None,"Q2 正确排除","Q3 正确排除","Q4 正确排除","后三题全对"]),
    ("全部适用图片","overall",["四题全对","Q1 正确率","Q2 正确率","Q3 正确率","Q4 正确率","后三题全对"])]
STYLE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SalArt-VQA • 人物 100 张 | ABC 观察策略对照</title>
<style>
*{box-sizing:border-box}html{scroll-padding-top:110px}body{margin:0;background:#f2f4f5;color:#172d38;font:16px/1.62 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
header{background:#112e3b;color:#fff;border-top:6px solid #29b5a1}main,header>div,.filters{max-width:1370px;padding:26px 4%;margin:auto}
header>div{padding-top:39px;padding-bottom:34px}header a{color:white;margin-right:22px}header p{color:#d5e8ec}
h1{font-size:clamp(26px,3vw,40px);line-height:1.27;margin:8px 0 14px}h2{font-size:24px;margin:4px 0 16px}h3{margin:0 0 10px;font-size:18px}
main section,article{background:white;margin:0 0 20px;padding:clamp(16px,2vw,30px);border:1px solid #dbe4e7;border-radius:10px}
small{font-size:14px;color:#536877}header small{color:#83e4d7;letter-spacing:.08em}
p{max-width:95ch;margin:12px 0}.deck{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:20px}
.deck>div{padding:16px 20px;background:#fff;border-top:5px solid var(--ink)}.A{--ink:#465d83}.B{--ink:#995204}.C{--ink:#007065}
strong.big{display:block;font-size:32px;color:var(--ink)}.deck b{color:var(--ink)}.deck small{display:block}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:15px}
th,td{padding:9px 10px;border-bottom:1px solid #dfe7e9}th{background:#ecf1f3}th:first-child,td:first-child{text-align:left}
tr.group th{background:#dbe8eb;font-weight:600;text-align:left}tr:hover td{background:#f5f8f9}
td.primary,th.primary{background:#eaf6f3;font-weight:700;color:#005f56}
.pos{color:#006b58}.neg{color:#ae3d2d}.dim{color:#5b6c75}
summary,button,select{cursor:pointer}summary{color:#205f78;font-weight:600}details{margin:12px 0}
nav{position:sticky;top:0;background:#e1ebee;z-index:2;border:1px solid #d1dfe4}.filters{padding-block:12px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
select,button,input{font:inherit;font-size:14px;background:white;border:1px solid #8ca2ad;padding:9px 10px;border-radius:5px;color:inherit}
button{color:white;background:#173748}button:focus-visible,select:focus-visible,input:focus-visible,a:focus-visible{outline:3px solid #ed9135}
a{color:#126078}a.pic{display:inline-block;text-align:center;text-decoration:none;font-size:13px;margin:2px}
.pic img{display:block;object-fit:contain;background:#f4f6f6;width:74px;height:74px}
.whole{display:grid;grid-template-columns:1fr 1fr;gap:10px}.whole img{width:100%;height:clamp(180px,27vw,375px)}
.case td,.case th{text-align:center}.case td:first-child{text-align:left}.case td{padding:5px}
.case td[colspan]{text-align:left;white-space:normal;font-size:14px}.case details{margin:3px 5px}
.case details p{max-width:115ch;overflow-wrap:anywhere}.case .good{color:#006b58}.case .bad{color:#b42a24}
article:target{border:2px solid #007065}.focus{background:#fff3cf}.bad,.good{font-weight:700}.callout{border-left:4px solid #168b7a;padding:10px 16px;background:#f1f9f6}
#count{margin-left:auto}#cases{margin-bottom:0}#empty{padding:24px}footer{color:#516771;padding:25px}
@media(max-width:830px){.deck{grid-template-columns:1fr}.deck>div{padding:10px 14px}.big{font-size:26px!important}nav{position:static}main{padding:14px 8px}.filters{padding:12px}h2{font-size:21px}.filters>*{max-width:100%}th,td{padding:8px}.whole img{height:155px}}
@media print{nav,button{display:none}article{break-inside:avoid}body{background:white}}
</style>"""


def difference(m):
    return f"{m['diff_right_minus_left']*100:+.1f}"


def interval(m):
    return f"{m['ci95_low']*100:+.1f} 至 {m['ci95_high']*100:+.1f}"


def scorecell(m):
    val=m["diff_right_minus_left"]
    cls="pos" if val>0 else "neg" if val<0 else "dim"
    return f'<td class="{cls}">{difference(m)}</td>'


def overview(m):
    arms=m["arms"]
    cmp=m["comparisons"]
    primary=cmp["BC"]["metrics"]["artifact_all4"]
    q1=cmp["BC"]["metrics"]["artifact_q1"]
    c=arms["C"]["correct"]
    b=arms["B"]["correct"]
    q4=cmp["BC"]["metrics"]["artifact_q4"]
    ci_note="区间包含零，这 50 张图不足以确认两种选区策略的四题全对率有稳定差异。" if primary["ci95_includes_zero"] else "区间没有跨过零，结果仍限于本批人物样本。"
    h=[STYLE,"""<header><div><small>SALART-VQA　/　人物子集　·　100 张</small>
<h1>整图、预定双窗与自主选区</h1>
<p>50 张缺陷图　·　30 张真实照片　·　20 张生成参考图　｜　每组 380 次独立作答</p>
<a href="#summary">主要结果</a><a href="#detect">检出与误报</a><a href="#table">分题统计</a><a href="#cost">成本与方法</a><a href="#cases">逐图复核 ↓</a>
</div></header><main id="summary"><h2>缺陷图四题全对率　<small>主要指标 · 分母 50</small></h2><div class="deck">"""]
    for a in ARMS:
        n=arms[a]["correct"]["artifact_all4"]
        label={"A":"只读取一次整图。","B":"整图后按预定顺序读取两窗，四题共用。","C":"整图后依次自选两窗，每题重新选择。"}[a]
        h.append(f'<div class="{a}"><b>{a}　{NAMES[a]}</b><strong class="big">{n}/50 · {n/50:.0%}</strong><small>{label}</small></div>')
    h.append(f"""</div><section><h2>同样多读两个窗口，自主选择的收益有多大？</h2>
<p class="callout">C 相比 B，四题全对净变化 <b>{c['artifact_all4']-b['artifact_all4']:+d} 张</b>，差值 {difference(primary)} 个百分点，95% 配对区间为 {interval(primary)} 个百分点。{ci_note}</p>
<p>在 50 张缺陷图上，C 找回了 B 漏掉的 {q1['left_wrong_right_right']} 张，同时漏掉了 B 检出的 {q1['left_right_right_wrong']} 张。
Q4 具体描述中，C 纠正 {q4['left_wrong_right_right']} 张，也答错了 {q4['left_right_right_wrong']} 张 B 原先答对的图。</p>
<div class="scroll"><table><tr><th>四题全对对照</th><th>改善</th><th>退步</th><th>净变化</th><th>差值（百分点）</th><th>95% 配对区间</th></tr>""")
    for pair,title in zip(PAIRS,("B − A　预定局部","C − B　自主选择","C − A　整套策略")):
        d=cmp[pair]["metrics"]["artifact_all4"]
        up,down=d["left_wrong_right_right"],d["left_right_right_wrong"]
        h.append(f'<tr><td>{title}</td><td>{up}</td><td>{down}</td><td>{up-down:+d}</td>{scorecell(d)}<td>{interval(d)}</td></tr>')
    h.append("""</table></div><p><small>改善指从至少答错一题变为四题全对，退步反之。C−B 比较相同读图次数下两种选区策略。B 为事后补测，仍可能受到时段和服务变化影响。</small></p></section>
<section id="detect"><h2>Q1　检出与误报 <small>50 张缺陷图 + 30 张真实照片</small></h2><div class="scroll">
<table><tr><th>组别</th><th>检出</th><th>漏检</th><th>真实照片误报</th><th>准确率</th><th>精确率</th><th>召回率</th><th>F1</th></tr>""")
    for a in ARMS:
        v=arms[a]["q1"]
        h.append(f'<tr><td>{a}　{NAMES[a]}</td><td>{v["tp"]}/50</td><td>{v["fn_missed_or_invalid"]}/50</td><td>{v["fp_explicit_yes"]}/30</td><td>{v["accuracy"]:.1%}</td><td>{v["precision"]:.1%}</td><td>{v["recall"]:.1%}</td><td>{v["f1"]:.3f}</td></tr>')
    h.append("""</table></div><p>20 张生成参考图没有官方 Q1，未计入检测指标。精确率和 F1 受本批正负样本比例影响。</p>
<h3>选区有没有覆盖缺陷？</h3><div class="scroll"><table><tr><th>Q1 双窗覆盖官方 Q3 框</th><th>平均覆盖面积比例</th><th>覆盖至少一半</th><th>完整覆盖</th><th>完整覆盖仍漏检</th></tr>""")
    for a in "BC":
        v=m["coverage"][a]
        h.append(f'<tr><td>{a}　{NAMES[a]}</td><td>{v["mean_coverage_ratio"]:.1%}</td><td>{v["ge_50pct_count"]}/50</td><td>{v["full_coverage_count"]}/50</td><td>{v["full_coverage_yet_q1_wrong_count"]} 张</td></tr>')
    h.append("""</table></div><small>两窗重叠面积只算一次。人工框仅用于事后核验，Q1 没有看到框图。覆盖区域不代表模型已识别异常。</small></section>
<section id="table"><h2>分题统计　<small>差值均为百分点，正值表示后一组答对更多</small></h2><div class="scroll"><table>
<tr><th>指标</th><th>A 整图</th><th>B 预定</th><th>C 自主</th><th>B − A</th><th class="primary">C − B</th><th>C − A</th><th>C − B 的 95% 区间</th></tr>""")
    for title,role,items in GROUPS:
        h.append(f'<tr class="group"><th colspan="8">{title}</th></tr>')
        for key,label in zip(("all4","q1","q2","q3","q4","all3"),items):
            if not label:
                continue
            k=role+"_"+key
            ds=[cmp[pair]["metrics"][k] for pair in PAIRS]
            n=ds[0]["total"]
            values=[arms[a]["correct"][k] for a in ARMS]
            cells="".join(f"<td>{x}/{n} · {x/n:.1%}</td>" for x in values)
            h.append(f'<tr><td>{label}</td>{cells}{stu(ds)}<td>{interval(ds[1])}</td></tr>')
    paired=[cmp[pair]["paired_q4"] for pair in PAIRS]
    cells="".join(f'<td>{arms[a]["paired"]}/20 · {arms[a]["paired"]/20:.0%}</td>' for a in ARMS)
    h.append(f'<tr class="group"><th colspan="8">同场景配对 · 20 对</th></tr><tr><td>Q4 双侧全对</td>{cells}{stu(paired)}<td>{interval(paired[1])}</td></tr></table></div>')
    h.append("""<p><small>Q4 双侧全对要求同时答对缺陷图和对应的生成参考图。未配对图片不计入。差值按关联场景成组重采样 10,000 次，种子 20261226。分题结果用于探索，未进行多重比较校正。</small></p></section>
<section id="cost"><h2>观察成本与评测条件</h2><div class="scroll"><table><tr><th>组别</th><th>成功读图</th><th>总 token</th><th>平均 token / 题</th><th>耗时中位数</th><th>无效回答</th></tr>""")
    for a in ARMS:
        v=arms[a]["cost"]
        tok=v["tokens"]["total_tokens"]
        h.append(f'<tr><td>{a}　{NAMES[a]}</td><td>{380 if a=="A" else 1140:,}</td><td>{tok["sum"]:,}</td><td>{tok["mean"]:,.0f}</td><td>{v["wall_seconds"]["median"]:.1f} 秒</td><td>{v["invalid_count"]}</td></tr>')
    h.append("""</table></div><p>三组沿用同一份 SalArt-VQA v1 人物清单、官方题干和人工答案。每题独立开会话，Q3 使用官方框图，其余题使用原图。B 和 C 都依次读完整图和两个不同窗口。九个候选窗的宽高各为整图的一半，左上角分别从横纵方向 0%、25%、50% 处开始，按行编号 1–9。</p>
<p>B 用固定种子 20261226 与匿名编号预先抽取两个窗口，不参考图像内容和标注，顺序也固定。C 每读一次再决定下一窗。两组局部输入的数量一致，但可选文件和观察指令有差异。</p>
<p>同一题沿用 C 所在的账号。模型为 agy 1.6.4 的 gemini-helium-high。A 仍在 agy 环境内，不能等同于原生 API。所有读图请求都指定 high，实际后端分辨率未知。耗时受并发和网络影响，CLI token 不能直接换算成订阅扣费。</p></section>
<h2 id="cases">逐图复核</h2><p>选定对照、题号和变化方向，筛选符合条件的图片。点击图片查看原尺寸。展开行可读官方选项与三组判断依据。</p></main>""")
    return "".join(h)


def stu(ds):
    return "".join(scorecell(d) for d in ds)


def pic(i,q,w=None):
    url,_=asset(i,q=="q3",w)
    title=f"窗 {w}" if w else ("官方 Q3 框图" if q=="q3" else "原图")
    return f'<a class="pic" target="_blank" href="{url}"><img loading="lazy" src="{url}" alt="{i} {title}">{title}</a>'


def case(i,row,lookup):
    body=[]
    tags=[]
    for q,label in QUESTIONS.items():
        gold=row[q+"_answer"]
        if gold is None:
            continue
        pred={a:lookup[i,q,a] for a in ARMS}
        answer={a:(r["final_answer"] if r["is_valid"] else "无效") for a,r in pred.items()}
        for left,right in PAIRS:
            change={(True,True):"both",(True,False):"loss",(False,True):"gain",(False,False):"neither"}[
                answer[left]==gold,answer[right]==gold]
            tags.append(left+right+q+change)
        votes="".join(f'<td class="{"good" if answer[a]==gold else "bad"}">{escape(answer[a])} {"✓" if answer[a]==gold else "×"}</td>' for a in ARMS)
        windows="".join('<td>'+"".join(pic(i,q,w) for w in pred[a]["observed_windows"])+'</td>' for a in "BC")
        details="".join(f'<p><b>{a} · {escape(answer[a])}</b>　{escape(pred[a]["chosen_reason"] or "无有效解释")}</p>' for a in ARMS)
        prompt=escape(row[q+"_prompt"].split("Return JSON only")[0].strip())
        body.append(f'<tr data-q="{q}"><td>{q.upper()} {label}</td><td><b>{gold}</b></td>{votes}{windows}</tr>'
                    f'<tr><td colspan="7"><details><summary>官方题面与判断依据</summary><p style="white-space:pre-wrap">{prompt}</p>'
                    f'<p><b>人工答案　{gold}</b></p>{details}</details></td></tr>')
    note=""
    if row["image_role"]=="artifact":
        note=escape(row["q4_options"][row["q4_answer"]])
    elif row["image_role"]=="paired_generated_counterpart":
        note="官方 Q1 为空，仅评测 Q2–Q4。"
    else:
        note="真实照片，Q1 人工答案为 no。"
    return (f'<article id="{i}" data-role="{row["image_role"]}" data-tags="{"|".join(tags)}">'
            f'<h3>{i}　{ROLES[row["image_role"]]}</h3><p><b>人工标注</b>　{note}</p>'
            f'<div class="whole">{pic(i,"q1")}{pic(i,"q3")}</div><div class="scroll"><table class="case">'
            '<tr><th>题目</th><th>人工</th><th>A</th><th>B</th><th>C</th><th>B 预定窗口</th><th>C 自选窗口</th></tr>'
            +"".join(body)+"</table></div></article>")


FILTER="""<nav><div class="filters">
<input id="query" aria-label="图片编号" placeholder="搜索编号，如 S0445" size="16">
<select id="role" aria-label="图像类型"><option value="">全部图片</option><option value="artifact">缺陷图</option><option value="clean_reference">真实照片</option><option value="paired_generated_counterpart">生成参考图</option></select>
<select id="pair" aria-label="对照"><option value="BC">B → C</option><option value="AB">A → B</option><option value="AC">A → C</option></select>
<select id="q" aria-label="题目"><option value="">任意题目</option><option value="q1">Q1 检测</option><option value="q2">Q2 部位</option><option value="q3">Q3 选框</option><option value="q4">Q4 描述</option></select>
<select id="flip" aria-label="答题变化"><option value="">全部结果</option><option value="gain">纠错</option><option value="loss">退步</option><option value="both">都对</option><option value="neither">都错</option></select>
<button id="clear" type="button">重置</button><span id="count" aria-live="polite"></span></div></nav>
<main><p id="empty" hidden>没有符合条件的图片，请更改筛选条件。</p>"""
SCRIPT="""</main><script>
const el=id=>document.getElementById(id);
function update(){
 const [pair,q,f,role,query]=['pair','q','flip','role','query'].map(k=>el(k).value);
 let count=0;
 for(const item of document.querySelectorAll('article')){
 const hits=item.dataset.tags.split('|').filter(tag=>tag.startsWith(pair+q)&&tag.endsWith(f));
 item.hidden=!hits.length || (role!==''&&role!==item.dataset.role)||!item.id.includes(query.trim().toUpperCase());
 if(item.hidden)continue;
 count++;
 for(const r of item.querySelectorAll('tr[data-q]'))r.classList.toggle('focus',!!(q||f)&&hits.some(t=>t.startsWith(pair+r.dataset.q)));
 }
 el('count').textContent=count+' / 100 张';el('empty').hidden=count!==0;
}
document.querySelector('nav').addEventListener('input',update);
el('clear').onclick=()=>{for(const x of document.querySelectorAll('nav select,nav input'))x.value=x.id=='pair'?'BC':'';update()};
update();
</script></html>"""


def render(metrics,records,labels,out):
    lookup={(r["anon_id"],r["question_id"],r["arm"]):r for r in records}
    require(len(lookup)==1140 and len(labels)==100,"Missing study inputs")
    page=overview(metrics)+FILTER+"".join(case(i,labels[i],lookup) for i in sorted(labels))+SCRIPT
    files={}
    def localize(match):
        p=(out/unquote(match[1])).resolve(strict=True)
        require(p.is_relative_to(out.parent.parent) and p.suffix==".png","Path mismatch")
        name="images/"+p.name
        require(files.setdefault(name,p)==p,"Image collision")
        return '"'+name+'"'
    portable=re.sub(r'"(\.\./\.\./[^"]+\.png)"',localize,page)
    require(portable.count('src="images/')==1720 and portable.count('href="images/')==1720,"Missing assets")
    dest=out/"人物100张ABC三组评测.html"
    if not dest.exists():
        with dest.open("x",encoding="utf-8",newline="\n") as f:
            f.write(page)
    require(dest.read_text(encoding="utf-8")==page,"Existing report differs")
    archive=out/"SalArt-ABC-100.zip"
    if not archive.exists():
        with ZipFile(archive,"x") as z:
            z.writestr("index.html",portable.encode("utf8"),compress_type=ZIP_DEFLATED)
            for filename,path in sorted(files.items()):
                z.write(path,filename)
            for fn in ("metrics.json","verification.json"):
                z.write(out/fn,fn,compress_type=ZIP_DEFLATED)
    with ZipFile(archive) as z:
        require(z.testzip() is None and z.read("index.html")==portable.encode("utf8")
                and set(z.namelist())==set(files)|{"index.html","metrics.json","verification.json"},"ZIP audit failed")
    print(dest,len(files),"unique PNGs")
