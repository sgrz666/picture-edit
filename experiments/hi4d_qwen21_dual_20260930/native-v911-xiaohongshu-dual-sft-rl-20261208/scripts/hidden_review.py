"""Verify historical controls, trajectory alignment, intervention counts and scores."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image

ARMS = ["base", "full", "weak-body", "body-raw", "body-match", "global-match",
        "early-match", "late-match"]
CASES = {"open":"b", "overlap":"b", "heart":"d", "table":"a", "grass":"a"}
FIELDS = ["bg", "pose", "appearance", "identity", "binding", "hands", "gesture", "count", "mae"]
SHA = "45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b"


def read(path):
    return json.loads(path.read_bytes())


def avg(rows):
    return {k:statistics.mean(r[k] for r in rows if r[k] is not None)
            for k in FIELDS if any(r[k] is not None for r in rows)}


def review(root):
    old = root.parent / "split-global-20261219T1100Z"
    rows, refs = [], {}
    assert read(root/"appearance/bind.json")["appearance"] == read(old/"appearance/bind.json")["appearance"]
    for case, shard in CASES.items():
        folder, = [p for p in root.glob("*/"+case) if p.parent.name != "appearance" and (p/"late-match.json").is_file()]
        prev = old/shard/case
        target = read(prev/"target.json")
        assert target == read(folder/"target.json")
        refs[case] = "../"+prev.relative_to(root.parent).as_posix()
        lock = read(folder.parent/"lock.json")
        prior = read(prev.parent/"lock.json")
        for k in ("parent","evaluators","threshold","slots","pose_backend","seed","steps","sampler"):
            assert lock[k] == prior[k]
        assert lock["parent"] == SHA and lock["seed"]==42 and lock["steps"]==40
        baseline = np.asarray(Image.open(folder/"full.png"),dtype=float)
        hist_baseline = np.asarray(Image.open(prev/"full.png"),dtype=float)
        grid = read(folder/"base.trace.json")["times"]
        noise = read(prev/"base.json")["noise"]
        for arm in ARMS:
            path = folder
            metric = root
            query = gate = None
            if arm == "weak-body":
                path = old/("d" if case=="heart" else "c")/case
                metric = old
                assert target == read(path/"target.json")
                assert read(path.parent/"lock.json")["parent"] == SHA
            else:
                trace = read(path/(arm+".trace.json"))
                assert trace["times"] == grid and trace["noise"] == noise
                if arm != "base":
                    gate = trace["gates"][0]["body_gate_reason"]
                    query = trace["relative_query_difference"]
                    assert len(trace["rows"])==1760
                    assert trace["replace"].get("body",0)==(0 if arm=="full" else
                        640 if arm in ("early-match","late-match") else 1280)
                    if arm=="global-match":
                        assert trace["replace"]==dict(body=1280,interaction=240,poselink=240)
                    for step,layer,branch,b,raw,y,matched in trace["rows"]:
                        expected = arm=="global-match" or (branch=="body" and (
                            arm=="body-match" or arm=="early-match" and step<20 or
                            arm=="late-match" and step>=20))
                        assert matched==expected and abs(y-(b if matched else raw))<=1e-5*max(y,1e-8)
            cell = read(path/(arm+".json"))
            assert cell["gains"] == (None if arm=="base" else [.25,1,1] if arm=="weak-body" else [1,1,1])
            assert cell["condition"]==target["condition"]["sha256"] and cell["noise"]==noise and cell["seed"]==42
            pic = path/(arm+".png")
            appearance = read(metric/"appearance"/case/(arm+".json"))
            sha = hashlib.sha256(pic.read_bytes()).hexdigest()
            assert sha == cell["sha256"] == appearance["sha256"]
            if arm == "base":
                assert sha==read(prev/(arm+".json"))["sha256"]
                assert sha==hashlib.sha256((prev/(arm+".png")).read_bytes()).hexdigest()
            elif arm == "full":
                hist_mae = float(abs(np.asarray(Image.open(pic),dtype=float)-hist_baseline).mean()/255)
                assert hist_mae <= 0.015, f"full replay MAE too large: {hist_mae}"
                replay_path = path/"full.replay.json"
                if replay_path.exists():
                    replay = read(replay_path)
                    assert replay["replayed_sha256"] == sha and replay["mae"] <= 0.015
                assert "historical_replay" in trace
                assert trace["historical_replay"]["mae"] <= 0.015
            r, d = cell["rewards"], cell["detail"]
            assert d["background_reference"]=="source_a"
            rows.append(dict(case=case,arm=arm,bg=d.get("source_background_l1"),pose=r["pose"],
                appearance=appearance["score"],identity=r.get("identity"),binding=r.get("binding"),
                hands=r.get("hands"),gesture=d.get("hands_gesture"),count=r["person_count"],
                mae=float(abs(np.asarray(Image.open(pic),dtype=float)-baseline).mean()/255),
                query=query,gate=gate,noise=noise,sha256=sha,condition=cell["condition"],
                pic=pic.relative_to(root).as_posix() if metric==root else "../"+pic.relative_to(root.parent).as_posix()))
    result = dict(rows=rows,refs=refs)
    for key, subset in (("all",rows),("val",[r for r in rows if r["case"]!="grass"])):
        result[key] = {a:avg([r for r in subset if r["arm"]==a]) for a in ARMS}
    with (root/"results.csv").open("x",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)
    (root/"summary.json").open("x",encoding="utf8").write(data)
    (root/"index.html").open("x",encoding="utf8").write(PAGE.replace("DATA_HERE",data))
    print(json.dumps(result["all"],indent=2))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>干净轨迹与动态查询</title>
<style>
body{font:15px/1.6 system-ui,sans-serif;background:#f6f6f2;color:#162d32;margin:auto;max-width:1250px;padding:2vw}
h1{margin:10px 0;font-size:clamp(24px,3vw,36px)}small,a{color:#356960}main,aside{display:grid;gap:12px}
main{grid-template-columns:repeat(2,minmax(0,1fr))}aside{grid-template-columns:repeat(3,minmax(0,135px)) 1fr;align-items:center;margin:14px 0}
select{padding:9px;border:1px solid #9aa9a5;background:white;font:inherit;max-width:100%}main select,img{width:100%;display:block}img{margin:6px 0}
section{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:7px;text-align:right;border-bottom:1px solid #ccc}td:first-child,th:first-child{text-align:left}
tr.hi{background:#dbece5}tr:hover{background:#fff3d8}@media(max-width:680px){aside{grid-template-columns:repeat(3,1fr)}p{grid-column:1/-1}}
</style><small>QWEN 2.1　/　V9.1.1 U100　/　40 步 ODE　/　SEED 42</small>
<h1>换用全旁路轨迹的查询，画面会怎样变化？</h1>
<select id="scene" aria-label="场景"></select>　<a href="results.csv">逐图 CSV</a>　<a href="summary.json">汇总数据</a>
<aside id="refs"></aside>
<main><div><select id="left" aria-label="左图"></select><div id="lpic"></div></div>
<div><select id="right" aria-label="右图"></select><div id="rpic"></div></div></main>
<h2>配对评测</h2>
<select id="scope" aria-label="统计范围"><option value="one">当前场景</option><option value="val">验证集 4 组</option><option value="all">全部 5 组</option></select>
<section><table><thead><tr><th>配置</th><th>背景 L1 ↓</th><th>姿态 ↑</th><th>外观 ↑</th><th>身份 ↑</th><th>绑定 ↑</th><th>手部 ↑</th><th>手势 ↑</th><th>人数 ↑</th><th>与 B 的 MAE</th></tr></thead><tbody id="metrics"></tbody></table></section>
<p>背景只评源图 A 的可靠区域。餐桌组没有合格手势，均值排除缺失项。MAE 为 RGB 绝对差均值，范围 0 到 1，只度量变化幅度。点击图片查看原尺寸。</p>
<script>
const db=DATA_HERE, el=id=>document.getElementById(id);
const scenes={open:'草地展开',overlap:'并肩交叠',heart:'比心',table:'餐桌',grass:'草地牵手（训练集）'};
const names={base:'A 全旁路',full:'B 当前架构','weak-body':'C Body × 0.25','body-raw':'D1 Body 原幅','body-match':'D2 Body 等幅','global-match':'D3 三分支等幅','early-match':'D4 前 20 步 Body 等幅','late-match':'D5 后 20 步 Body 等幅'};
for(const [k,v] of Object.entries(scenes))el('scene').add(new Option(v,k));
for(const id of ['left','right'])for(const [k,v] of Object.entries(names))el(id).add(new Option(v,k));
el('left').value='full';el('right').value='body-match';
function pic(url,alt){return '<a href="'+url+'"><img alt="'+alt+'" src="'+url+'"></a>'}
function draw(){
const s=el('scene').value, l=el('left').value,r=el('right').value, scope=el('scope').value;
const row=k=>db.rows.find(x=>x.case===s&&x.arm===k),fmt=x=>x==null?'—':x.toFixed(4);
el('refs').innerHTML=Object.entries({src_image:'源图 A',pose:'目标骨架',tgt_image:'目标照片'}).map(([k,v])=>'<div>'+pic(db.refs[s]+'/'+k+'.png',v)+v+'</div>').join('')+
'<p>每组共享初始噪声和 4Ref 条件。D 用 A 同一步、同一层的目标特征计算查询。等幅组把替换分支的残差 RMS 对齐到 B。D3 包含 Body、Interaction 和 PoseLink。所有 D 均保留原 Hand 与 FaceID。</p>';
for(const [id,k] of [['lpic',l],['rpic',r]]){let a=row(k);el(id).innerHTML=pic(a.pic,names[k])+'背景 '+fmt(a.bg)+'　身份 '+fmt(a.identity)+'　手势 '+fmt(a.gesture)}
el('metrics').innerHTML=Object.keys(names).map(k=>{const a=scope==='one'?row(k):db[scope][k];return '<tr class="'+([l,r].includes(k)?'hi':'')+'"><td>'+names[k]+'</td>'+['bg','pose','appearance','identity','binding','hands','gesture','count','mae'].map(f=>'<td>'+fmt(a[f])+'</td>').join('')+'</tr>'}).join('')}
document.querySelectorAll('select').forEach(x=>x.onchange=draw);draw()
</script></html>"""


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O for evidence checks")
    review(Path(sys.argv[1]))
