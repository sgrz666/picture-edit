"""Build a self-contained local viewer next to the verified images."""
from pathlib import Path
import json
import sys

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Global 分支消融 · U100</title>
<style>
:root{color-scheme:light;--ink:#152e2c;--line:#d6d8ce;--accent:#b43f19}
body{background:#f8f8f3;color:var(--ink);font:15px/1.65 system-ui;margin:auto;max-width:1340px;padding:22px}
h1{font-size:clamp(21px,3vw,32px);margin:8px 0}h2{font-size:19px;margin:22px 0 6px}
small{color:#4f665f}a{color:#1c6058}nav,header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
nav{justify-content:start}button,select{font:inherit;color:var(--ink);background:white;cursor:pointer;border:1px solid #c4c8bc;border-radius:5px;padding:7px 13px}
button[aria-pressed=true]{background:var(--ink);color:white}button:focus-visible,select:focus-visible{outline:3px solid var(--accent)}
section,aside{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
aside{grid-template-columns:repeat(3,minmax(0,165px)) 1fr;align-items:center;margin:16px 0}
figure{margin:0;min-width:0}img{width:100%;display:block;aspect-ratio:3/4;object-fit:contain;background:#ecece5}
figcaption{font-weight:600;padding:6px 0}figure small{display:block;font-weight:400;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid var(--line);padding:7px 10px}
td:first-child,th:first-child{text-align:left}tr.on{background:#e4eee7}tr:hover{background:#f5e9d8}.wide{overflow:auto}
#info{padding:12px}#bar{position:sticky;top:0;background:#f8f8f3f7;padding:10px 0;z-index:2;border-block:1px solid var(--line)}
#compare{grid-template-columns:1fr 1fr;max-width:1080px;margin:auto}#compare select{width:100%}
#compare img{margin-top:8px}p{margin:8px 0 14px}summary{cursor:pointer}
@media(max-width:740px){body{padding:10px;font-size:14px}section{grid-template-columns:1fr 1fr}aside{grid-template-columns:repeat(3,1fr)}#info{grid-column:1/-1;padding:0}nav{gap:5px}button,select{padding:6px}#bar{position:static}}
</style>
<header><small>NATIVE V9.1.1　/　U100　/　40 步 ODE　/　SEED 42</small><nav><a href="results.csv">逐图 CSV</a><a href="summary.json">原始统计</a></nav></header>
<h1>Body、PoseLink 和 Interaction 分别改变了什么？</h1>
<p>按分支查看 0、0.25、0.5、1 倍。扫描单支时其他两条归零，反向验证时保留另外两支。Hand 固定 0.25，FaceID 固定 1。仅“全旁路”关闭全部 Adapter。点击图片查看原尺寸。</p>
<p><b>5 组 × 14 个配置。</b> 把 Body 从 1 降至 0.25，保留其他分支，平均背景 L1 从 0.113 降到 0.038。每组仅一个种子，低强度仍可能换衣或留下旧肢体。</p>
<nav id="cases"></nav><aside id="refs"></aside><p id="note"></p>
<nav id="bar"></nav><section id="strip"></section>
<h2>自由对照</h2><section id="compare"><figure><select id="left" aria-label="左侧配置"></select><div id="lhs"></div></figure><figure><select id="right" aria-label="右侧配置"></select><div id="rhs"></div></figure></section>
<h2>指标</h2><nav id="scope"><button id="one">当前样本</button><button id="all">全部样本均值</button></nav>
<div class="wide"><table><thead><tr><th>配置</th><th>背景 L1 ↓</th><th>姿态 ↑</th><th>外观 ↑</th><th>身份 ↑</th><th>绑定 ↑</th><th>手部 ↑</th><th>局部手势 ↑</th><th>双人 ↑</th><th>与零强度图 MAE</th><th>与全旁路 MAE</th></tr></thead><tbody id="metrics"></tbody></table></div>
<p>背景 L1 只比较 Source A 的有效区域。两个 MAE 都按 0–255 RGB 计算，反映输出变化量，不代表质量。外观采用 DINOv2 人物相似度，包含服饰与局部背景，受人物检测和匹配影响。其余分数来自 Native 评测，未调用 Gemini。— 表示不适用。均值旁的括号表示不足 5 对时的有效数量。</p>
<details><summary>实验范围与阅读方法</summary><p>每个场景只有一个种子。完整组优先看手势和姿势，残缺组要同时观察旧手残留、断肢和服饰。全局零强度图保留局部控制，可用来判断单个分支的增量影响。完整配置为三条分支均取 1，分支之间可能存在交互。目标照片只供离线核对和评分。</p></details>
<script>
const db=DATA_HERE, el=id=>document.getElementById(id);
const labels={grass:'草地牵手',open:'草地展开',table:'餐桌近景',overlap:'并肩交叠',heart:'比心',sign:'立牌'};
const branches={body:'Body',poselink:'PoseLink',interaction:'Interaction',compare:'保留另外两支'};
const title=k=>({base:'全旁路',local:'Global ×0',full:'Global 全开','without-body':'仅关 Body','weak-body':'仅降 Body 至 0.25'})[k]||branches[k.split('-')[0]]+' ×'+k.split('-')[1];
let current=Object.keys(db.cases)[0],branch='body',average=false;
const fmt=v=>v==null?'—':v.toFixed(3);
const list=()=>db.records.filter(x=>x.case===current);
const row=k=>list().find(x=>x.arm===k);
const arms=()=>branch==='compare'?['base','without-body','weak-body','full']:['local',...['0.25','0.5','1'].map(v=>branch+'-'+v)];
function image(k,caption){
const path=row(k)?.pic||db.cases[current].folder+'/'+k+'.png';
return '<a href="'+path+'"><img src="'+path+'" alt="'+caption+'"></a>';
}
function card(k){let r=row(k);return image(k,title(k))+'<figcaption>'+title(k)+'<small>背景 L1 '+fmt(r.bg_l1)+'　姿态 '+fmt(r.pose)+'　身份 '+fmt(r.identity)+'</small></figcaption>'}
function buttons(id,keys,active,caption,handler){
const box=el(id);box.replaceChildren();
for(const k of keys){let b=document.createElement('button');b.textContent=caption(k);b.setAttribute('aria-pressed',k===active);b.onclick=()=>handler(k);box.append(b)}
}
function table(){
el('one').setAttribute('aria-pressed',!average);el('all').setAttribute('aria-pressed',average);
el('metrics').innerHTML=Object.keys(db.means).map(k=>{
const r=average?db.means[k]:row(k);
return '<tr class="'+(arms().includes(k)?'on':'')+'"><td>'+title(k)+'</td>'+['bg_l1','pose','appearance','identity','binding','hands','gesture','count','local_mae','base_mae'].map(f=>'<td>'+fmt(r[f])+(average&&r[f+'_n']>0&&r[f+'_n']<Object.keys(db.cases).length?' ('+r[f+'_n']+')':'')+'</td>').join('')+'</tr>'}).join('');
}
function compare(){el('lhs').innerHTML=card(el('left').value);el('rhs').innerHTML=card(el('right').value)}
function draw(){
buttons('cases',Object.keys(db.cases),current,k=>labels[k],k=>{current=k;draw()});
buttons('bar',Object.keys(branches),branch,k=>branches[k],k=>{branch=k;el('right').value=k==='compare'?'full':k+'-1';draw()});
const t=db.cases[current].target;
el('note').textContent={
grass:'看左边人物头旁的旧手、上衣颜色和裤子。Body 能清掉旧手，强度高时也会改草地与树木。',
open:'这个样本动作简单，四肢完整。选择“保留另外两支”，看蓝色和绿色外套是否保留。',
overlap:'观察画面左边缘。关掉 Body 后，男生原来伸出去的裤腿可能仍在。',
table:'四个腕点都无效。检查披萨盒、墙上的福字和旧手残留。手势分不适用，手部只评一只手的位置。',
heart:'两人身体点各 15/17，手点完整。仅降 Body 至 0.25 后，左边人物的黑外套变成粉色。双人列是检测器判定。'
}[current];
el('refs').innerHTML=[['src_image','源图 A'],['pose','合并骨架'],['tgt_image','目标照片']].map(([k,n])=>'<figure>'+image(k,n)+'<figcaption>'+n+'</figcaption></figure>').join('')+'<div id="info"><b>'+labels[current]+' · '+(t.key[0]==='train'?'训练集':'验证集')+'</b><br>'+t.counts.map((p,i)=>'人物 '+(i+1)+'　身体 '+p.body17+'/17　腕 '+p.wrists+'/2　手点 '+p.hands.join('、')).join('<br>')+'<br><small>'+t.pair+'<br>SDPose Wholebody · 置信度 ≥ 0.30</small></div>';
el('strip').innerHTML=arms().map(k=>'<figure>'+card(k)+'</figure>').join('');compare();table()
}
for(const id of ['left','right']){for(const k of Object.keys(db.means))el(id).add(new Option(title(k),k));el(id).onchange=compare}
el('left').value='local';el('right').value='body-1';el('one').onclick=()=>{average=false;table()};el('all').onclick=()=>{average=true;table()};draw()
</script></html>"""

if __name__=="__main__":
    root=Path(sys.argv[1])
    db=json.loads((root/"summary.json").read_bytes())
    for case in db["cases"].values():
        for name in ("src_image","tgt_image","pose"):
            assert (root/case["folder"]/(name+".png")).is_file()
    with (root/"index.html").open("x",encoding="utf8") as f:
        f.write(PAGE.replace("DATA_HERE",json.dumps(db,allow_nan=False).replace("</","<\\/")))
