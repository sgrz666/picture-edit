"""Interactive local face review. Fixed face boxes, crops only, no enhancement."""
from pathlib import Path
import json, hashlib, statistics, sys
from PIL import Image

from face_review import CASES, read, crop

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>双人脸部对照 · U100</title>
<style>
body{max-width:1240px;background:#f7f6f1;color:#233735;margin:24px auto;padding:0 18px;font:15px/1.65 system-ui}a{color:#086259}h1{font-size:28px;margin:4px 0}h2{font-size:20px}
nav,header{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
button,select{font:inherit;padding:7px 12px;border-radius:4px;border:1px solid #b3bdb4;color:inherit;background:#fff;cursor:pointer}
button[aria-pressed=true]{color:white;background:#1f4943}figure{margin:0;min-width:0}img{display:block;width:100%}section{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin:12px 0}
figcaption{font-weight:600;margin:4px 0}small{display:block;font-size:13px;color:#556460;font-variant-numeric:tabular-nums}
summary{cursor:pointer}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;padding:7px;border-bottom:1px solid #d5dcd4}td:first-child,th:first-child{text-align:left}tr.active{background:#dfebe5}
#duo{grid-template-columns:1fr 1fr;max-width:740px}#duo img{margin:10px 0}#duo select{width:100%}
#top{position:sticky;background:#f7f6f1f7;top:0;padding:10px 0;border-block:1px solid #c7d1c9}
@media(max-width:800px){section{grid-template-columns:repeat(3,minmax(0,1fr))}nav{gap:5px}button{padding:5px}body{margin:10px auto;padding:0 10px;font-size:14px}}
</style>
<header><small>V9.1.1 U100　/　40 步 ODE　/　5 组双人</small><a href="people.csv">逐人 CSV</a></header>
<h1>哪条分支改变了脸？</h1>
<p>每行对应同一个人，按目标图从左到右排列。点击脸部查看原图。数字为相对源脸的 GlintR100 和 w600k 余弦，越高越相似。人脸按固定位置裁剪并放大，没有修复或锐化。</p>
<nav id="top"></nav><p id="info"></p><div id="group"></div>
<nav id="modes"></nav><p id="note"></p>
<h2>自由对比</h2><nav id="people"></nav><section id="duo"><div><select id="left" aria-label="左图"></select><div id="one"></div></div><div><select id="right" aria-label="右图"></select><div id="two"></div></div></section>
<h2>当前样本 · seed 42</h2><div style="overflow:auto"><table><thead><tr><th>配置</th><th>人物 1 Glint</th><th>人物 2 Glint</th><th>人物 1 w600k</th><th>人物 2 w600k</th></tr></thead><tbody id="scores"></tbody></table></div>
<p>复跑全开是本轮配对基线。上轮全开与复跑存在小幅差异。全局三支在本轮保持 1。关 Hand 同时关闭该分支的先验增量。VAE 重建的数字是相对源图或目标原图自身的余弦。</p>
<script>
const db=DATA_HERE,el=id=>document.getElementById(id);
const names={grass:'草地牵手',overlap:'并肩交叠',open:'草地展开',heart:'双人比心',table:'餐桌近景'};
const labels={src:'源脸',target:'目标脸',base:'全旁路',full:'上轮全开',local:'仅局部分支',repeat:'复跑全开','face-off':'关 FaceID','face-half':'FaceID ×0.5','hand-off':'关 Hand','global-only':'关 Hand 和 FaceID','weak-body':'Body ×0.25 + 其余','without-body':'仅关 Body','vae-source':'源图重建','vae-target':'目标重建','repeat43':'全开 · 43','face-off43':'关 FaceID · 43'};
const modes={'开关对比':['src','target','base','repeat','face-half','face-off'],'Hand 影响':['src','base','repeat','hand-off','face-off','global-only'],'第二个种子':['src','target','repeat','face-off','repeat43','face-off43'],'压缩重建':['src','vae-source','target','vae-target','base','repeat']};
let c='grass',mode='开关对比',i=0;
const title=k=>labels[k]||k,fmt=x=>x==null?'—':x.toFixed(3);
function buttons(id,map,active,fn){el(id).replaceChildren();for(let [k,v] of Object.entries(map)){let b=document.createElement('button');b.textContent=v;b.setAttribute('aria-pressed',k===active);b.onclick=()=>fn(k);el(id).append(b)}}
function card(k,j){const r=db[c][j][k];return '<figure><figcaption>'+title(k)+'</figcaption><a href="'+r.link+'"><img alt="'+title(k)+'" src="'+r.thumb+'"></a><small>G '+fmt(r.g)+'　W '+fmt(r.w)+'</small></figure>'}
function pair(){el('one').innerHTML=card(el('left').value,i);el('two').innerHTML=card(el('right').value,i)}
function draw(){
buttons('top',names,c,k=>{c=k;draw()});buttons('modes',Object.fromEntries(Object.keys(modes).map(k=>[k,k])),mode,k=>{mode=k;draw()});
buttons('people',{'0':'人物 1','1':'人物 2'},String(i),k=>{i=Number(k);draw()});
el('info').textContent='目标脸框宽度 '+db[c].map(p=>p.repeat.width+' px').join(' / ')+'。目标图只用于定位与离线对照。';
el('group').innerHTML=db[c].map((p,j)=>'<section>'+modes[mode].map(k=>card(k,j)).join('')+'</section>').join('');
el('note').textContent='G 为 GlintR100，W 为独立 w600k。横线表示未评或不适用。身份相似度无法单独衡量五官是否自然。';
el('scores').innerHTML=Object.keys(db[c][0]).filter(k=>db[c][0][k].width).map(k=>'<tr class="'+(modes[mode].includes(k)?'active':'')+'"><td>'+title(k)+'</td>'+['g','w'].map(t=>db[c].map(p=>'<td>'+fmt(p[k][t])+'</td>').join('')).join('')+'</tr>').join('');pair()}
for(let k of ['left','right']){for(let id of Object.keys(db[c][0]))el(k).add(new Option(title(id),id));el(k).onchange=pair}
el('left').value='repeat';el('right').value='face-off';draw();
</script></html>"""


def main(old,root):
    rows=read(root/"people.json")
    db={}
    extra=[]
    for case in CASES:
        boxes=read(root/"inputs"/case/"check.json")["boxes"]
        folder=old/read(old/"summary.json")["cases"][case]["folder"]
        vae=read(root/"vae-check"/(case+".json"))
        result=[{},{}]
        for i,item in enumerate(result):
            def add(name,path,g=None,w=None,width=None,src=False):
                box=boxes["src_image" if src else "tgt_image"][i]
                thumb=Path("crops")/case/f"{i}-{name}.png"
                (root/thumb).parent.mkdir(parents=True,exist_ok=True)
                with Image.open(path) as image:
                    with (root/thumb).open("xb") as f:
                        crop(image,box).save(f,format="PNG")
                link=path.relative_to(root).as_posix() if root in path.parents else "../"+path.relative_to(root.parent).as_posix()
                item[name]=dict(thumb=thumb.as_posix(),link=link,g=g,w=w,width=width)
            add("src",folder/"src_image.png",src=True)
            add("target",folder/"tgt_image.png",read(root/"inputs"/case/"check.json")["source_to_target"][i][i],
                read(root/"landmarks"/case/"target.json")["rows"][i]["score"])
            for key in ("source","target"):
                path=root/"vae-check"/f"{case}-{key}.png"
                assert hashlib.sha256(path.read_bytes()).hexdigest()==vae[key]["sha256"]
                add("vae-"+key,path,vae[key]["cos"][i],src=key=="source")
            for row in rows:
                if row["case"]==case and row["person"]==i+1:
                    add(row["arm"],root.parent/row["image"],row["cos"],row["w600k"],round(row["face_width"]))
            seed_noise=set()
            for k in ("repeat","face-off"):
                path=root/"confirm"/case/(k+".png")
                r=read(path.with_suffix(".json"))
                assert r["seed"]==43 and r["condition"]==read(folder/"target.json")["condition"]["sha256"]
                assert r["parent"]==read(root/"a/lock.json")["parent"]
                assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
                seed_noise.add(r["noise"])
                second=read(root/"landmarks"/case/(k+"43.json"))
                assert second["sha256"]==r["sha256"]
                add(k+"43",path,r["detail"]["id_cosine"][i],second["rows"][i]["score"])
            assert len(seed_noise)==1
            extra.append(dict(case=case,person=i+1,on=item["repeat43"]["g"],off=item["face-off43"]["g"],
                              w_on=item["repeat43"]["w"],w_off=item["face-off43"]["w"]))
        db[case]=result
    with (root/"seed43.json").open("x") as f:
        json.dump(extra,f,indent=2)
    with (root/"index.html").open("x",encoding="utf8") as f:
        f.write(PAGE.replace("DATA_HERE",json.dumps(db,allow_nan=False)))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
