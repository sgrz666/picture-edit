'use strict';
const $=s=>document.getElementById(s), txt=(v='')=>String(v??'').replace(/[<>&"]/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;'}[c])),
pct=(v,n=1)=>v==null?'—':(100*v).toFixed(n)+'%', div=(a,b)=>b?a/b:null, fraction=(a,b)=>a+'/'+b+' · '+pct(div(a,b)),f3=n=>n==null?'—':n.toFixed(3);
const labs={fused_fingers:'明显融合',narrow_adhesion:'窄缝粘连',normal_closed_fingers:'正常并指',natural_separated:'自然分离',unassessable_occluded:'指缝不可判'};
const slotTxt=s=>s.replace(':left_hand',' 左手').replace(':right_hand',' 右手').toUpperCase();
const groups={A:'整图',B:'原裁',C:'扩框'}, bodyNames={normal_body:'整图人体正常',local_only_defect:'局部缺陷',confirmed_whole_body_deformity:'整图人体异常'};
const isP=h=>['fused_fingers','narrow_adhesion'].includes(h.label), isU=h=>h.label==='unassessable_occluded',isV=a=>/^(vb|rgb)/.test(a);
const color=()=>$('color').value, vb=()=>color()==='space'?'vb':'rgb', vbName=()=>vb()==='vb'?'BGR':'RGB', arm=()=>$('arm').value;
const arms=()=>[color()+'A',color()+'B',color()+'C',vb()+'B',vb()+'C'],title=a=>(isV(a)?'VBench ':'HandCraft ')+groups[a.slice(-1)];
function thresh(a){return $('mode').value==='manual'?Number($('slider').value):$('mode').value==='pilot'?locked[a]:isV(a)?.3232:.25}
function measure(h,a=arm()){
 const q=h.scores[a],v=isV(a),t=thresh(a),seen=!!q&&(v||q[1]>t),bad=seen&&q[0]===1&&q[1]>t;
 let s=isU(h)?(bad?'不可判 · 告警':'不可判'):isP(h)?bad?'TP':'FN':bad?'FP':seen?'TN':'阴性缺框';
 return {seen,bad,s,conf:q?.[1]??null,risk:q?.[0]===1?q[1]:0,overlap:q?.[2],txt:!q?'无匹配框':v?'异常分 '+f3(q[1]):(seen?'':'低分 ')+(q[0]?'异常 ':'正常 ')+f3(q[1])}
}
const within=e=>{let n=+e.id.slice(5,8),p=n===2||n===7;return {all:true,rest:!p,strict:!p&&n!==9,pilot:p}[$('split').value]};
const subset=()=>frames.filter(within), pool=()=>subset().flatMap(e=>e.hands);
const count=(a,p)=>a.filter(p).length;
let current='Task_007/C04',list=[],imgs=new Map(),job=0,kind='PR';
function totals(data,a){
 const p=data.filter(isP),n=data.filter(h=>!isP(h)&&!isU(h)),u=data.filter(isU),closed=n.filter(h=>h.label==='normal_closed_fingers'),alarm=h=>measure(h,a).bad,seen=h=>measure(h,a).seen;
 return {p:p.length,n:n.length,u:u.length,tp:count(p,alarm),fp:count(n,alarm),ua:count(u,alarm),dp:count(p,seen),dn:count(n,seen),covered:count(data,seen),cl:count(closed,alarm),cn:closed.length}
}
function summary(){
 const data=pool(),q=totals(data,arm()),r=stats.split[$('split').value][arm()].rank;
 $('missing').innerHTML='<tr>'+['方法','阳性缺框','阴性缺框','检出后召回','检出后正常告警','明显融合命中','窄缝命中'].map(s=>'<th>'+s+'</th>').join('')+'</tr>'+arms().map(a=>{
   const m=totals(data,a), hits=lab=>{const u=data.filter(h=>h.label===lab);return count(u,h=>measure(h,a).bad)+'/'+u.length};
   return '<tr>'+[title(a),m.p-m.dp,m.n-m.dn,fraction(m.tp,m.dp),fraction(m.fp,m.dn),hits('fused_fingers'),hits('narrow_adhesion')].map(v=>'<td>'+v+'</td>').join('')+'</tr>'}).join('');
 $('facts').innerHTML='<span><b>'+subset().length+'</b> 张</span><span>异常 <b>'+q.p+'</b></span><span>指缝正常 <b>'+q.n+'</b></span><span>不可判 <b>'+q.u+'</b></span><span>可判率 <b>'+pct(div(q.p+q.n,data.length))+'</b></span>';
 $('metrics').innerHTML='<thead><tr>'+['切换方法','阈值','召回率','正常告警率','精确率','并指告警','不可判告警','覆盖率'].map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+arms().map(a=>{
 let m=totals(data,a);return '<tr data-method="'+a+'" class="'+(a===arm()?'active':'')+'"><td><button data-a="'+a+'">'+title(a)+'</button></td>'+[thresh(a),fraction(m.tp,m.p),fraction(m.fp,m.n),pct(div(m.tp,m.tp+m.fp)),m.cl+'/'+m.cn,m.ua+'/'+m.u,fraction(m.covered,data.length)].map(x=>'<td>'+x+'</td>').join('')+'</tr>'}).join('')+'</tbody>';
 $('metrics').querySelectorAll('button').forEach(b=>b.onclick=()=>{$('arm').value=b.dataset.a;refresh()});
 let misc='阴性缺框 '+(q.n-q.dn)+'，在检出的阴性中告警 '+fraction(q.fp,q.dn)+'。阳性缺框 '+(q.p-q.dp)+'，计入漏报。';
 $('explain').innerHTML='<b>'+title(arm())+'</b>　'+(isV(arm())?'VBench 对每个输入裁片都给分，覆盖率指输出率，不验证框内是哪只手。':misc)+' 这里的阳性只指旧盲评中的粘连与融合。';
 $('curveTitle').textContent=title(arm());$('kind').textContent=kind+' ⇄';
 let xy=r.roc.map(([_,x,y])=>kind==='ROC'?[x,y]:[y,div(q.p*y,q.p*y+q.n*x)??1]);
 const mark=kind==='ROC'?[div(q.fp,q.n),div(q.tp,q.p)]:[div(q.tp,q.p),div(q.tp,q.tp+q.fp)];
 const xp=x=>32+238*x,yp=y=>126-115*y;
 const ticks=[0,.5,1].map(v=>'<path stroke="#cddce3" fill="none" d="M32 '+yp(v)+'H270M'+xp(v)+' 11V126"/><text x="6" y="'+(yp(v)+4)+'">'+v+'</text><text x="'+(xp(v)-4)+'" y="142">'+v+'</text>').join('');
 $('chart').innerHTML='<svg viewBox="0 0 288 160" role="img" aria-label="'+kind+' 曲线" style="font-size:11px;fill:#536d80">'+ticks+'<polyline points="'+xy.map(([x,y])=>xp(x)+','+yp(y)).join(' ')+'" stroke="#007d72" stroke-width="2" fill="none"/>'+(mark.includes(null)?'':'<circle cx="'+xp(mark[0])+'" cy="'+yp(mark[1])+'" r="4" fill="#dd572d"/>')+'<text x="72" y="157">'+(kind==='ROC'?'横轴 误报率　纵轴 召回率':'横轴 召回率　纵轴 精确率')+'</text></svg>';
 $('rank').innerHTML='<p>AP '+f3(r.average_precision)+'　AUC '+f3(r.roc_auc)+'</p><p>探索上限 · 误报 ≤ 5% 时召回 '+pct(r.best_at_fpr['0.05'])+'</p>';
}
function match(h,e){
 if($('label').value&&h.label!==$('label').value)return false;
 let q=measure(h),s=$('status').value;
 if(!s)return true;
 if(s==='miss')return !q.seen;
 if(s==='unknown')return isU(h)&&q.bad;
 if(s==='uncertain')return (e.dets[arm()]||h.dets[arm()]||[]).some(b=>['outside','ambiguous'].includes(b.state)&&b.p>thresh(arm()));
 if(s==='severe')return h.v2?.is_severe_deformity;
 if(s==='crowd')return h.overlap>=.5;
 if(s==='count')return h.count.tips!=null;
 return q.s===s
}
function refresh(){
 summary();
 let a=subset().map(e=>({e,h:e.hands.filter(h=>match(h,e))})).filter(x=>x.h.length);
 const method=$('sort').value;
 if(method!=='task'){
 const score=x=>method==='quality'?Math.min(...x.h.map(h=>h.quality??6)):Math.max(...x.h.map(h=>measure(h).risk));
 a.sort((x,y)=>(method==='high'?-1:1)*(score(x)-score(y)))}
 list=a;
 if(!a.some(v=>v.e.id===current))current=a[0]?.e.id;
 $('case').innerHTML=a.map(v=>'<option>'+v.e.id+'</option>').join('');
 $('pos').textContent=a.length+' 张 · '+a.reduce((n,x)=>n+x.h.length,0)+' 个符合条件的手位';
 display()
}
function select(id){current=id;display()}
function display(){
 const i=list.findIndex(x=>x.e.id===current);
 $('case').value=current||'';$('prev').disabled=i<=0;$('next').disabled=i<0||i===list.length-1;
 $('pages').innerHTML=list.map((x,k)=>'<button class="'+(k===i?'selected':'')+'" data-id="'+x.e.id+'">'+x.e.id.slice(5,8)+' · '+x.e.id.slice(-2)+'</button>').join('');
 $('pages').querySelectorAll('button').forEach(b=>b.onclick=()=>select(b.dataset.id));
 const id=++job;
 if(i<0){$('picture').innerHTML='<p class="wide">没有符合条件的手位。可清除筛选或切换方法。</p>';return}
 draw(list[i].e,id).catch(err=>{if(id===job)$('picture').innerHTML='<p class="error">'+txt(err.message)+'</p>'})
}
function getImage(url){
 if(!imgs.has(url)){
 if(imgs.size>=10)imgs.delete(imgs.keys().next().value);
 imgs.set(url,new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(Error('缺少 '+url+'，请保留 assets 文件夹'));im.src=url}))}
 return imgs.get(url)
}
function mk(t,c,html=''){const e=document.createElement(t);if(c)e.className=c;e.innerHTML=html;return e}
function region(g,b,text,col,unit,off=0){
 let [x,y,r,v]=b;
 g.save();g.strokeStyle=col;g.lineWidth=2*unit;g.strokeRect(x,y,r-x,v-y);
 if(text){
 g.font='bold '+(11.5*unit)+'px Arial';let w=g.measureText(text).width+6*unit;
 x=Math.max(0,Math.min(x,g.canvas.width-w));y=Math.max(0,Math.min(g.canvas.height-15*unit,y+off*15*unit));
 g.fillStyle=col;g.fillRect(x,y,w,15*unit);g.fillStyle='#101b22';g.fillText(text,x+3*unit,y+11.5*unit)}
 g.restore()
}
function figure(parent,name,im,b,ds=[],sub='',target=null,rois=null,tips=false){
 let fig=mk('figure'),cap=mk('figcaption','',txt(name)+' <small>'+txt(sub)+'</small>');fig.append(cap);parent.append(fig);
 if(!im){fig.append(mk('div','missing','历史清单无 GT 路径<br>未用骨架代替'));return}
 const button=mk('button');button.title='点击放大 '+name;button.setAttribute('aria-label',button.title);
 function paint(large,twice){
 let c=document.createElement('canvas'),[x,y,r,v]=b||[0,0,im.width,im.height],w=r-x,H=v-y;
 const scale=large?(twice?2:Math.max(1,760/Math.max(w,H))):Math.max(1,500/Math.max(w,H));
 c.width=Math.round(w*scale);c.height=Math.round(H*scale);
 let g=c.getContext('2d');g.imageSmoothingEnabled=false;g.drawImage(im,x,y,w,H,0,0,c.width,c.height);
 const unit=Math.max(c.width,c.height)/(large?800:Math.max(220,H/w>1.2?315:230));
 const translate=a=>a.map((p,i)=>(p-(i%2?y:x))*scale);
 if(rois&&$('roi').checked)rois.forEach((h,i)=>region(g,translate(h.box),'H'+(i+1),'#81c0ff',unit));
 if($('boxes').checked){
 let idx=0;
 for(const d of [...ds].reverse()){
 let low=!tips&&d.p<=thresh(color()+(d.view||'A'));if(low&&!$('faint').checked)continue;
 let box=translate(d.xy),assigned=(!target||target===d.owner)&&d.state==='target';
 let col=tips?'#5bdeff':!assigned?'#ffd056':d.c?'#ff6867':'#37e6ac';
 if(low)g.globalAlpha=.56;
 if(target){box=[Math.max(0,box[0]),Math.max(0,box[1]),Math.min(c.width,box[2]),Math.min(c.height,box[3])];if(box[2]<=box[0]||box[3]<=box[1]){g.globalAlpha=1;continue}}
 region(g,box,tips&&!large?'':(tips?'':(d.c?'! ':'N '))+d.p.toFixed(large?3:2),col,unit,low?1:0);idx++;g.globalAlpha=1;
 }}
 return c}
 button.append(paint(false,false));fig.append(button);
 button.onclick=()=>{let big=false;const zoom=()=>{$('zoom').classList.toggle('big',big);$('zoom').replaceChildren(paint(true,big));$('actual').textContent=big?'适应窗口':'放大两倍'};$('caption').textContent=current+'　'+name+'　'+sub;$('actual').onclick=()=>{big=!big;zoom()};zoom();$('modal').showModal()}
}
function tag(text,c=''){return '<span class="tag '+c+'">'+txt(text)+'</span>'}
const yes=v=>v==null?'未答':v?'是':'否';
const bd={outside:'框外',duplicate:'重复',ambiguous:'存疑',other:'邻手',target:'匹配'};
function rawBoxes(dets){
 return dets.map(d=>txt((d.c?'异常 ':'正常 ')+f3(d.p)+' · '+bd[d.state]+(d.owner?' '+slotTxt(d.owner):'')+' · ['+d.xy.map(Math.round).join(', ')+']')).join('　/　')||'没有原始框'
}
async function draw(e,id){
 const [im,...refs]=await Promise.all([getImage(e.pic),...Object.values(e.refs).map(p=>p?getImage(p):null)]);
 if(id!==job)return;
 const panel=$('picture');panel.replaceChildren();
 const top=mk('div','line wide','<h3>'+e.id+'</h3>'+tag(bodyNames[e.body])+ '<small>绿 正常　红 异常　黄 未配对、重复或邻手　蓝 历史框或指尖</small>');panel.append(top);
 const grid=mk('div','grid');panel.append(grid);
 ['源图 A','目标 GT B','目标骨架'].forEach((n,i)=>figure(grid,n,refs[i]));
 figure(grid,'原生成图',im,null,[],e.wh.join(' × '));
 figure(grid,'整图检测',im,null,e.dets[color()+'A'],color()==='space'?'作者传法':'BGR 对照',null,e.hands);
 panel.append(mk('p','boxnotes','前三列仅供对照，检测只读生成图及其裁片。骨架沿用历史展示文件，未重新估计。'+txt(e.note)));
 panel.append(mk('details','', '<summary>查看整图全部检测框和原图坐标</summary><p>'+rawBoxes(e.dets[color()+'A'])+'</p>'));
 e.hands.forEach((h,index)=>{
 const matches=match(h,e),q=measure(h),s=mk('div','hrow'+(matches&&($('status').value||$('label').value)?' selected':''));
 panel.append(s);
 const conf=vb()+'B',x=h.box,y=h.expanded,t=h.count;
 s.append(mk('div','line','<h3>H'+(index+1)+'　'+slotTxt(h.slot)+'</h3>'+tag(labs[h.label],isP(h)?'red':isU(h)?'amber':'green')+tag(title(arm())+' · '+q.s,q.s==='FP'||q.s==='FN'?'red':q.bad?'amber':'')+(h.overlap>=.5?tag('手框高度重叠','amber'):'')+'<small>'+ (x[2]-x[0])+' × '+(x[3]-x[1])+' px</small>'));
 const g=mk('div','grid');s.append(g);
 figure(g,'原始裁片',im,x);
 figure(g,'A 整图回映',im,x,e.dets[color()+'A'],measure(h,color()+'A').txt,h.slot);
 figure(g,'B 原裁检测',im,x,h.dets[color()+'B'].map(d=>({...d,view:'B'})),measure(h,color()+'B').txt,h.slot);
 figure(g,'C 扩框检测',im,y,h.dets[color()+'C'].map(d=>({...d,view:'C'})),measure(h,color()+'C').txt,h.slot);
 figure(g,'指尖',im,x,(t.tips||[]).map(d=>({...d,xy:d.local.map((p,j)=>p+x[j%2])})),t.tips==null?'未进入计数':t.tips.length+' 个框',null,null,true);
 g.append(mk('div','summary','<strong>VBench · '+vbName()+'</strong><br>原裁 '+f3(h.scores[conf][1])+'　扩框 '+f3(h.scores[vb()+'C'][1])+'<br>可计数分 '+f3(t.ready)+(t.pad?' · 已补边':'')+'<br>DeQA 画质 '+(h.quality==null?'待核验':f3(h.quality)+' / 5')+'<br>历史 C1 融合 '+(h.gem?yes(h.gem.diagnosis.fused_or_merged):'无记录')+'<br>V2 严重异常 '+(h.v2?yes(h.v2.is_severe_deformity):'无记录')));
 if(h.note||h.v2?.is_severe_deformity)s.append(mk('p','boxnotes',(h.note?'<b>V3</b>　'+txt(h.note):'')+(h.v2?.is_severe_deformity?'　<b>V2</b>　'+txt(h.v2.note):'')));
 let extra='<summary>历史判断与检测框明细</summary>';
 if(h.v2)extra+='<p>V2　'+txt(h.v2.note)+'</p>';
 if(h.gem){
 const d=h.gem.diagnosis;
 extra+='<p>Gemini C1 · 数量异常 '+yes(d.extra_or_missing_finger)+'　融合 '+yes(d.fused_or_merged)+'　弯折 '+yes(d.abnormal_bending)+'　掌形 '+yes(d.palm_deformity)+'　腕部断开 '+yes(d.wrist_disconnect)+'　纹理分 '+txt(h.gem.attributes_raw?.texture?.score??'未答')+'</p><p>'+txt(h.gem.evidence)+'</p>'
 }else extra+='<p>没有能对齐的 V2 / Gemini C1 历史记录。</p>';
 extra+='<p>原框 ['+h.box+']　扩框 ['+h.expanded+']　与其他手框最大 IoU '+f3(h.overlap)+'</p>';
 for(let v of ['B','C'])extra+='<p>'+v+'　'+rawBoxes(h.dets[color()+v])+'</p>';
 s.append(mk('details','',extra))
 })
}
function setMethods(){
 let old=arm(),idx=old?old.slice(-1):'A',keep=isV(old)?vb():color();
 $('arm').innerHTML=arms().map(a=>'<option value="'+a+'">'+title(a)+'</option>').join('');
 $('arm').value=keep+idx
}
$('label').innerHTML='<option value="">全部盲标</option>'+Object.entries(labs).map(([k,v])=>'<option value="'+k+'">'+v+'</option>').join('');
for(const name of ['split','mode','arm','status','label','sort'])$(name).onchange=()=>{if(name==='sort'||name==='status')current=null;refresh()};
for(const name of ['boxes','faint','roi'])$(name).onchange=display;
$('slider').oninput=()=>{$('threshold').value=$('slider').value;$('mode').value='manual';refresh()};
$('threshold').onchange=()=>{$('slider').value=$('threshold').value;$('slider').oninput()};
$('color').onchange=()=>{setMethods();refresh()};
$('kind').onclick=()=>{kind=kind==='PR'?'ROC':'PR';summary()};
$('case').onchange=()=>select($('case').value);
$('prev').onclick=()=>select(list[$('case').selectedIndex-1].e.id);
$('next').onclick=()=>select(list[$('case').selectedIndex+1].e.id);
$('close').onclick=()=>$('modal').close();
document.onkeydown=e=>{if($('modal').open||/INPUT|SELECT/.test(e.target.tagName))return;if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click()};
$('csv').onclick=()=>{
 const lines=[['候选','手位','指缝盲标','方法','阈值','状态','检出','告警','框置信度或异常分','可计数','指尖框数','画质','旧C1融合']];
 for(let x of list)for(let h of x.h){const q=measure(h);lines.push([h.id,h.slot,labs[h.label],arm(),thresh(arm()),q.s,+q.seen,+q.bad,q.conf,h.count.ready,h.count.tips?.length,h.quality,h.gem?.diagnosis.fused_or_merged])}
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+lines.map(z=>z.join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));a.download='手位_'+$('split').value+'_'+arm()+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
const ct=stats.count.all,qual=stats.quality;
$('history').innerHTML='<h2>其他证据 · 全量</h2><p class="wide">CountHallu 放行 '+ct.gate+' / '+ct.n+' 个裁片，恰好五个指尖框的有 '+(ct.tips[5]||0)+' 个。指尖框数只供检查。'+(qual?'DeQA 与 '+qual.vs_c1_texture.n+' 个历史 C1 纹理分的 Spearman 相关为 '+f3(qual.vs_c1_texture.srcc)+'。':'')+'</p><p>能与 C1 对齐的 160 个手位中，指缝可判 101 个。历史融合项命中 8 / 10，指缝正常告警 8 / 91，8 个可判手位未回答。历史输入包含额外上下文，不能作为单手人评分。</p>';
document.querySelectorAll('[data-jump]').forEach(btn=>btn.onclick=()=>{
 $('split').value='all';$('mode').value='default';$('color').value='space';$('status').value='';$('label').value='';$('sort').value='task';$('boxes').checked=true;$('faint').checked=false;
 setMethods();$('arm').value='spaceA';current=btn.dataset.jump;refresh();$('detail').scrollIntoView()
});
setMethods();refresh();
