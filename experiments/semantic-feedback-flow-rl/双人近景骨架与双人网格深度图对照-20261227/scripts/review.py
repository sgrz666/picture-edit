"""Build a local HTML review and lossless-source-linked JPEG contact sheets on Windows."""
import hashlib
import html
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

root=Path(__file__).resolve().parents[1]
out=root/'output/paired'
report=root/'report'
report.mkdir(exist_ok=True)
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def check(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,path

scores=read(out/'scores.json')['results']
cases={'026':'双人比 V','1387':'湖边靠头','319':'蛋糕前伸手','1291':'向外展臂','1410':'楼梯间抬膝'}
arms={'1_骨架':'骨架','2_网格深度':'双人 mesh 深度','3_全景深度':'上轮整图深度'}
seeds=[20261214,20261215]
font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
page=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>双人网格深度与骨架 · 原图对照</title>
<style>
body{max-width:1800px;margin:auto;padding:0 3%;font:16px/1.6 system-ui;color:#193336;background:#f8f8f5}
nav{position:sticky;top:0;background:#f8f8f5;padding:12px 0;border-bottom:1px solid #bbc9c7;z-index:1}
a{color:#006658}nav a{margin-right:22px}section{scroll-margin:68px;border-bottom:1px solid #bbc9c7;padding-bottom:30px}
.row{display:grid;gap:12px;grid-template-columns:repeat(var(--n),minmax(0,1fr));margin:16px 0;align-items:start}
img{width:100%;display:block}figure{margin:0}figcaption{padding:5px 0;font-weight:600}
button{font:inherit;margin:5px;padding:5px 12px;background:white;border:1px solid #aac4be;border-radius:5px;cursor:pointer}
button[aria-pressed=true]{background:#145949;color:white}
.stage{text-align:center;margin:10px auto;background:#e8eeeb;padding:12px}.stage img{max-height:76vh;object-fit:contain}
small{display:block;color:#4f6062;font-size:14px;font-weight:400}pre{white-space:pre-wrap}summary{cursor:pointer}
@media(max-width:780px){.row{grid-template-columns:repeat(2,1fr)}nav{position:static}}
</style><h1>双人网格深度与骨架</h1>
<p>Qwen-Image-2.1　·　40 步　·　每对共用 A、提示词和种子。点击图片查看原始 PNG。</p>
<p>目标 B 只用于提供目标几何和评分参考。深度图由两个 SMPL-X 网格渲染，近亮远暗，背景为黑色。上轮整图深度由单目模型估计，包含场景。</p>
<p>关节命中按画面对角线的 2% 计算。背景误差是与 A 的平均绝对像素差，范围 0–255，越低越接近 A。两项都不能衡量手指质量。</p><nav>''']
page.extend(f'<a href="#x{k}">{k} {v}</a>' for k,v in cases.items())
page.append('</nav>')
for case,title in cases.items():
    d=root/'data'/case
    meta=read(d/'case.json')
    rect=meta['rect']
    w,h=rect[2:]
    page.append(f'<section id="x{case}"><h2>{case}　{title}　{w} × {h}</h2>')
    inputs=[]
    for key,label in [('source','源图 A'),('target','目标 B'),('pose','目标骨架'),('depth','双人 mesh 深度')]:
        path=d/(key+'.png')
        check(path,meta['hashes'][key])
        inputs.append((path,label,''))
    rows=[inputs]
    for seed in seeds:
        row=[]
        for arm,label in arms.items():
            if arm.startswith('3') and not meta['reuse']:
                continue
            path=out/case/f'{arm}_{seed}.png'
            s,=[r for r in scores if r['case']==case and r['image']==path.name]
            check(path,s['sha256'])
            assert Image.open(path).size==(w,h)
            row.append((path,f'{label}  ·  {seed}',f"关节 {s['hits02']}/{s['target']}   背景误差 {s['bg_mae']:.1f}"))
        rows.append(row)
    if not meta['reuse']:
        rows=[inputs,rows[1]+rows[2]]
    col=460 if w>h else 340
    ht=round((col-12)*h/w)
    board=Image.new('RGB',(4*col+30,68+len(rows)*(ht+79)),'#f8f8f5')
    draw=ImageDraw.Draw(board)
    draw.text((20,10),f'{case}   {title}      /      40 步     {w} × {h}',font=font(30),fill='#193336')
    for j,row in enumerate(rows):
        page.append(f'<div class="row" style="--n:{4 if not j or not meta["reuse"] else 3}">')
        for i,(path,label,sub) in enumerate(row):
            href='../'+path.relative_to(root).as_posix()
            page.append(f'<figure><figcaption>{label}<small>{sub}</small></figcaption><a href="{href}"><img loading="lazy" src="{href}" alt="{label}"></a></figure>')
            x=20+i*col
            y=62+j*(ht+79)
            draw.text((x,y),label,font=font(20),fill='#9c441a' if 'mesh' in label else '#193336')
            draw.text((x,y+29),sub,font=font(17),fill='#4f6062')
            im=Image.open(path).convert('RGB').crop(rect)
            board.paste(im.resize((col-12,ht),Image.Resampling.LANCZOS),(x,y+56))
        page.append('</div>')
    if meta["reuse"]:
        draw.multiline_text((20+3*col,62+ht+140),'同一行使用相同种子\n\n关节命中容差为对角线的 2%\n背景误差越小越接近 A\n\n目标 B 未直接输入 Qwen',font=font(19),fill='#193336',spacing=7)
    board.save(report/f'{case}.jpg',quality=95)
    page.append('<details><summary>在同一位置切换原图，比较轮廓与背景</summary><div class="stage">')
    for path,label,_ in [item for row in rows for item in row]:
        src='../'+path.relative_to(root).as_posix()
        page.append(f'<button data-src="{src}" aria-pressed="false">{label}</button>')
    page.append('<img loading="lazy" alt="原图切换预览"></div></details>')
    page.append('<details><summary>查看各条件共用的完整提示词</summary><pre>'+html.escape(meta['prompt'])+'</pre></details></section>')
page.append("""<script>
for(const stage of document.querySelectorAll('.stage')){
  const buttons=stage.querySelectorAll('button'), image=stage.querySelector('img');
  for(const btn of buttons) btn.onclick=()=>{
    for(const other of buttons) other.setAttribute('aria-pressed',String(btn===other));
    image.src=btn.dataset.src;image.alt=btn.textContent;
  };
  buttons[4].click();
}
</script></html>""")
(report/'index.html').write_text('\n'.join(page),encoding='utf8')
