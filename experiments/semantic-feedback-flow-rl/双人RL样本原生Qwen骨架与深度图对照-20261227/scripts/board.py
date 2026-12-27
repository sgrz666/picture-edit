"""Build local review sheets from full-resolution PNGs. Run on Windows."""
import hashlib, html, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[1]
out = root/'output/paired'
report = root/'report'
report.mkdir(exist_ok=True)
scores = json.loads((out/'scores.json').read_text(encoding='utf8'))['results']
page = ['''<!doctype html><meta charset=utf-8><title>骨架与深度图对照</title>
<style>body{margin:3%;background:#f6f5f0;color:#183436;font:16px/1.6 system-ui}
section{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}
figure{margin:0} img{width:100%;display:block} summary{cursor:pointer} pre{white-space:pre-wrap}
details{margin:18px 0 50px}b{color:#a34523}</style>
<h1>双人动作迁移 · 骨架与深度图</h1>
<p>原生 Qwen-Image-2.1　/　40 步　/　每对共用提示词和种子　/　点击图片打开原图</p>
<p>目标 B 用于估计深度和提供目标关节，未直接输入 Qwen。历史 RL 图仅供参照。分数为距离目标不超过画面对角线 2% 的 Body17 关节数 / 目标有效点数。</p>''']
font = lambda n: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
for case,title in [('1291','向外展臂'),('1410','单侧抬膝')]:
    d = out/case
    meta = json.loads((d/'case.json').read_text(encoding='utf8'))
    w,h = meta['rect'][2:]
    col = 330
    height = int(312*h/w)
    board = Image.new('RGB',(col*5+24,2*height+220),'#f6f5f0')
    draw = ImageDraw.Draw(board)
    draw.text((20,12),f'{case}   {title}      /      Qwen-Image-2.1     40 步',font=font(32),fill='#173338')
    page.append(f'<h2>{case}　{title}</h2><section>')
    items = [('source','源图 A'),('target','目标 B'),('pose','目标骨架'),('u16','历史 RL · U16'),('depth','目标深度')]
    for seed in [20261214,20261215]:
        for arm in ['1_骨架','2_深度']:
            items.append((f'{arm}_{seed}',f'{arm[2:]}   ·   {seed}'))
    for i,(file,label) in enumerate(items):
        path = d/(file+'.png')
        im = Image.open(path).convert('RGB')
        x,y = 20+(i%5)*col,70+(i//5)*(height+54)
        if i>=5:
            row, = [r for r in scores if r['case']==case and r['image']==path.name]
            assert row['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            assert im.size==(w,h)
            label += f"    {row['hits02']}/{row['target']}"
        src = '../output/paired/'+case+'/'+path.name
        page.append(f'<figure><figcaption>{label}</figcaption><a href="{src}"><img src="{src}" alt="{label}"></a></figure>')
        draw.text((x,y),label,font=font(21),fill='#a34523' if '深度' in label else '#173338')
        board.paste(im.crop((0,0,w,h)).resize((312,height),Image.Resampling.LANCZOS),(x,y+36))
    draw.multiline_text((1345,height+185),'下排按种子配对\n\n左为骨架，右为深度\n\n分数为 Body17 命中数\n容差为画面对角线的 2%\n\n历史图不参与比较',font=font(20),fill='#173338',spacing=8)
    board.save(report/(case+'.jpg'),quality=94)
    page.append('</section><details><summary>查看两臂共用的提示词</summary><pre>'+html.escape(meta['prompt'])+'</pre></details>')
(report/'index.html').write_text('\n'.join(page),encoding='utf8')
