"""Offline native vs V2 review. Only link the existing unenhanced crops and renders."""

import argparse
import csv
from html import escape
from pathlib import Path
from urllib.parse import quote


def page(root, record, dest):
    with record.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    tiles = []
    for row in rows:
        group = row["组"]
        stem = row["样本"]
        v2 = "验证集最高身份分" if group == "测试集" else "静态身份第4000步"
        folder = root / group
        refs = [
            ("源脸", stem + "-source.png", stem + "-source.png"),
            ("原生 Qwen", "原生Qwen/" + stem + "-face.png", "原生Qwen/" + stem + ".png"),
            ("V2 · 4000", v2 + "/" + stem + "-face.png", v2 + "/" + stem + ".png"),
        ]
        figures = []
        for name, face, link in refs:
            if not (folder / face).is_file() or not (folder / link).is_file():
                raise FileNotFoundError(face)
            figures.append(
                f'<figure><a href="{quote(group + "/" + link)}" target="_blank">'
                f'<img loading="lazy" src="{quote(group + "/" + face)}" alt="{escape(name)}">'
                f"</a><figcaption>{name}</figcaption></figure>"
            )
        target = quote(group + "/" + stem + "-target.png")
        tiles.append(
            f'<article data-group="{group}" data-pick="{row["选择"]}" data-case="{stem}">'
            f'<header><span>{group} · {stem}</span><a target="_blank" href="{target}">目标图 ↗</a></header>'
            f'<div class="faces">{"".join(figures)}</div><p><b>{escape(row["选择"])}</b> '
            f"{escape(row['备注'])}</p></article>"
        )
    html = (
        """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>单人身份 V2 · 人脸对照</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:22px;background:#f6f5f1;color:#25312e;max-width:1560px;
font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:27px;margin:4px 0 8px}
p{margin:8px 0;color:#505751}section{position:sticky;top:0;padding:12px 0;background:#f6f5f1;display:flex;
align-items:center;gap:10px;flex-wrap:wrap}select,input{font:inherit;background:white;border:1px solid #c6ceca;
border-radius:5px;padding:5px 10px;max-width:100%}main{display:grid;gap:15px;
grid-template-columns:repeat(auto-fill,minmax(min(400px,100%),1fr))}
article{background:white;padding:14px;border:1px solid #dce0da;border-radius:8px}
header{display:flex;justify-content:space-between;align-items:center;color:#515956;font-size:13px}
a,b{color:#196553}figure{margin:0;flex:1;text-align:center}figcaption{font-size:13px}
.faces{display:flex;gap:6px;margin:12px 0}img{width:100%;aspect-ratio:1;display:block;margin-bottom:5px}
[hidden]{display:none}
</style><h1>哪张脸更像源图本人？</h1>
<p>左起为源脸、原生 Qwen、静态 V2。均为 112×112 对齐裁剪，未做超分或锐化。点生成脸看整图，点右上角看真实目标姿态。</p>
<p>选择来自助手逐张视觉复核，仅表示相对相似度。遮挡、转头和模糊可能影响判断。可切换到全部样本，不按识别分过滤。</p>
<section><select id="group" aria-label="样本集"><option>测试集</option><option>验证集</option><option value="">全部样本</option></select>
<select id="pick" aria-label="视觉选择"><option value="">全部判断</option><option>V2 更像</option><option>原生更像</option>
<option>难分</option><option>已知配置</option></select>
<input id="search" placeholder="输入样本编号" aria-label="样本编号"><output></output></section>
<main>"""
        + "".join(tiles)
        + """</main><script>
function show(){
 const val=id=>document.getElementById(id).value;
 let count=0;
 for(const a of document.querySelectorAll('article')){
   a.hidden=!!((val('group')&&a.dataset.group!==val('group'))||(val('pick')&&a.dataset.pick!==val('pick'))||
   !a.dataset.case.includes(val('search').trim()));
   if(!a.hidden)count++;
 }
 document.querySelector('output').textContent=count+' 对';
}
document.addEventListener('input',show);show();
</script></html>"""
    )
    with dest.open("x", encoding="utf8") as f:
        f.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    page(args.root, args.record, args.root / "人脸对照.html")
