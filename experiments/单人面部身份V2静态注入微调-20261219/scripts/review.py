"""Generate a local, randomized side-by-side review without re-encoding any images."""

import csv
from html import escape
from pathlib import Path
import random
import sys
from urllib.parse import quote

from assets import digest, read, require


def image(path, root, css):
    url = quote(path.relative_to(root).as_posix())
    return f'<a href="{url}"><img class="{css}" src="{url}" loading="lazy" alt="点击查看原图"></a>'


def board(root):
    refs = read(root / "fixed.json")
    arms = sorted(p.parent for p in root.glob("*/metrics.json"))
    require(len(arms) >= 2, "at least two completed arms required")
    rng = random.Random(42)
    body = [
        "<!doctype html><meta charset=utf-8><title>单人身份盲评</title>",
        "<style>body{font:16px system-ui;color:#18302a;background:#f9f8f4}section{display:flex;gap:12px;overflow:auto}"
        "article{flex:none;text-align:center}img{display:block;object-fit:contain;margin:8px auto}"
        ".full{height:310px;width:230px}.face{width:112px;height:112px}h2{border-top:1px solid #bbb;padding-top:1em}</style>",
        "<h1>单人身份盲评</h1><p>每行随机打乱。先看谁更像源图本人，再对照目标头部朝向、表情和服饰。点击可查看原图。</p>",
    ]
    with (
        (root / "答案.csv").open("x", encoding="utf-8-sig", newline="") as keyfile,
        (root / "盲评表.csv").open("x", encoding="utf-8-sig", newline="") as sheet,
    ):
        key = csv.writer(keyfile)
        ballot = csv.writer(sheet)
        key.writerow(["样本", "列", "配置"])
        ballot.writerow(
            ["样本", "列", "身份还原", "复刻源脸角度", "目标头部方向", "表情", "服饰", "画面异常"]
        )
        for pid in sorted(refs):
            rng.shuffle(arms)
            body.append(f"<h2>{escape(pid)}</h2><section><article>目标图与源脸")
            body.append(image(root / (pid + "-target.png"), root, "full"))
            body.append(image(root / (pid + "-source.png"), root, "face") + "</article>")
            for i, arm in enumerate(arms):
                label = chr(65 + i)
                path = arm / (pid + ".png")
                require(digest(path) == read(path.with_suffix(".json"))["sha256"], pid)
                body.append("<article>" + label + image(path, root, "full"))
                face = arm / (pid + "-face.png")
                body.append((image(face, root, "face") if face.is_file() else "未匹配") + "</article>")
                key.writerow([pid, label, arm.name])
                ballot.writerow([pid, label] + [""] * 6)
            body.append("</section>")
    with (root / "index.html").open("x", encoding="utf8") as f:
        f.write("\n".join(body))


if __name__ == "__main__":
    board(Path(sys.argv[1]))
