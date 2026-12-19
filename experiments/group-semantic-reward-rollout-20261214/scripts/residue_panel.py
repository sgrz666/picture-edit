"""Write a local, self-contained index over the verified ODE files."""
from html import escape
import json
from pathlib import Path


def visual_note(pair, seed, steps, arm):
    """Visual review of these exact frozen images only, not an automated detector."""
    if pair == "1420" and steps == 10 and arm != "replace":
        if seed == 20261214 and arm == "count":
            return "左侧半透明旧腿和靴子"
        return "左侧残留源人物或额外人物"
    if pair == "1354" and seed == 20261215 and (steps == 10 or arm != "replace"):
        return "右侧多出旧举臂与屈腿" if steps == 10 and arm != "replace" else "右侧多出旧举臂"
    if pair == "1374":
        if arm == "replace" and seed == 20261214:
            return "腰间多出下垂手"
        if arm != "replace" and (steps == 10 or seed == 20261215):
            return "右侧多出旧腿"
    return ""


def main():
    data = json.loads(Path("summary.json").read_bytes())
    arms = dict(original="历史原文", count="原文加人数限制", clean="只清理多余引用", replace="两图重写与背景修复")
    index = {(r["pair"], r["seed"], r["steps"], r["arm"]): r for r in data["records"]}
    prompts = {}
    for path in Path(".").glob("**/prompts.json"):
        for key, texts in json.loads(path.read_bytes()).items():
            prompts.setdefault(key.split("_")[4], {}).update(texts)
    assert len(index) == 48
    notes = {k: visual_note(*k) for k in index}
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>源姿态残留 · Step 11</title>
<style>body{max-width:1350px;margin:auto;padding:3vw;background:#f6f5f1;color:#182a33;font:16px/1.6 system-ui}
h2{margin-top:3em;border-bottom:1px solid #a8b3b6}nav{display:flex;gap:1em}a{color:#116458}
section{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}figure{margin:0}
img{display:block;width:100%;margin:6px 0}small{display:block}details{background:white;padding:.65em;margin:.6em 0}
summary{cursor:pointer}p{white-space:pre-wrap}table{border-collapse:collapse}td,th{padding:6px 1em;border-bottom:1px solid #ccd3d2}
@media(max-width:800px){section{grid-template-columns:repeat(2,1fr)}td,th{padding:3px}}</style>
<h1>源姿态残留 · 10 步与 40 步</h1>
<p>同一 Step 11 权重。每个样本和种子下的 8 张图使用相同初始噪声。点击图片查看原尺寸。人数为 SDPose 检测数，无法排除残肢。手势分衡量相对腕点的位置。</p>
<nav><a href="#p1420">1420</a><a href="#p1354">1354</a><a href="#p1374">1374</a></nav>
<p>目视统计明显的旧人物、残影和多余肢体，每张最多计一次。每格 3 对 × 2 个种子。重写版还改了动作描述，不能单独归因于补景指令。耗时包括评分和保存。</p>
<table><tr><th>提示词</th><th>步数</th><th>有残留</th><th>姿态 OKS</th><th>手势</th><th>手位</th><th>耗时/秒</th></tr>"""]
    for arm, label in arms.items():
        for steps in (10, 40):
            row = data["summary"][f"{arm}-{steps}"]
            fields = ("pose_oks", "hands_gesture", "hands_placement", "seconds")
            count = sum(bool(v) for k, v in notes.items() if k[2:] == (steps, arm))
            parts.append(f"<tr><td>{label}</td><td>{steps}</td><td>{count}/6</td>" +
                         "".join(f'<td>{row[k]["mean"]:.4f}</td>' for k in fields) + "</tr>")
    parts.append("</table>")
    for pair in ("1420", "1354", "1374"):
        parts.append(f'<h2 id="p{pair}">Pair {pair}</h2>')
        parts.append("<section>")
        for ref, title in (("source", "源图"), ("target_pose", "目标骨架")):
            path, = Path("../gpu1-three-20261218T163819Z/to-11").glob(
                f"batch-*/author*_{pair}_*/judge_workspace/references/{ref}.png")
            parts.append(f'<figure>{title}<img loading="lazy" src="{path.as_posix()}" alt="{title}"></figure>')
        parts.append("</section>")
        for arm, label in arms.items():
            parts.append(f'<details><summary>{label}</summary><p>{escape(prompts[pair][arm])}</p></details>')
        for seed in (20261214, 20261215):
            for steps in (10, 40):
                parts.append(f"<h3>种子 {seed} · {steps} 步</h3><section>")
                for arm, label in arms.items():
                    row = index[pair, seed, steps, arm]
                    path = Path(row["path"])
                    assert path.is_file()
                    note = notes[pair, seed, steps, arm]
                    status = f'<strong style="color:#9f3116">{note}</strong>' if note else "未见明显残留"
                    parts.append(f'<figure>{label}<a href="{path.as_posix()}"><img loading="lazy" '
                                 f'src="{path.as_posix()}" alt="{pair} {label} {steps}"></a>'
                                 f'{status}<small>检测 {row["pose_detections"]} 人 · 手势 {row["hands_gesture"]:.3f}</small></figure>')
                parts.append("</section>")
    with Path("visual.json").open("x", encoding="utf-8") as stream:
        json.dump([dict(**index[k], visual_note=v, residue=bool(v)) for k, v in notes.items()],
                  stream, ensure_ascii=False, indent=2)
    with Path("index.html").open("x", encoding="utf-8") as stream:
        stream.write("".join(parts) + "</html>")


if __name__ == "__main__":
    main()
