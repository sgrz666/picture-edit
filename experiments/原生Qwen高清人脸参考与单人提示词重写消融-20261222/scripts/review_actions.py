"""Rebuild the local Stage 0 model comparison, using only frozen replies and ROI files."""
import hashlib
import html
import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
# Visual review on target B only. These are observations, not an independent test set.
VISIBLE = {"293", "469", "897", "1247", "1290"}
NOTES = {
    "079": "脸转向画面左侧，闭唇。画面左手握持，另一只在腰侧。",
    "342": "闭唇，画面左手托脸，另一只手搭在膝上。",
    "847": "闭唇微笑，双手向前伸，一上一下，前景有遮挡。",
    "1122": "眯眼闭唇笑，画面左上方比 V，另一只手不清楚。",
    "845": "低头睁眼，只有一只手的指形清晰。第二个手框落在肩发处。",
    "228": "画面左侧手横在眉额前，另一只撑在身侧。",
    "293": "张嘴露齿，画面左侧单根食指伸出，另一侧手指被遮挡。",
    "518": "眼睛睁开，嘴唇闭合，下颌旁露出弯曲的手指。",
    "349": "闭唇微笑，双掌贴面颊，头向画面左侧倾斜。",
    "469": "向画面右上方看，露齿笑。手指张开，近侧手背朝镜头。",
    "1247": "头向画面左上方仰起，唇间可见牙齿，双手靠拢。",
    "897": "向画面右上方仰望，上排牙齿清晰可见。右侧手指触及竖直表面。",
    "1290": "脸朝画面左侧，露齿，画面左侧掌心向上。",
    "489": "两手在身体两侧撑住，下压接触。嘴部未见牙齿。",
    "1238": "低头，画面右手指贴近下颌。另一只手大部分被遮挡。",
    "1086": "面向镜头，闭唇，画面左侧手搭在腿上，另一手被遮挡。",
}
SIDE = re.compile(r"\b(?:left|right) (?:hand|arm|wrist)\b", re.I)


def read(name, samples):
    results = {}
    for line in (REPORT / name).read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        pid = row["pair"]
        digest = samples[pid]
        if name == "face.jsonl":
            digest = hashlib.sha256((ROOT / "output/rois" / (pid + "_face_roi.png")).read_bytes()).hexdigest()
        if row["finish"] != "stop" or row["sha256"] != digest or pid in results:
            raise ValueError((name, pid))
        results[pid] = json.loads(row["raw"]), row["seconds"]
    if results.keys() != samples.keys():
        raise ValueError("Incomplete comparison")
    return results


def main():
    samples = {s["pair_id"]: s["target_rgb"]["sha256"] for s in
               json.loads((ROOT / "data/samples.json").read_text(encoding="utf8"))["val_16"]}
    reviewed = {v["pair_id"]: v for v in map(json.loads, (ROOT / "prompts/reviewed_actions.jsonl").read_text(encoding="utf8").splitlines())}
    if {k: v["target_sha256"] for k,v in reviewed.items()} != samples:
        raise ValueError("Reviewed samples mismatch")
    groups = {k: read(v, samples) for k, v in [
        ("PE 整图", "pe.jsonl"), ("PE 只看脸", "face.jsonl"), ("Glimmer 整图", "glimmer.jsonl")]}
    page = ['<!doctype html><meta charset="utf-8"><title>单人动作读图复核</title><style>body{font:16px/1.55 system-ui;margin:3%;color:#20334b}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd6de;padding:12px;vertical-align:top}th{position:sticky;top:0;background:#eaf3fc}img{max-width:160px;max-height:180px}mark{background:#ffd7bb}small{color:#526a88}</style>',
            '<h1>单人动作读图复核 · 16 对</h1><p>点击裁图查看原尺寸。橙色标出与本轮视觉复核不一致的露齿判断。下方仅统计露齿和英文左右用词，不代表整段动作准确率。只看脸组同时改变了提问范围。</p>']
    for name, rows in groups.items():
        errors = [pid.split("_")[1] for pid, (r, _) in rows.items()
                  if r["teeth"] != ("visible" if pid.split("_")[1] in VISIBLE else "hidden")]
        sides = sum(bool(SIDE.search(r.get("hands", ""))) for r, _ in rows.values())
        stat = f"{name} · 露齿符合 {len(rows)-len(errors)}/{len(rows)} · 误差或未知 {', '.join(errors) or '无'} · 平均 {mean(t for _,t in rows.values()):.2f} 秒"
        if name != "PE 只看脸":
            stat += f" · 出现 left/right hand、arm、wrist 的样本 {sides}"
        print(stat)
        page.append(f"<p>{stat}</p>")
    page.append("<table><tr><th>目标及局部</th><th>视觉复核</th>" + "".join(f"<th>{k}</th>" for k in groups) + "</tr>")
    for pid in samples:
        num = pid.split("_")[1]
        files = sorted((ROOT/"output/rois").glob(pid+"_*"))
        if not files:
            raise FileNotFoundError(pid)
        links = "".join(f'<a href="../output/rois/{p.name}"><img loading="lazy" src="../output/rois/{p.name}"></a>' for p in files)
        page.append(f"<tr><td>{links}</td><td><b>{num}</b><br>{NOTES[num]}<p><small>复核稿 · {html.escape(reviewed[pid]['action'])}</small></p></td>")
        for rows in groups.values():
            r, _ = rows[pid]
            fields = "<br>".join(html.escape(f"{k} · {v}") for k,v in r.items() if k != "hands")
            if r["teeth"] != ("visible" if num in VISIBLE else "hidden"):
                fields = f"<mark>{fields}</mark>"
            page.append(f'<td>{fields}<p><small>{html.escape(r.get("hands",""))}</small></p></td>')
        page.append("</tr>")
    (REPORT/"02_单人动作读图复核.html").write_text("".join(page)+"</table>", encoding="utf8")


if __name__ == "__main__":
    main()
