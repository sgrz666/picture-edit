"""Replay the single-sample gates for a blinded Hydrogen comparison. No training writes."""
import argparse
import base64
from hashlib import sha256
from html import escape
import json
from pathlib import Path

from PIL import Image
from compare_judges import read, write
from repair_judge import scored
from run_repair_group import CASES, WEIGHT
from src.pose_control.qwen21_semantic_rl.config import CorrectionConfigSpec
from src.pose_control.qwen21_semantic_rl.gates import _compare_independent


def gate(old, new, before, after, cfg):
    reasons = []
    independent = _compare_independent(before, after, cfg, reasons)
    a, b = (x["regions"]["interaction"]["score"] for x in (old,new))
    if None in (a,b) or min(old["confidence"],new["confidence"]) < cfg.min_confidence:
        reasons.append("双手交互证据不足")
    elif b-a < cfg.min_target_score_gain:
        reasons.append("交互提升不足")
    if new["overall"] < old["overall"]-cfg.max_overall_drop:
        reasons.append("整图退化")
    for key in ("identity","clothing","background"):
        x,y = (r["regions"][key]["raw_score"] for r in (old,new))
        if None in (x,y) or y < x:
            reasons.append({"identity":"身份","clothing":"服饰","background":"背景"}[key]+"保持未通过")
    if new["severe_structure"]:
        reasons.append("仍有严重人体结构问题")
    if new["unassessable"]:
        reasons.append("存在无法判断项")
    if new["decision"] == "reject":
        reasons.append("严格筛查未通过")
    for name, region in new["regions"].items():
        previous = old["regions"][name]["score"]
        if previous is not None and previous >= 3 and region["score"] is not None and region["score"] <= 1:
            reasons.append("新增严重缺陷")
            break
    return dict(passed=not reasons, reasons=list(dict.fromkeys(reasons)), independent=independent)


def analyze(folder):
    plan = read(folder/"plan.json")
    cfg = CorrectionConfigSpec(**plan["correction"])
    if cfg != CorrectionConfigSpec() or plan["parent"] != WEIGHT or plan["arms"] != list(CASES[1:]):
        raise ValueError("Correction contract differs from the fixed design")
    runs = read(folder/"generation.json")
    draft = read(folder/"draft/hydrogen/response.json")
    measurements = read(folder/"measurements.json")
    if measurements["evaluator"]["pose_backend"] != "sdpose":
        raise ValueError("Unexpected pose evaluator")
    scores = scored(folder)
    controls = [json.loads(line) for line in (folder.parent/"ablation.jsonl").read_bytes().splitlines()]
    rows = {}
    for i,name in enumerate(CASES):
        path = folder/"images"/(name+".png")
        measured = measurements["measurements"][name]
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != measured["sha256"]:
            raise ValueError("Metrics bound to a different image")
        trace = runs[name]["trace"] if i else None
        if trace:
            with Image.open(path) as im:
                rgb_sha = sha256(im.convert("RGB").tobytes()).hexdigest()
            if (rgb_sha != trace["rgb_sha256"] or digest != runs[name]["sha256"]
                    or trace["seed"] != plan["seed"] or trace["steps"] != plan["steps"]
                    or trace["mode"] != plan["modes"][i-1]
                    or trace["condition"]["prompt"] != plan["prompts"][i-1]
                    or trace["policy_version"] != controls[0]["sampler"]["policy_version"]
                    or trace["initial_noise_sha256"] != controls[0]["sampler"]["initial_noise_sha256"]):
                raise ValueError("Sampler trace mismatch")
            if i >= 4 and trace["condition"]["prompt"] != draft["repair"]:
                raise ValueError("The drafted prompt was not used")
            if i >= 5 and trace["condition"]["references"][-1]["sha256"] != rows[CASES[0]]["sha256"]:
                raise ValueError("Wrong failed image")
        result = scores[name]
        metrics = measured["metrics"]
        check = gate(scores[CASES[0]], result, rows[CASES[0]]["metrics"], metrics, cfg) if i else None
        rows[name] = dict(sha256=digest, metrics=metrics, judge=result, gate=check,
                          text=trace["condition"]["prompt"] if trace else controls[0]["prompt"],
                          mask=trace["error_mask"] if trace else None,
                          reproduced=digest == controls[i-1]["generated"]["sha256"] if 1 <= i <= 3 else None)
    return dict(plan=plan, draft=draft, rows=rows, evaluator=measurements["evaluator"],
                review=read(folder/"review/hydrogen/metrics.json")["usage"])


def page(report):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    cards = []
    for name, row in report["rows"].items():
        boxes = []
        judge = row["judge"]
        for part, box in judge["boxes"].items():
            if not box:
                continue
            x,y,r,b = box
            kind = part.split("_")[-1]
            color = {"body":"#ff5132" if judge["regions"][part]["errors"] else "#24eac5",
                     "hand":"#ffae34","face":"#fff044","interaction":"#ff8fff"}[kind]
            boxes.append(f'<rect class="{kind}" x="{x}" y="{y}" width="{r-x}" height="{b-y}" '
                         f'stroke="{color}" vector-effect="non-scaling-stroke" stroke-width="2" fill="none"/>')
        cards.append(f'<figure><figcaption>{escape(name)}</figcaption><div class="image"><img src="images/{name}.png" '
                     f'alt="{escape(name)}"><svg viewBox="0 0 1000 1000" preserveAspectRatio="none">{"".join(boxes)}</svg>'
                     f'</div><a href="images/{name}.png">查看原图</a></figure>')
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return template.replace("__CARDS__", "".join(cards)).replace("__DATA__", payload)


def comparison_svg(folder, report):
    """A portable three-column figure. The two masked methods differ only in editable area."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
             'width="1712" height="900" viewBox="0 0 1712 900" font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif">',
             '<rect width="1712" height="900" fill="#f8f9f6"/>']
    for i, name in enumerate((CASES[0], CASES[6], CASES[7])):
        row = report["rows"][name]
        data = base64.b64encode((folder/"images"/(name+".png")).read_bytes()).decode("ascii")
        sub = "原始失败候选" if not row["mask"] else f'可编辑 {row["mask"]["editable_tokens"]} / 1564 个 token'
        parts.extend([f'<g transform="translate({20+564*i},0)">',
                      f'<text x="0" y="40" font-size="24" font-weight="bold" fill="#123636">{escape(name)}</text>',
                      f'<text x="0" y="75" font-size="20" fill="#426361">{sub}</text>',
                      f'<image x="0" y="93" width="544" height="736" xlink:href="data:image/png;base64,{data}"/>',
                      f'<text x="0" y="870" font-size="21" fill="#123636">姿态 OKS {row["metrics"]["pose_oks"]:.4f}'
                      f'　背景 {row["metrics"]["background"]:.4f}</text></g>'])
    return "".join(parts) + "</svg>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    data = analyze(folder)
    html = page(data)
    write(folder/"report.json", data)
    with (folder/"修复对照.html").open("x", encoding="utf8") as f:
        f.write(html)
    with (folder/"蒙版范围对照.svg").open("x", encoding="utf8") as f:
        f.write(comparison_svg(folder, data))
