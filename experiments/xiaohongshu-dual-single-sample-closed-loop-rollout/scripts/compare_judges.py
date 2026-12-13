"""Compare the first Qwen-VL and DeepSeek critiques of a single, locked rollout."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import getpass
from html import escape
from itertools import combinations
import json
import math
import os
from pathlib import Path
from statistics import mean

from src.pose_control.qwen21_semantic_rl.config import JudgeBudgetSpec, JudgeConfigSpec, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
from src.pose_control.qwen21_semantic_rl.judge.backends import DEEPSEEK_REVISION
from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
from src.pose_control.qwen21_semantic_rl.judge.critique import critique_image
from src.pose_control.qwen21_semantic_rl.judge.rubric import RubricLock
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec, validate_rubric


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def bind(round_dir):
    catalog = round_dir / "catalog"
    manifest = read(catalog / "manifest.json")
    signature = manifest.pop("manifest_sha256")
    if sha256_json(manifest) != signature or signature != "1e180891886215ef63ef519877bd3d3d9a6b8bc3017d917cc2abf4cbf5b236df":
        raise ValueError("Expected the locked dual-person catalog")
    group, = manifest["groups"]
    directory = round_dir / "rollout.attempt-01" / "rollouts"
    raw = read(directory / "rubric.json")
    raw["regions"] = tuple(RegionSpec(**row) for row in raw["regions"])
    raw["reference_shas"] = tuple(raw["reference_shas"])
    qwen = RubricLock(**raw)
    qwen.check()
    validate_rubric(qwen.criteria)
    # Preserve the prompt and criteria byte-for-byte. Revision is part of each judge's signed lock.
    fields = asdict(qwen)
    del fields["sha256"]
    fields["model_revision"] = DEEPSEEK_REVISION
    deepseek = replace(qwen, model_revision=DEEPSEEK_REVISION, sha256=sha256_json(fields))
    deepseek.check()
    refs = []
    for key, label in (("source", "source"), ("pose", "pose guide")):
        item = group[key]
        refs.append(ImageAsset(label, catalog / (key + ".png"), item["upload_class"], item["sha256"]))
    if tuple(x.sha256 for x in refs) != qwen.reference_shas or group["prompt"] != qwen.original_prompt:
        raise ValueError("Condition differs from the locked rubric")
    images, metadata = [], []
    for i in range(8):
        folder = directory / f"{i:04d}"
        record = read(folder / "rollout.json")
        if record["seed"] != 42 + i or tuple(x["sha256"] for x in record["condition"]["references"]) != qwen.reference_shas:
            raise ValueError("Unexpected seed or image references")
        images.append(ImageAsset("generated", folder / "image.png", refs[0].upload_class, record["image"]["sha256"]))
        metadata.append((record["policy_version"], record["condition"]["condition_sha256"]))
    if len(set(metadata)) != 1:
        raise ValueError("Mixed policies or conditions")
    if sha256_json([x.sha256 for x in images]) != "ee06e49e886c6103d0bd003095e0b0f2df2f56a87ce6f05844ac1a7037ac5600":
        raise ValueError("The reviewed batch changed")
    for asset in refs + images:
        if sha256_bytes(asset.path.read_bytes()) != asset.sha256:
            raise ValueError(f"Asset changed: {asset.path}")
    return directory, refs, images, qwen, deepseek, metadata[0]


def summarize(pairs):
    values = defaultdict(list)
    for a, b in pairs:
        if a["status"] != "ok" or b["status"] != "ok":
            continue
        x, y = a["data"], b["data"]
        values["overall"].append((x["overall"], y["overall"]))
        for key, score in x["preservation"].items():
            other = y["preservation"][key]
            if None not in (score, other):
                values["preservation." + key].append((score, other))
        by_id = {r["region_id"]: r for r in y["regions"]}
        for row in x["regions"]:
            other = by_id[row["region_id"]]
            if row["evaluable"] and other["evaluable"]:
                key = "hands" if row["body_part"].endswith("_hand") else row["body_part"]
                values[key].append((row["score"], other["score"]))
    return {key: dict(n=len(rows), qwen=mean(x for x, _ in rows), deepseek=mean(y for _, y in rows),
                      mae=mean(abs(x-y) for x, y in rows), agree=sum(x == y for x, y in rows),
                      defect_disagreements=sum((x <= 2) != (y <= 2) for x, y in rows))
            for key, rows in values.items()}


def ranking(scores):
    paired = [(seed, a, b) for seed, a, b in scores if a is not None and b is not None]
    if not paired:
        return None
    comparisons = [(a-x)*(b-y) for (_, a, b), (_, x, y) in combinations(paired, 2)]
    best = [max(row[i] for row in paired) for i in (1, 2)]
    return dict(qwen_best=[s for s, a, _ in paired if a == best[0]],
                deepseek_best=[s for s, _, b in paired if b == best[1]],
                concordant=sum(d > 0 for d in comparisons), discordant=sum(d < 0 for d in comparisons),
                tied_on_either=comparisons.count(0))


def region_gates(directory, credit, pairs, rubric):
    """Replay only person and interaction eligibility, using the recorded SDPose matches."""
    import torch
    from src.pose_control.qwen21_semantic_rl.advantage import regional_advantages
    from src.pose_control.qwen21_semantic_rl.config import load_config
    from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit

    cfg = load_config(directory.parent / "config.json")
    if cfg.signature() != credit["config_signature"] or cfg.judge.model_revision != rubric.model_revision:
        raise ValueError("The recorded judge or training config changed")
    specs = tuple(s for s in rubric.regions if s.body_part != "background")
    result = {}
    for index, name in enumerate(("qwen", "deepseek")):
        items = [build_spatial_credit(specs, row["reference_regions"], pair[index]["data"],
                                      hw=tuple(credit["hw"]), cfg=cfg.region)
                 for row, pair in zip(credit["candidates"], pairs, strict=True)]
        _, stats = regional_advantages(torch.stack([item.scores for item in items]),
                                       min_valid=cfg.region.min_valid, std_floor=cfg.region.std_floor)
        result[name] = {}
        for i, spec in enumerate(specs):
            if index == 0:
                j = credit["region_ids"].index(spec.region_id)
                for key in ("active_regions", "valid_counts", "std"):
                    actual, recorded = stats[key][i], credit["region_statistics"][key][j]
                    if key == "std" and None not in (actual, recorded):
                        if math.isclose(actual, recorded, abs_tol=1e-14, rel_tol=0):
                            continue
                    if actual != recorded:
                        raise ValueError(f"Local replay differs from rollout for {spec.region_id}")
            result[name][spec.region_id] = dict(n=stats["valid_counts"][i], std=stats["std"][i],
                                                active=stats["active_regions"][i])
    return result


def review_page(report, pairs, rubric):
    labels = {"overall": "整图", "hands": "双手", "face": "面部", "body": "身体",
              "interaction": "交互", "background": "背景区域", "preservation.pose": "姿态保持",
              "preservation.identity": "身份保持", "preservation.clothing": "服饰保持",
              "preservation.background": "背景保持"}
    page = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>双人动作迁移 · 评分对照</title>
<style>
body{margin:32px auto;max-width:1040px;padding:0 4%;background:#faf9f5;color:#182a34;
font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2{line-height:1.25}h2{margin-top:2em}small{color:#54636a}a{color:#0a635d}
table{width:100%;border-collapse:collapse}td,th{text-align:right;padding:6px;border-bottom:1px solid #d2d9d8}
td:first-child,th:first-child{text-align:left}th{color:#3d5b65;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}img{width:100%;display:block}
.grid img{aspect-ratio:544/736;object-fit:contain;background:#e7e5de}
.side{display:grid;grid-template-columns:40% 1fr;gap:24px}.warn{background:#fbe4cf}
summary{cursor:pointer;color:#0a635d}article{border-top:2px solid #184756;margin-top:36px}
@media(max-width:760px){.grid{grid-template-columns:repeat(2,1fr)}.side{display:block}td,th{padding:4px;font-size:13px}}
</style><body id="top"><small>Qwen-Image-2.1　/　单样本双人闭环　/　种子 42–49</small>
<h1>Qwen3-VL 与 DeepSeek Flash 评分对照</h1>
<p>同一源图、姿态、候选和区域框。评分细则由本地 Qwen3-VL 在生成候选前拟定。仅比较首次评分，0 分最差，4 分最好。
缺失或不可评估记作 —，均值仅计双方均有效的配对。单个样本无法判定哪一方更准确。</p>
<table><tr><th>维度</th><th>配对数</th><th>Qwen</th><th>DeepSeek</th><th>平均绝对差</th><th>同分数</th></tr>"""]
    for key, row in report["paired"].items():
        page.append(f'<tr><td>{labels[key]}</td><td>{row["n"]}</td><td>{row["qwen"]:.2f}</td>'
                    f'<td>{row["deepseek"]:.2f}</td><td>{row["mae"]:.2f}</td><td>{row["agree"]}</td></tr>')
    page.append('</table><h2>整图分数遗漏了什么？</h2><p>逐图目检发现，种子 42、45、46、47、48、49 '
                '都残留了源图中向外伸出的腿或裤腿。对照 <a href="#s44">44</a> 与 <a href="#s45">45</a>，'
                '两边给这两张的整图分数分别相同，45 右侧却多了一条水平伸出的腿。'
                '目检仅作本批诊断，未参与训练或评分。</p>')
    page.append('<h2>哪些区域能给训练提供信号？</h2><p>沿用本轮 SDPose 匹配框、置信度和几何检查。'
                '至少 4 个有效候选，且归一化分数标准差大于 0.05。这里只复算人物和交互，DeepSeek 未参与更新。</p>')
    for name, rows in report["gates"].items():
        active = [key for key, row in rows.items() if row["active"]]
        title = "Qwen3-VL" if name == "qwen" else "DeepSeek"
        page.append(f'<p><b>{title}</b>　{len(active)} / {len(rows)}　{escape("、".join(active))}</p>')
    page.append('<h2>参考与候选</h2><p>点击候选查看明细。分数顺序为 Qwen / DeepSeek。</p><div class="grid">')
    for key, label in (("source", "源图 A"), ("pose", "目标骨架")):
        page.append(f'<a href="../catalog/{key}.png"><img alt="{label}" src="../catalog/{key}.png">{label}</a>')
    page.append('</div><br><div class="grid">')
    paths = [f"../rollout.attempt-01/rollouts/{i:04d}/image.png" for i in range(len(pairs))]
    for path, (seed, a, b) in zip(paths, report["seed_qwen_deepseek"], strict=True):
        text = f"{seed}　{a if a is not None else '—'} / {b if b is not None else '—'}"
        page.append(f'<a href="#s{seed}"><img alt="种子 {seed}" src="{path}">{text}</a>')
    page.append('</div><p>浅橙色表示只有一方判为明显缺陷（≤ 2 分）。点开区域名称可查看两边的证据。</p>')
    for i, (pair, path) in enumerate(zip(pairs, paths, strict=True)):
        page.append(f'<article id="s{i+42}"><h2>种子 {i+42}</h2><div class="side"><a href="{path}">'
                    f'<img alt="种子 {i+42}" src="{path}"></a><div><table><tr><th>区域</th><th>Qwen</th><th>DeepSeek</th></tr>')
        maps = [{r["region_id"]: r for r in (result["data"] or {}).get("regions", [])} for result in pair]
        for spec in rubric.regions:
            rows = [m.get(spec.region_id, {}) for m in maps]
            a, b = [row.get("score") for row in rows]
            warning = ' class="warn"' if None not in (a, b) and (a <= 2) != (b <= 2) else ""
            page.append(f'<tr{warning}><td><details><summary>{escape(spec.region_id)}</summary>')
            for name, row in zip(("Qwen", "DeepSeek"), rows):
                page.append(f'<p>{name} · {escape(row.get("visual_evidence") or "—")}</p>')
            page.append('</details></td>' + ''.join(f'<td>{v if v is not None else "—"}</td>' for v in (a, b)) + '</tr>')
        page.append("</table>")
        for name, result in zip(("Qwen", "DeepSeek"), pair):
            summary = (result["data"] or {}).get("summary") or result["error"] or "—"
            page.append(f'<p><b>{name}</b>　{escape(summary)}</p>')
        page.append('</div></div><a href="#top">回到总览</a></article>')
    return "\n".join(page) + "</body></html>"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("round", type=Path)
    parser.add_argument("--live", action="store_true", help="Authorize up to CNY 12 under this round's ledger")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    directory, refs, images, qwen, deepseek, policy = bind(args.round.resolve())
    out = directory.parents[1] / "comparison"
    print("Verified 8 candidates | rubric", qwen.sha256, flush=True)
    if args.live:
        cfg = JudgeConfigSpec(model_revision=DEEPSEEK_REVISION, cache_root=str(out / "cache"),
                              receipt_root=str(out / "receipts"), logprobs=False, max_tokens=6144,
                              max_retries=1, schema_retries=1, allowed_upload_classes=[x.upload_class for x in refs],
                              budget=JudgeBudgetSpec(max_total_tokens=8_000_000, max_cost_cny=12))
        if (out / "deepseek.json").exists():
            raise FileExistsError("This batch is already recorded")
        client = JudgeClient(cfg)
        if not os.environ.get("DEEPSEEK_API_KEY"):
            os.environ["DEEPSEEK_API_KEY"] = getpass.getpass("Judge key: ")

        def evaluate(image):
            result = critique_image(client, deepseek, image, source=refs[0], pose=refs[1])
            print(image.path.parent.name, result.status, result.error, flush=True)
            return result.record()

        first = evaluate(images[0])
        if first["error"] and first["error"] != "schema_validation":
            raise RuntimeError(first["error"])
        results = [first] + client.evaluate_many([lambda x=x: evaluate(x) for x in images[1:]])
        write(out / "deepseek.json", dict(rubric=asdict(deepseek), policy=policy, budget=client.ledger.summary(),
                                          images=[x.sha256 for x in images], results=results))
    if args.report:
        data = read(out / "deepseek.json")
        credit = read(directory / "credit.json")
        if (data["images"] != [x.sha256 for x in images] or data["rubric"]["sha256"] != deepseek.sha256
                or tuple(data["policy"]) != policy or (credit["policy_version"], credit["condition_sha256"]) != policy):
            raise ValueError("Comparison does not match the selected rollout")
        rows = credit["candidates"]
        if [r["candidate"] for r in rows] != [x.path.parent.name for x in images]:
            raise ValueError("Candidate order differs")
        pairs = list(zip([r["critique"] for r in rows], data["results"], strict=True))
        if any(a["rubric_sha"] != qwen.sha256 or b["rubric_sha"] != deepseek.sha256 for a, b in pairs):
            raise ValueError("Unexpected critique binding")
        scores = [[42+i, *((r["data"] or {}).get("overall") for r in pair)] for i, pair in enumerate(pairs)]
        report = dict(paired=summarize(pairs), ranking=ranking(scores), seed_qwen_deepseek=scores, budget=data["budget"],
                      gates=region_gates(directory, credit, pairs, qwen),
                      qwen_sha=qwen.sha256, deepseek_sha=deepseek.sha256)
        print(json.dumps(report, indent=2))
        if not (out / "summary.json").exists():
            write(out / "summary.json", report)
        if not (out / "review.html").exists():
            with (out / "review.html").open("x", encoding="utf-8") as f:
                f.write(review_page(report, pairs, qwen))


if __name__ == "__main__":
    main()
