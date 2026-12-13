"""Verify group coverage and compare model-proposed boxes to the frozen SDPose geometry."""
from collections import Counter
import base64
from copy import deepcopy
from hashlib import sha256
import argparse
import json
from pathlib import Path
from statistics import median

from agy_group import IDS, MODELS, group_schema, make_panel
from src.pose_control.qwen21_semantic_rl.judge.auth import prepare_images
from compare_judges import bind, read, write
from strict_rejudge import jobs, proof
from strict_report import checked, LEG_CASES, stats, SEEDS
from src.pose_control.qwen21_semantic_rl.config import sha256_json
from src.pose_control.qwen21_semantic_rl.judge import strict
from src.pose_control.qwen21_semantic_rl.judge.schema import validate_box


def iou(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])
    inside = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return inside / (area(a)+area(b)-inside)


def decode(payload):
    data = deepcopy(payload)
    if set(data) != {"candidates", "ranking"} or sorted(data["ranking"]) != sorted(IDS.values()):
        raise ValueError("Invalid ranking or missing candidate")
    by_id = {v: k for k,v in IDS.items()}
    if sorted(x["id"] for x in data["candidates"]) != sorted(by_id):
        raise ValueError("Missing, unknown or duplicated candidate")
    results = {}
    for item in data["candidates"]:
        seed = by_id[item.pop("id")]
        if item.keys() != strict.PARTS.keys():
            raise ValueError(f"Unexpected sections in {seed}")
        boxes = {}
        for stage, parts in strict.PARTS.items():
            if stage == "preserve":
                continue
            for name in parts:
                box = item[stage][name].pop("bbox")
                if box is not None:
                    validate_box(box)
                boxes[name] = box
        result = strict.adjudicate(item)
        result.update(boxes=boxes, counts=item["structure"], rank=data["ranking"].index(IDS[seed])+1)
        results[seed] = result
    return results


def check_session(meta, files, model):
    if (meta["code"] != 0 or meta["status"] != "SUCCESS" or meta["requested"] != MODELS[model]
            or meta["init"].get("model") != MODELS[model] or meta.get("num_turns") != 1
            or meta["effort"] != "high" or not meta["unchanged"]
            or meta["session_sha"] == sha256(b"").hexdigest()):
        raise ValueError(f"{model} missing CLI verification")
    seen = set()
    for call in meta["calls"].values():
        if call["tool"] in ("read_file", "view_file") and call["state"] == "DONE" and not call.get("failed"):
            seen.update(call["files"])
    if seen != set(files):
        raise ValueError(f"{model} unverified files {set(files)-seen}")


def audit(boxes, results):
    counts = {}
    for suffix in ("body","face","hand","interaction"):
        overlaps, n, present = [], 0, 0
        for seed, row in results.items():
            for key, bbox in row["boxes"].items():
                if not key.endswith(suffix):
                    continue
                n += 1
                if bbox is None:
                    continue
                present += 1
                prior = boxes[seed][key]
                if prior and suffix != "body":
                    overlaps.append(iou(bbox, prior))
        counts[suffix] = dict(n=n, present=present, matched=len(overlaps),
                              median_iou=median(overlaps) if overlaps else None,
                              iou_ge_01=sum(x >= .1 for x in overlaps))
    return counts


def analyze(folder):
    manifest = read(folder / "manifest.json")
    root = folder.parent.parent
    directory, refs, images, _, _, policy = bind(root)
    joblist = list(jobs(root))
    proofs = {f"{n}-{s}": proof(p,s,a) for n,s,p,a in joblist}
    if (list(policy) != manifest["policy"] or manifest["inputs"] != sha256_json(proofs)
            or manifest["order"] != {str(k):v for k,v in IDS.items()}
            or manifest["schema"] != sha256_json(group_schema())):
        raise ValueError("Scoring protocol mismatch")
    files = manifest["files"]
    if len(files) != 18 or any(files[IDS[n]+".png"] != images[n-42].sha256 for n in SEEDS):
        raise ValueError("Wrong candidate image hashes")
    if files["source.png"] != refs[0].sha256 or files["pose.png"] != refs[1].sha256:
        raise ValueError("Wrong reference image hashes")
    tiles = {n: [] for n in SEEDS}
    crops = {n: {} for n in SEEDS}
    for n,stage,_,assets in joblist:
        if stage != "preserve":
            tiles[n].extend(prepare_images(assets[1:], allowed_classes=[], external=False))
            crops[n].update({a.region_id:a.box for a in assets[1:]})
    for n in SEEDS:
        if sha256(make_panel(tiles[n])).hexdigest() != files[IDS[n]+"_detail.png"]:
            raise ValueError("Wrong detail sheet")
    prior = {}
    for seed, row in zip(SEEDS, read(directory/"credit.json")["candidates"], strict=True):
        prior[seed] = {("interaction" if k.endswith("interaction") else k.replace(":","_")):v["bbox_1000"]
                       for k,v in row["reference_regions"].items() if not k.endswith("background")}
    data, sessions, summaries = {}, {}, {}
    for model in (*MODELS, "deepseek", "qwen"):
        if model in MODELS:
            path = folder/model
            meta = read(path/"metrics.json")
            check_session(meta, files, model)
            sessions[model] = {k:v for k,v in meta.items() if k not in ("calls","workspace")}
            results = decode(read(path/"response.json"))
        else:
            results = checked(folder.parent/model, proofs)
        data[model] = results
        summaries[model] = stats(results)
        if model in MODELS:
            summaries[model]["boxes"] = audit(prior, results)
        summaries[model]["overall"] = dict(Counter(v["overall"] for v in results.values()))
    if len({x["session_sha"] for x in sessions.values()}) != 2:
        raise ValueError("Sessions not independent")
    return dict(results=data,sessions=sessions,summary=summaries,prior=prior,crops=crops,legs=sorted(LEG_CASES))


def box_gallery(report):
    """Self-contained SVG overlays on relative PNGs for printing and script-free review."""
    cards = []
    for seed in SEEDS:
        for model in MODELS:
            row = report["results"][model][seed]
            layers = []
            for key, box in row["boxes"].items():
                if not box:
                    continue
                x, y, right, bottom = [v * size / 1000 for v, size in zip(box, (544,736,544,736))]
                color = {"body": "#ff5334" if row["regions"][key]["errors"] else "#1befd0",
                         "hand":"#ff9030","face":"#ffdf2e","interaction":"#ff93f3"}[key.split("_")[-1]]
                layers.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{right-x:.3f}" height="{bottom-y:.3f}" '
                              f'fill="none" stroke="{color}" stroke-width="2.7"><title>{key}</title></rect>')
            cards.append(f'<figure><figcaption><strong>{seed} · {model.title()} High</strong></figcaption>'
                         f'<div class="photo"><img alt="{seed}" loading="lazy" '
                         f'src="../../rollout.attempt-01/rollouts/{seed-42:04d}/image.png">'
                         f'<svg viewBox="0 0 544 736">{"".join(layers)}</svg></div></figure>')
    return "".join(cards)


def example_svg(report, folder, seed=45):
    """Self-contained comparison of P2's limb boxes on the previously reviewed example."""
    image = folder.parent.parent / "rollout.attempt-01/rollouts" / f"{seed-42:04d}" / "image.png"
    source = base64.b64encode(image.read_bytes()).decode("ascii")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           'width="1148" height="848" viewBox="0 0 1148 848" font-family="Segoe UI, sans-serif">',
           '<rect width="1148" height="848" fill="#f5f6f2"/>',
           f'<defs><image id="sample" width="544" height="736" xlink:href="data:image/png;base64,{source}"/></defs>']
    for idx, model in enumerate(MODELS):
        row = report["results"][model][seed]
        label = row["regions"]["p2_body"]["raw_error"]
        svg.extend([f'<g transform="translate({20+564*idx},0)">',
                    f'<text x="0" y="39" fill="#173d40" font-size="26" font-weight="600">{model.title()} High</text>',
                    f'<text x="544" text-anchor="end" y="38" fill="#496165" font-size="18">Seed {seed}  /  P2</text>',
                    '<use xlink:href="#sample" y="56"/>'])
        box = row["boxes"]["p2_body"]
        coords = "No bbox"
        if box is not None:
            x,y,x2,y2 = [round(v*side/1000,2) for v,side in zip(box,(544,736,544,736))]
            coords = f"[{x}, {y}, {x2}, {y2}] px"
            svg.append(f'<rect x="{x}" y="{56+y}" width="{x2-x}" height="{y2-y}" stroke="#ff4a19" stroke-width="3" fill="none"/>')
        svg.extend([
                    f'<text x="0" y="826" fill="#952e14" font-size="19" font-weight="600">{label}</text>',
                    f'<text x="544" y="826" text-anchor="end" font-size="16" fill="#4a5f62">{coords}</text></g>'])
    return "".join(svg) + "</svg>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    report = analyze(folder)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    with (folder/"seed45.svg").open("x", encoding="utf8") as out:
        out.write(example_svg(report, folder))
    write(folder/"summary.json",report)
    with (folder/"review.html").open("x",encoding="utf8") as out:
        out.write(template.replace("__GALLERY__", box_gallery(report)).replace("__PAYLOAD__", payload))
