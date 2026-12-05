#!/usr/bin/env python3
"""Generate and score matched FoundHand holdout comparisons."""

import argparse
from collections import defaultdict
import hashlib
from html import escape
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset_contract import file_sha256, read_export
from evaluate_hands import hand_score, reference_joints
from verify_smoke import audit_weights, check_held_out


ARMS = ("baseline", "previous", "expanded")
LABELS = {"source": "A RGB", "pose": "B pose", "target": "B GT",
          "baseline": "Qwen base", "previous": "FoundHand step 1000", "expanded": "Expanded LoRA"}
ROLES = ("source", "pose", "target", *ARMS)
SEED = 42
STEPS = 20


def write_json(path, record):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")


def save(image, path):
    with path.open("xb") as handle:
        image.save(handle, format="PNG")


def verify_base(train, expected):
    import subprocess

    settings = dict(line.split("=", 1) for line in (train / "provenance.txt").read_text().splitlines()
                    if "=" in line)
    base = Path(settings["base"]).resolve(strict=True)
    manifest = train / "base.sha256"
    if file_sha256(manifest) != settings["base_manifest_sha256"] or settings["base_manifest_sha256"] != expected:
        raise ValueError("Frozen Qwen base manifest changed")
    filenames = [line[66:] for line in manifest.read_text().splitlines()]
    components = ("model_index.json", "processor", "scheduler", "text_encoder", "transformer", "vae")
    actual = sorted(file.relative_to(base).as_posix() for name in components
                    for file in ([base / name] if (base / name).is_file() else (base / name).rglob("*"))
                    if file.is_file())
    if actual != filenames:
        raise ValueError("Frozen Qwen base file list changed")
    verification = train / "base-verify.log"
    if [line.split(": ", 1)[0] for line in verification.read_text().splitlines()] != actual:
        raise ValueError("Missing successful training-time base verification")
    checked = verification.stat().st_mtime_ns
    if any(max((base / x).stat().st_mtime_ns, (base / x).stat().st_ctime_ns,
               (base / x).lstat().st_ctime_ns) > checked for x in actual):
        subprocess.run(["sha256sum", "--strict", "--check", str(manifest)], cwd=base, check=True)
    return base, settings


def prepare_cases(run, output, train_paths, base_sha, adapters):
    import pyarrow.parquet as pq

    cases = []
    for split in ("test", "validation"):
        data = run / "data" / split
        if not data.is_dir():
            continue
        export, paths = read_export(data, split)
        check_held_out(train_paths, paths)
        if export["condition_columns"] != ["source", "pose"] or export["pose_backend"] != "sdpose":
            raise ValueError(f"Unexpected FoundHand conditions for {split}")
        for number, row in enumerate(pq.read_table(paths).to_pylist(), 1):
            label = f"{split}-{number:02}"
            folder = output / "cases" / label
            folder.mkdir(parents=True)
            hashes = {}
            for role in ("source", "pose", "target"):
                blob = row[role]["bytes"]
                if hashlib.sha256(blob).hexdigest() != row[f"{role}_sha256"]:
                    raise ValueError(f"Changed input image in {row['id']}")
                with Image.open(io.BytesIO(blob)) as image:
                    if image.size != (512, 512):
                        raise ValueError(f"Unexpected input dimensions in {row['id']}")
                    save(image.convert("RGB"), folder / f"{role}.png")
                hashes[role] = file_sha256(folder / f"{role}.png")
            cases.append({
                "label": label, "id": row["id"], "split": split, "group": row["group"],
                "dataset": row["group"].split(":", 1)[0], "hand_type": row["hand_type"], "caption": row["caption"],
                "seed": SEED, "steps": STEPS, "target_joints": json.loads(row["pose_joints"]),
                "condition_columns": ["source", "pose"], "png_sha256": hashes,
                "dataset_sha256": export["dataset_sha256"], "base_manifest_sha256": base_sha,
                "adapter_sha256": adapters,
            })
    if not cases:
        raise ValueError("No independent FoundHand holdout data available")
    write_json(output / "selection.json", cases)
    return cases


def render_report(output, cases):
    report = output / "report"
    report.mkdir()
    groups = defaultdict(list)
    for case in cases:
        groups[case["split"], case["dataset"]].append(case)
    with (report / "index.html").open("x", encoding="utf-8") as handle:
        handle.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FoundHand holdout comparisons</title><style>
body{font:16px system-ui;color:#182922;background:#f5f8f5;margin:24px}
table{width:100%;table-layout:fixed;border-spacing:8px;margin-bottom:32px}
th{text-align:left}img{width:100%;aspect-ratio:1;display:block;background:black}
td{padding:0}caption{text-align:left;font-size:24px;font-weight:bold}
@media(max-width:750px){table{min-width:750px}section{overflow:auto}}
</style><h1>FoundHand holdout comparisons</h1>
<p>Shared A RGB, B pose and prompt. Seed 42 and 20 denoising steps.</p>
<p><a href="preview.png">Overview</a> · <a href="../selection.json">Sample manifest</a> ·
<a href="../scores.json">SDPose scores</a></p>""")
        for (split, dataset), examples in groups.items():
            heading = f"{dataset} {split} · {len(examples)} pairs"
            handle.write(f"<section><table><caption>{escape(heading)}</caption><thead><tr>")
            handle.write("".join(f"<th>{escape(LABELS[role])}</th>" for role in ROLES) + "</tr></thead><tbody>")
            for case in examples:
                handle.write(f'<tr><th colspan="{len(ROLES)}">{escape(case["label"])} · {escape(case["id"])}</th></tr><tr>')
                for role in ROLES:
                    path = f"../cases/{case['label']}/{role}.png"
                    handle.write(f'<td><a href="{path}"><img loading="lazy" alt="{escape(LABELS[role])}" src="{path}"></a></td>')
                handle.write("</tr>")
            handle.write("</tbody></table></section>")
        handle.write("</html>\n")

    tile, gap, margin = 248, 10, 20
    representatives = [examples[0] for examples in groups.values()]
    sheet = Image.new("RGB", (2 * margin + len(ROLES) * tile + (len(ROLES) - 1) * gap,
                              95 + len(representatives) * (tile + 35)), "#f5f8f5")
    draw = ImageDraw.Draw(sheet)
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    title = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), 31)
    regular = ImageFont.truetype(str(fonts / "DejaVuSans.ttf"), 18)
    draw.text((margin, 12), "FoundHand holdout comparisons", font=title, fill="#182922")
    for col, role in enumerate(ROLES):
        draw.text((margin + col * (tile + gap), 60), LABELS[role], font=regular, fill="#182922")
    for index, case in enumerate(representatives):
        y = 89 + index * (tile + 35)
        draw.text((margin, y), f"{case['dataset']} {case['split']}  {case['label']}",
                  font=regular, fill="#426557")
        for col, role in enumerate(ROLES):
            with Image.open(output / "cases" / case["label"] / f"{role}.png") as image:
                sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS),
                            (margin + col * (tile + gap), y + 25))
    save(sheet, report / "preview.png")


def generate(run):
    import torch
    from diffusers import QwenImage21Pipeline

    torch.set_num_threads(1)
    recipe = json.loads((run / "run-config.json").read_text())
    receipt = json.loads((run / "training-complete.json").read_text())
    if receipt["optimizer_updates"] != recipe["new_optimizer_updates"]:
        raise ValueError("Expansion checkpoint does not match the trained budget")
    weights = {"previous": run / "source/parent.safetensors", "expanded": Path(receipt["checkpoint"])}
    adapters = {"baseline": None, "previous": recipe["parent_lora_sha256"], "expanded": receipt["sha256"]}
    for arm, path in weights.items():
        if audit_weights(path)["sha256"] != adapters[arm]:
            raise ValueError(f"{arm} LoRA SHA mismatch")
    base, settings = verify_base(run / "train", recipe["base_manifest_sha256"])
    train, train_paths = read_export(settings["dataset"], "train")
    if train["dataset_sha256"] != settings["dataset_sha256"]:
        raise ValueError("Expanded train data fingerprint changed")
    output = run / "evaluation"
    output.mkdir()
    cases = prepare_cases(run, output, train_paths, recipe["base_manifest_sha256"], adapters)
    print(f"Generating {len(cases)} independent pairs for each of {len(ARMS)} arms", flush=True)

    pipe = QwenImage21Pipeline.from_pretrained(base, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for arm in ARMS:
        if arm in weights:
            weight = weights[arm]
            pipe.load_lora_weights(str(weight.parent), weight_name=weight.name, adapter_name=arm)
            pipe.set_adapters(arm)
            config = pipe.transformer.peft_config[arm]
            if (config.r, config.lora_alpha) != (16, 16):
                raise ValueError(f"Unexpected LoRA rank or alpha for {arm}")
        for number, case in enumerate(cases, 1):
            folder = output / "cases" / case["label"]
            with Image.open(folder / "source.png") as a, Image.open(folder / "pose.png") as pose:
                image = pipe(image=[a.convert("RGB"), pose.convert("RGB")], prompt=case["caption"],
                             width=512, height=512, output_resolution=512, true_cfg_scale=1.0,
                             num_inference_steps=STEPS, generator=torch.Generator("cuda").manual_seed(SEED)).images[0]
            path = folder / f"{arm}.png"
            save(image, path)
            case["png_sha256"][arm] = file_sha256(path)
            if arm == "expanded":
                write_json(folder / "verification.json", case)
            if number % 5 == 0 or number == len(cases):
                print(f"{arm}: {number}/{len(cases)} images", flush=True)
    render_report(output, cases)


def scorer_identity():
    from src.evaluation import sdpose

    return {"identity": sdpose.scoring_identity(), "code_sha256": file_sha256(sdpose.__file__)}


def score(run):
    from src.evaluation import sdpose

    locked = json.loads((run / "evaluator.json").read_text())
    if scorer_identity() != locked:
        raise ValueError("SDPose evaluator has changed since preparation")
    output = run / "evaluation"
    cases = json.loads((output / "selection.json").read_text())
    runtime = sdpose.load_scoring_runtime(device="cuda:0")
    results = []
    summary = defaultdict(list)
    for case in cases:
        folder = output / "cases" / case["label"]
        receipt = json.loads((folder / "verification.json").read_text())
        reference, visible = reference_joints(receipt["target_joints"])
        for arm in ARMS:
            path = folder / f"{arm}.png"
            digest = file_sha256(path)
            if digest != receipt["png_sha256"][arm]:
                raise ValueError(f"Comparison PNG changed: {path}")
            with Image.open(path) as image:
                bgr = np.asarray(image.convert("RGB"))[..., ::-1].copy()
            people = sdpose.score_people(bgr, runtime)
            person = people[0] if people else None
            points = None if person is None else person["points"]
            valid = None if person is None else sdpose.valid_joints(points, person["scores"], 512, 512)
            hands = hand_score(reference, visible, points, valid)
            results.append({"label": case["label"], "id": case["id"], "split": case["split"],
                            "dataset": case["dataset"], "arm": arm, "image_sha256": digest, "hands": hands})
            summary[case["split"], case["dataset"], arm].append(hands)
    numbers = {}
    for (split, dataset, arm), values in sorted(summary.items()):
        hands = [hand for row in values for hand in row.values()]
        metrics = {}
        for key in ("hand_pck_010", "wrist_relative", "hand_detected"):
            eligible = [hand[key] for hand in hands if hand[key] is not None]
            metrics[key] = mean(eligible) if eligible else None
        numbers.setdefault(f"{split}/{dataset}", {})[arm] = {
            "images": len(values), "images_with_eligible_hands": sum(bool(row) for row in values),
            "eligible_hands": len(hands), **metrics}
    write_json(output / "scores.json", {"pose_backend": "sdpose", "evaluator": locked,
                                         "summary": numbers, "images": results})
    print(json.dumps(numbers, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze-evaluator", "generate", "score"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.phase == "freeze-evaluator":
        write_json(args.run / "evaluator.json", scorer_identity())
    else:
        {"generate": generate, "score": score}[args.phase](args.run)
