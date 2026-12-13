"""Single-group Antigravity CLI judge study. Never read old judgments into the agent workspace."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from PIL import Image, ImageDraw
from compare_judges import bind, read, write
from strict_rejudge import jobs, proof
from src.pose_control.qwen21_semantic_rl.config import assert_no_secrets, sha256_json
from src.pose_control.qwen21_semantic_rl.judge import strict
from src.pose_control.qwen21_semantic_rl.judge.auth import prepare_images
from src.pose_control.qwen21_semantic_rl.judge.schema import _object, _BOX


MODELS = {"neon": "gemini-4-neon-high", "hydrogen": "gemini-4-hydrogen-high"}
ORDER = (47, 44, 49, 42, 46, 43, 48, 45)
IDS = {seed: f"C{i+1}" for i, seed in enumerate(ORDER)}


def group_schema():
    fields = {"id": {"type": "string", "enum": list(IDS.values())}}
    for stage, parts in strict.PARTS.items():
        block = strict.schema(stage)
        if stage != "preserve":
            for part in parts:
                obj = block["properties"][part]
                obj["properties"]["bbox"] = {"anyOf": [_BOX, {"type": "null"}]}
                obj["required"].append("bbox")
        fields[stage] = block
    return _object(dict(candidates={"type": "array", "minItems": 8, "maxItems": 8, "items": _object(fields)},
                        ranking={"type": "array", "minItems": 8, "maxItems": 8,
                                 "items": fields["id"]}))


def make_panel(parts, *, spaced=False):
    # Native RGB tiles, no rescaling. Each tile is verified against the earlier judge input.
    panel = Image.new("RGB", (650, 854), "#e8ebee")
    draw = ImageDraw.Draw(panel)
    rects = {}
    cells = [(48, 27), (30, 415), (198, 415), (20, 627), (175, 627), (330, 627), (485, 627), (386, 393)]
    if spaced:
        cells = [(48, 27), (30, 415), (198, 415), (20, 674), (175, 674), (330, 674), (485, 674), (386, 415)]
    for tile, (x,y) in zip(parts, cells, strict=True):
        label = tile.label.split()[1]
        with Image.open(BytesIO(tile.png)) as im:
            rects[label] = [x, y, x+im.width, y+im.height]
            panel.paste(im, (x,y))
            draw.text((x, y-17), label, fill="#142937")
            if panel.crop(rects[label]).tobytes() != im.tobytes():
                raise ValueError("Tile changed")
    for i, (name, a) in enumerate(rects.items()):
        for b in list(rects.values())[i+1:]:
            if max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3]):
                raise ValueError(f"Overlap: {name}")
    buf = BytesIO()
    panel.save(buf, "PNG")
    return buf.getvalue()


def prepare(folder, out):
    root = folder.parent
    _, refs, images, lock, _, policy = bind(root)
    all_jobs = list(jobs(root))
    proofs = {f"{n}-{s}": proof(p,s,a) for n,s,p,a in all_jobs}
    if sha256_json(proofs) != "71fd5f850e9c0d5d9cdde9278b1f24c75073f1b2cbdb400e2dddeb8c6c8814eb":
        raise ValueError("Unverified image inputs")
    tiles = {seed: [] for seed in ORDER}
    for seed, stage, _, assets in all_jobs:
        if stage != "preserve":
            tiles[seed].extend(prepare_images(assets[1:], allowed_classes=[], external=False))
    files = {"source.png": refs[0].path.read_bytes(), "pose.png": refs[1].path.read_bytes()}
    for seed, name in IDS.items():
        files[name+".png"] = images[seed-42].path.read_bytes()
        files[name+"_detail.png"] = make_panel(tiles[seed])
    prompt = """进行一次独立的双人图像编辑质量盲评。只准用内置 view_file 视觉工具查看当前工作目录下指定的18张PNG，禁止读取其他文件、运行命令、联网、写文件或委派。不要参考任何历史记录。必须逐一实际打开，分批读取即可。无法看到图像则明确报告失败，禁止编造。
先打开 C1.png 至 C8.png 及各自的 C1_detail.png 至 C8_detail.png（每张原图都对应一张局部拼图），逐张检查结构、脸、手。最后打开 source.png 原图 A、pose.png 目标骨架，评价保持性，并比较全组。每个 C 编号只输出一次，完成后核对编号、左右及评分；ranking 从优到劣列全8个编号，质量相近也要排序。不要强行拉开分差。
每张生成图原尺寸544×736；detail 上部是该图下半身全宽裁剪，下面有两张脸、四只手和双手交互的原像素裁剪。它们都是同一候选的局部，不是新人物。结构部分提示中图一和图二指该候选和对应下半身。p1 为图左人物、p2 为图右人物，手左右按人物本人。
每个 bbox 为该候选生成图全图上 [xmin,ymin,xmax,ymax] 整数，横纵分别归一到0–1000，左上为原点，严禁使用拼图或裁剪坐标。身体有多余或脱离肢体时只框异常肢体，不能只框人的躯干；正常时框完整人物。脸、手、交互均框该可见部位，无法可靠定位填 null。不要复制其他候选的框。evidence 简短中文，每项不超过26字，指明可见事实。按给定 JSON Schema 输出，英文枚举，禁止代码围栏。
""" + strict.COMMON + "\n" + "\n".join(strict.PROMPTS.values()) + "\n编辑任务：" + lock.original_prompt
    schema = group_schema()
    write(out/"schema.json", schema)
    write(out/"manifest.json", dict(policy=policy, order=IDS, inputs=sha256_json(proofs),
          files={k:sha256(v).hexdigest() for k,v in files.items()}, prompt=prompt, schema=sha256_json(schema)))
    return files, prompt


def launch(model, files, prompt, out, exe):
    dest = out/model
    dest.mkdir()
    work = Path(tempfile.mkdtemp(prefix="dual-judge-"))
    for name, data in files.items():
        (work/name).write_bytes(data)
    args = [exe, "-p", prompt, "--model", MODELS[model], "--effort", "high", "--output-format",
            "stream-json", "--json-schema", str(out/"schema.json"), "--print-timeout", "15m",
            "--disable-slash-commands"]
    env = {k:v for k,v in os.environ.items() if not re.search(r"API_KEY|PASSWORD|SECRET|ACCESS_TOKEN", k, re.I)}
    start = time.monotonic()
    calls, meta, result = {}, {}, {}
    with (dest/"events.jsonl").open("x",encoding="utf8") as log, (dest/"stderr.log").open("xb") as err:
        proc = subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        for line in proc.stdout:
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if event.get("event") == "init":
                meta = {k:v for k,v in event["init"].items() if k in ("model","effort","agent")}
            if event.get("event") == "result":
                result = event["result"]
            step = event.get("step_update", {})
            info = step.get("tool_info") or {}
            if step.get("step_type") == "tool":
                idx = step["step_index"]
                call = calls.setdefault(idx, dict(tool=step.get("tool_name"), files=[]))
                call["state"] = step.get("state")
                call["files"] = sorted(set(call["files"]) | {k for k in files if k in json.dumps(info.get("parameters"))})
                if info.get("error"):
                    call["failed"] = True
            log.write(json.dumps(dict(elapsed=round(time.monotonic()-start,2),event=event.get("event"),
                      step=step.get("step_index"),type=step.get("step_type"),state=step.get("state"),
                      tool=step.get("tool_name"),files=calls.get(step.get("step_index"),{}).get("files"))) + "\n")
            log.flush()
        code = proc.wait()
    metrics = dict(requested=MODELS[model], effort="high", init=meta, code=code, calls=calls,
                   elapsed=round(time.monotonic()-start,2), workspace=work.name,
                   **{k:result.get(k) for k in ("status","duration_seconds","num_turns","usage","model")})
    metrics["session_sha"] = sha256(str(result.get("conversation_id","")).encode()).hexdigest()
    metrics["unchanged"] = all((work/k).read_bytes()==v for k,v in files.items())
    write(dest/"metrics.json",metrics)
    data = result.get("structured_output")
    if data is None:
        data = result.get("response","")
    assert_no_secrets(data, context="CLI result")
    write(dest/"response.json", data)
    print(model, code, metrics["status"], metrics["elapsed"],len(calls),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--run",action="store_true")
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True)
    assets, prompt = prepare(args.folder.resolve(),dest)
    if args.run:
        exe = shutil.which("agy")
        if not exe:
            raise FileNotFoundError("agy")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda key:launch(key,assets,prompt,dest,exe),MODELS))
