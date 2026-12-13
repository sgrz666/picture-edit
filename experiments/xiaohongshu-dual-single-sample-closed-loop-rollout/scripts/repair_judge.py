"""Independent CLI sessions for drafting a correction and blind review of the resulting group."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil

from agy_group import group_schema, launch, make_panel
from agy_review import check_session, decode
from compare_judges import bind, read, write
from src.pose_control.qwen21_semantic_rl.judge.schema import _object
from src.pose_control.qwen21_semantic_rl.judge import strict
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset, prepare_images


def run_cli(dest, files, prompt, schema):
    exe = shutil.which("agy")
    if not exe:
        raise FileNotFoundError("agy")
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "schema.json", schema)
    write(dest / "inputs.json", dict(files={k: sha256(v).hexdigest() for k,v in files.items()}, prompt=prompt))
    launch("hydrogen", files, prompt, dest, exe)
    check_session(read(dest/"hydrogen/metrics.json"), files, "hydrogen")
    return read(dest/"hydrogen/response.json")


def draft(dest):
    _, refs, images, lock, _, _ = bind(dest.parent)
    old = dest.parent / "strict-20261213T121155/agy-20261213T134620/summary.json"
    if sha256(old.read_bytes()).hexdigest() != "3b0a02390ea5ad8bbf152f7cacfa598b2093cd9319b75762d948f7688e10a89b":
        raise ValueError("Changed judge output")
    evidence = read(old)["results"]["hydrogen"]["42"]["regions"]
    files = {name: asset.path.read_bytes() for name, asset in zip(
        ("source.png","pose.png","failed.png"), [*refs, images[0]], strict=True)}
    prompt = """只用内置 read_file 图片工具查看当前目录 source.png、pose.png、failed.png 三张图片。
不要执行命令、修改文件、联网、委派或读取其他文件。为 Qwen-Image-2.1 编写一条可直接使用的英文修复指令。
图一是人物身份服饰和背景来源，图二是目标姿势骨架，第三张为失败图。模型有时只看到前两张，所以正文不要提第三张。
逐人追踪肩肘腕和髋膝踝，仔细识别原图侧踢腿残留及双手合并等问题。以目标骨架实际方向为准。
repair 为正向的最终图像编辑指令，明确两个人各自的腿部姿势和脚数、两只内侧手在头顶附近接触但各自手腕手掌分离，
外侧手、脸部眼口和源图身份服饰、无残肢处应补回的背景。具体自然，不要概念清单或技术标签，最多150个英文单词。
diagnosis 中文简述失败图缺陷，translation 为 repair 的忠实中文翻译。
原始要求如下\n""" + lock.original_prompt + "\n上次视觉检查（请自行复核）\n" + "\n".join(
        f"{k} {v['evidence']}" for k,v in evidence.items() if k in ("p1_body","p2_body","interaction","p2_left_hand"))
    schema = _object({k: {"type": "string"} for k in ("repair","translation","diagnosis")})
    response = run_cli(dest/"draft",files,prompt,schema)
    if not all(isinstance(response[k], str) and response[k].strip() for k in schema["properties"]):
        raise ValueError("Invalid correction")
    print(response)


def review(dest):
    from run_repair_group import CASES
    from agy_group import IDS
    _, refs, initial, lock, _, _ = bind(dest.parent)
    measurements = read(dest/"measurements.json")["measurements"]
    plan = read(dest/"plan.json")
    if list(CASES[1:]) != plan["arms"] or set(measurements) != set(CASES):
        raise ValueError("Incomplete repair group")
    old = dest.parent/"strict-20261213T121155/agy-20261213T134620/manifest.json"
    prompt = read(old)["prompt"].replace("view_file", "read_file")
    prompt += "\n额外输出 interaction_confidence，浮点值0到1，代表你对该图两只内侧手接触评分的置信度。"
    schema = group_schema()
    row = schema["properties"]["candidates"]["items"]
    row["properties"]["interaction_confidence"] = {"type":"number","minimum":0,"maximum":1}
    row["required"].append("interaction_confidence")
    files = {"source.png":refs[0].path.read_bytes(), "pose.png":refs[1].path.read_bytes()}
    mapping = {}
    for n, name in enumerate(CASES):
        label = IDS[42+n]
        mapping[label] = name
        record = measurements[name]
        path = dest/"images"/(name+".png")
        files[label+".png"] = path.read_bytes()
        if sha256(files[label+".png"]).hexdigest() != record["sha256"] or (
                n == 0 and initial[0].sha256 != record["sha256"]):
            raise ValueError("Unbound candidate")
        asset = ImageAsset("generated",path,initial[0].upload_class,record["sha256"])
        parts = []
        for stage in ("structure","face","hands"):
            assets = strict.inputs(stage,asset,refs,lock.regions,record["refs"],(736,544))
            parts.extend(prepare_images(assets[1:],allowed_classes=[],external=False))
        files[label+"_detail.png"] = make_panel(parts, spaced=True)
    write(dest/"blind-order.json", mapping)
    run_cli(dest/"review",files,prompt,schema)
    if read(dest/"review/hydrogen/metrics.json")["session_sha"] == read(dest/"draft/hydrogen/metrics.json")["session_sha"]:
        raise ValueError("Review was not independent")


def scored(dest):
    from agy_group import IDS
    metadata = read(dest/"review/hydrogen/metrics.json")
    files = read(dest/"review/inputs.json")["files"]
    check_session(metadata,files,"hydrogen")
    if metadata["session_sha"] == read(dest/"draft/hydrogen/metrics.json")["session_sha"]:
        raise ValueError("Review leaked the draft session")
    raw = read(dest/"review/hydrogen/response.json")
    confidence = {x["id"]: x.pop("interaction_confidence") for x in raw["candidates"]}
    if any(type(c) not in (float,int) or not 0 <= c <= 1 for c in confidence.values()):
        raise ValueError("Invalid confidence")
    order = read(dest/"blind-order.json")
    result = {}
    for n, row in decode(raw).items():
        label = IDS[n]
        name = order[label]
        if sha256((dest/"images"/(name+".png")).read_bytes()).hexdigest() != files[label+".png"]:
            raise ValueError("Rejudged image differs from the stored candidate")
        result[name] = dict(row,confidence=confidence[label])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stage", choices=("draft","review"), required=True)
    args = parser.parse_args()
    (draft if args.stage=="draft" else review)(args.directory.resolve())
