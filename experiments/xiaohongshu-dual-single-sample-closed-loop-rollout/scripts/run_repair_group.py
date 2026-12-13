"""One locked eight-image comparison: failed rollout plus seven 20-step attempts."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch

from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_semantic_rl.catalog import load_foreground, load_source_canvas, load_target_canvas
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.correction import generate_correction
from src.pose_control.qwen21_semantic_rl.correction_runner import _independent
from src.pose_control.qwen21_semantic_rl.judge.auth import bbox_to_pixels
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
from src.pose_control.qwen21_semantic_rl.regions import build_spatial_credit
from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline
from src.pose_control.qwen21_semantic_rl.rewards import build_reward_target, load_reward_bank
from src.pose_control.qwen21_semantic_rl.single_sample import load_condition


WEIGHT = "607fefe85c78c449003be78f06ec941859e1d4177b835954d9ec28fec51fad0d"
CASES = ("修复前原图", "原始提示词重新生成", "增加通用质量提示词", "旧版交互提示词重新生成",
         "针对性修复提示词重新生成", "修复提示词＋失败图片", "修复提示词＋失败图片＋小范围手部蒙版",
         "修复提示词＋失败图片＋多区域蒙版")
SDPOSE = Path("/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python")


def verified(path, expected):
    with path.open("rb") as reader:
        if hashlib.file_digest(reader, "sha256").hexdigest() != expected:
            raise ValueError(f"Hash mismatch: {path}")
    return path


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


def multi_mask(boxes, hw):
    """Include pose-change remnants, skin, sleeves, wrists and both faces, not the whole canvas."""
    h, w = hw
    mask = torch.zeros(h, w)
    for name, box in boxes.items():
        left, top, right, bottom = bbox_to_pixels(box, w, h)
        px, py = ((40, 78) if name.endswith("body") else (45, 60) if name.endswith("hand")
                  or name == "interaction" else (24, 24))
        mask[max(0,top-py):min(h,bottom+py),max(0,left-px):min(w,right+px)] = 1
    return mask


def main():
    os.umask(0o077)
    job = Path.cwd()
    root = job.parent
    prev = root / "correction.attempt-01"
    locked = root / "rollout.attempt-02"
    rows = [json.loads(line) for line in verified(prev/"ablation.jsonl",
            "f195bedfd27ebd165ca66b4b836a4fd6afa2b5bb4d24d7c935ece69aafc5430a").read_bytes().splitlines()]
    controls = {r["arm"]: r for r in rows}
    cfg = load_config(verified(prev/"config.json","ce534689ede848f8a9c2ec1276b9e125220a6e032e233226dc05bb6dd4f78080"))
    if Path(cfg.lora.init_from) != locked/"checkpoint-000001/pytorch_lora_weights.safetensors" or cfg.lora.init_sha256 != WEIGHT:
        raise ValueError("Wrong parent")
    verified(Path(cfg.lora.init_from),WEIGHT)
    cfg = replace(cfg, output_root=str(job))
    manifest, group, catalog = load_condition(root/"catalog",cfg)
    if manifest["manifest_sha256"] != "1e180891886215ef63ef519877bd3d3d9a6b8bc3017d917cc2abf4cbf5b236df":
        raise ValueError("Unbound source or target")
    source, pose = catalog/"source.png", catalog/"pose.png"
    failed = verified(locked/"rollouts/0000/image.png","14d608ba66c023ca9534950235f3d0fdd7d330c6b9fd95bc01148f87c6ad8060")
    hw = tuple(group["hw"])
    rubric = json.loads(verified(locked/"rollouts/rubric.json",
              "8966238502b17b770e00dbfca82e9d7114f59ca4f0f6177b8bb6691d3e2cda91").read_bytes())
    anchors = tuple(RegionSpec(**item) for item in rubric["regions"])
    first = json.loads(verified(locked/"rollouts/credit.json",
             "44637cf28d60ffa7f444f93310a41669f82ecf88637519d78f2897dc73fa3af2").read_bytes())["candidates"][0]
    spatial = build_spatial_credit(anchors, first["reference_regions"], controls["A7"]["critique_before"],
                                   hw=hw, cfg=cfg.region)
    small = spatial.masks[spatial.region_ids.index("p1_p2:interaction")]
    if int((small > 0).sum()) != 6:
        raise ValueError("Changed small mask")
    summary = verified(root/"strict-20261213T121155/agy-20261213T134620/summary.json",
                       "3b0a02390ea5ad8bbf152f7cacfa598b2093cd9319b75762d948f7688e10a89b")
    boxes = json.loads(summary.read_bytes())["results"]["hydrogen"]["42"]["boxes"]
    large = multi_mask(boxes,hw)
    draft = json.loads((job/"draft/hydrogen/response.json").read_bytes())
    text = draft["repair"]
    prompts = [controls[k]["prompt"] for k in ("A0","A1","A4")] + [text]*4
    modes = ["prompt_only"]*4 + ["image_conditioned","mask_guided","mask_guided"]
    masks = [None]*5 + [small,large]
    out = job/"images"
    out.mkdir()
    write(job/"plan.json",dict(parent=WEIGHT, seed=10042, steps=20, boxes=boxes,
          arms=list(CASES[1:]), prompts=prompts, modes=modes, correction=vars(cfg.correction)))
    if torch.cuda.device_count()!=1 or torch.cuda.mem_get_info()[0] < 70*2**30:
        raise RuntimeError("Need 70 GiB free on the assigned GPU")
    torch.cuda.set_per_process_memory_fraction(62*2**30/torch.cuda.mem_get_info()[1])
    print("Verified inputs, loading teacher",flush=True)
    pipe, base, policy, _ = load_pipeline(cfg,"cuda:0",train_lora=True)
    pipe.transformer.requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    if policy != controls["A0"]["sampler"]["policy_version"]:
        raise ValueError("Unexpected teacher policy")
    (out/(CASES[0]+".png")).write_bytes(failed.read_bytes())
    traces = {}
    for name, prompt, mode, mask in zip(CASES[1:],prompts,modes,masks,strict=True):
        image, trace = generate_correction(pipe,source=source,pose=pose,
            failed=None if mode=="prompt_only" else failed,prompt=prompt,mode=mode,seed=10042,
            steps=20,hw=hw,base_sha256=base,policy_version=policy,error_mask=mask)
        if trace["initial_noise_sha256"] != controls["A0"]["sampler"]["initial_noise_sha256"]:
            raise ValueError("Inconsistent noise")
        if mask is small and trace["error_mask"]["sha256"] != controls["A7"]["sampler"]["error_mask"]["sha256"]:
            raise ValueError("Small mask differs from original")
        path = out/(name+".png")
        with path.open("xb") as f:
            image.save(f,format="PNG")
        sha = sha256_bytes(path.read_bytes())
        with Image.open(path) as check:
            if sha256_bytes(check.convert("RGB").tobytes()) != trace["rgb_sha256"]:
                raise ValueError("Wrong saved pixels")
        traces[name] = dict(sha256=sha, trace=trace)
        print(name, sha, flush=True)
    write(job/"generation.json", traces)
    del pipe
    torch.cuda.empty_cache()
    case = SimpleNamespace(target_people=group["target_people"],rubric=SimpleNamespace(regions=anchors),
                           hw=hw,region={"body_part":"interaction"})
    with SDPoseWorker(SDPOSE,device="cuda:0") as worker:
        bank, evaluator = load_reward_bank(cfg.models_root,worker)
        with Image.open(source) as s:
            target = build_reward_target(s.convert("RGB"),case.target_people,bank,hw=hw,
                      foreground=load_foreground(catalog,manifest),source_canvas=load_source_canvas(manifest),
                      target_canvas=load_target_canvas(manifest))
        if target.background is None:
            raise ValueError(target.background_status)
        measurements = {}
        for name in CASES:
            path = out/(name+".png")
            with Image.open(path) as f:
                frame = f.convert("RGB")
            detection = worker.detect(frame)
            metrics, refs = _independent(frame,detection["people"],case,target,bank,cfg)
            measurements[name] = dict(sha256=sha256_bytes(path.read_bytes()), metrics=metrics, refs=refs,
                                      raw_detections=detection["raw_detections"])
            print(name,metrics,flush=True)
    write(job/"measurements.json",dict(evaluator=evaluator, measurements=measurements))


if __name__ == "__main__":
    main()
