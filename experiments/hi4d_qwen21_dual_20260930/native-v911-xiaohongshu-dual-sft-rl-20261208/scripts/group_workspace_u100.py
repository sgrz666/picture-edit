"""Score one Native V9.1.1 group through the existing Gemini SpatialFlow RL path."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from src.data.canvas_contract import CanvasSpec
from pilot_50 import PilotJudge
from resume_48 import RoutingRunner, verify_binary
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.correspondence import two_image_prompt
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
from src.pose_control.qwen21_semantic_rl.judge.group_reward import workspace
from src.pose_control.qwen21_semantic_rl.judge.schema import ANATOMY_ERRORS
from src.pose_control.qwen21_semantic_rl.score_rollout import FrozenGroup, global_advantages, load_reward_bank
from src.pose_control.qwen21_semantic_rl.spatial_rl import _make_group, _write_json, scoring_client

RGB = "xiaohongshu_real_person_rgb"
POSE = "pose_skeleton_render"
PIN = "45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b"
_prompt = workspace.build_judge_prompt_md


def region_prompt(*args, **kwargs):
    # Put the validator's existing restrictions in the signed workspace prompt.
    return _prompt(*args, **kwargs) + (
        "\n\n提交前逐行检查 error_type 与 body_part。只使用本行区域允许的类型。"
        "missing_hand、extra_hand、hand_blur 仅限 left_hand 或 right_hand，禁止填入 body。"
        "merged_hands、lost_contact、hand_blob 仅限 interaction 或 left_hand 或 right_hand。"
        "eye_deformation、mouth_teeth、double_features、face_blur 仅限 face。"
        "以下类型仅限 body 区域：" + "、".join(sorted(ANATOMY_ERRORS)) + "。\n"
    )


def bind(root, destination):
    manifest = json.loads((root / "manifest.json").read_text())
    group, = json.loads((root / "rollout.json").read_text())["groups"]
    target = json.loads((root / "anchors.json").read_text())
    condition = target["condition"]
    people, hw = target["people"], tuple(target["hw"])
    if (condition["pair_id"] != group["pair_id"] or condition["target_pose_backend"] != "sdpose"
            or condition["profile"] != "dual_4ref" or len(people) != 2 or sorted(target["sources"]) != [0, 1]
            or manifest["policy"]["sha256"] != PIN or manifest["steps"] not in (10, 40) or manifest["noise"] != 0.7
            or sha256_bytes(Path(group["condition"]["path"]).read_bytes()) != group["condition_sha256"]
            or json.loads(Path(group["condition"]["path"]).read_bytes()) != condition):
        raise ValueError("Invalid dual condition or policy")
    left_first = sorted(range(2), key=lambda i: sum(people[i]["box_xyxy"][::2]))
    pairs = [[f'p{target["sources"][slot]+1}', f'p{rank+1}'] for rank, slot in enumerate(left_first)]
    clause = "Use <image3> for the person on the left in <image1> and <image4> for the person on the right in <image1>. "
    text = two_image_prompt(condition["prompt"]["text"].replace(clause, ""))
    task = dict(group_id=group["pair_id"], prompt=text, target_people=people, person_mapping=pairs, hw=hw)
    for item, role, label, kind in zip(condition["images"][:2], ("source", "combined_pose"),
                                       ("source", "pose"), (RGB, POSE), strict=True):
        ref = item["file"]
        raw = Path(ref["path"]).read_bytes()
        if item["role"] != role or sha256_bytes(raw) != ref["sha256"]:
            raise ValueError("Unexpected reference")
        path = destination / (label + ".png")
        if label == "source":
            with Image.open(ref["path"]) as image:
                CanvasSpec.from_record(item["canvas"]).image(image.convert("RGB")).save(path)
        else:
            path.write_bytes(raw)
        task[label] = dict(path=path.name, sha256=sha256_bytes(path.read_bytes()), upload_class=kind)
    if manifest["steps"] == 40:
        event = json.loads((root / "rollout.json").read_bytes())
        if sha256_bytes((root / "replay.pt").read_bytes()) != event["replay_sha256"]:
            raise ValueError("Replay digest mismatch")
    replay, = torch.load(root / "replay.pt", weights_only=True, map_location="cpu")
    assets, records, rollouts = [], [], []
    if len(replay) != 8 or len({row["condition_fingerprint"] for row in replay}) != 1:
        raise ValueError("Incomplete group or mixed conditions")
    for i, (candidate, row) in enumerate(zip(group["candidates"], replay, strict=True)):
        if (row["sde_step"] != 1 or float(row["old_log_prob"]) != candidate["old_log_prob"]
                or not all(torch.isfinite(row[k]).all() for k in ("state", "action", "old_log_prob"))):
            raise ValueError("Invalid replay transition")
        asset = ImageAsset.from_file("generated", root / f"00-{i:02d}.png", RGB)
        if manifest["steps"] == 40 and (candidate["image_sha256"] != asset.sha256
                or row["sde_config"] != dict(steps=40, noise_level=0.7, sde_step=1)):
            raise ValueError("Candidate or schedule mismatch")
        with Image.open(asset.path) as im:
            if im.size != hw[::-1]:
                raise ValueError("Canvas mismatch")
        assets.append(asset)
        records.append(dict(seed=candidate["seed"], policy_version=PIN, replay_index=i,
                            image=dict(path=asset.path.name, sha256=asset.sha256)))
        rollouts.append(SimpleNamespace(seed=candidate["seed"]))
    if len({a.sha256 for a in assets}) != 8:
        raise ValueError("Duplicate candidates")
    return task, FrozenGroup(SimpleNamespace(condition_sha256=group["condition_sha256"]),
                             PIN, [1], rollouts, assets, records), manifest


def main(root, destination, config_path):
    destination.mkdir(exist_ok=False)
    cfg = load_config(config_path)
    cfg.rl.steps = json.loads((root / "manifest.json").read_bytes())["steps"]
    cfg.enable_spatial_rl = cfg.train_lora = False
    cfg.judge.allowed_upload_classes = [RGB, POSE]
    cfg.judge.cache_root = str(destination.parent / "gemini-region-rules-v1")
    cfg.validate()
    if (cfg.judge.model != "gemini-helium-high" or cfg.judge.evaluation_mode != "group_workspace"
            or cfg.rl.steps not in (10, 40) or cfg.rl.sde_window or cfg.region.credit_protocol != "separated"):
        raise ValueError("Unexpected scoring protocol")
    binary = Path("bin/agy").resolve()
    verify_binary(binary)
    runner = RoutingRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
                           timeout_s=cfg.judge.timeout_s, executable=binary, staging_root=destination / "judge")
    task, frozen, manifest = bind(root, destination)
    _write_json(destination / "task.json", task)
    _write_json(destination / "config.json", cfg.to_dict())
    python = Path(manifest["pose"]["environment"]) / "bin/python"
    with SDPoseWorker(python, device="cuda:0") as worker, patch.object(
        workspace, "build_judge_prompt_md", region_prompt
    ):
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        scores = _make_group(None, cfg, task, destination, destination / "group", client=scoring_client(cfg),
                             bank=bank, base_sha=manifest["backend"]["qwen_base_sha256"], policy=PIN,
                             number=0, seed=cfg.seed, frozen_group=frozen, group_judge=PilotJudge(cfg.judge, runner=runner),
                             source_canvas=CanvasSpec.from_record(json.loads((root / "anchors.json").read_text())
                                                                 ["condition"]["images"][0]["canvas"]))
    values, trace = global_advantages([scores], cfg.rl.global_weights,
        mode="masked-gdpo" if cfg.rl.masked_min_valid else "gdpo-guarded", min_valid=cfg.rl.masked_min_valid)
    _write_json(destination / "result.json", dict(group_id=task["group_id"], policy=PIN, evaluator=evaluator,
        rollout_sha256=sha256_bytes((root / "rollout.json").read_bytes()), optimizer_steps=0,
        global_advantages=values.tolist(), trace=trace))


if __name__ == "__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
