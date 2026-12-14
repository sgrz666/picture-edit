"""Score a finished, SHA-pinned single-prompt rollout. No model update or new sampling."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

from PIL import Image
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from .advantage import global_advantages
from .conditioning import condition_digest
from .config import sha256_bytes, sha256_json
from .correspondence import task_prompt
from .judge.auth import ImageAsset
from .judge_study import content_class
from .output_image import rollout_canvas_asset
from .rewards import load_reward_bank
from .spatial_rl import _make_group, _selected_groups, _write_json, scoring_client


@dataclass
class FrozenGroup:
    condition: SimpleNamespace
    policy: str
    sde_steps: list
    rollouts: list
    assets: list
    records: list

    def copy_candidate(self, index, directory):
        root = self.assets[index].path.parent
        dest = directory / f"{index:04d}"
        dest.mkdir()
        info = self.records[index]
        for key in ("image", "canvas_image", "trajectory"):
            if key in info:
                asset = info[key]
                raw = (root / asset["path"]).read_bytes()
                if sha256_bytes(raw) != asset["sha256"]:
                    raise ValueError("Changed candidate file")
                (dest / asset["path"]).write_bytes(raw)
        _write_json(dest / "rollout.json", info)


def verify_rollout(folder, group, cfg):
    report = json.loads((folder / "run.json").read_bytes())
    cond = report["condition"]
    refs = cond["references"]
    policy = report["policy_version"]
    steps = report["sde_steps"]
    identity = condition_digest(
        cond["prompt"],
        cond["base_manifest_sha256"],
        cond["target_hw"],
        [(x["role"], x["sha256"], x["token_hw"]) for x in refs],
        cond["dtype"],
    )
    if (
        report["schema"] != "semantic_rl_group_v1"
        or report["group_size"] != cfg.rl.group_size
        or len(report["rollouts"]) != cfg.rl.group_size
        or report["base_manifest_sha256"] != cfg.base_manifest_sha256
        or cond["base_manifest_sha256"] != cfg.base_manifest_sha256
        or cond["target_hw"] != list(group["hw"])
        or identity != cond["condition_sha256"]
        or cond["prompt"] != task_prompt(group)
        or [(x["role"], x["sha256"]) for x in refs]
        != [(role, group[role]["sha256"]) for role in ("source", "pose")]
        or not cfg.lora.init_sha256
        or not report["lora"]
        or report["lora"]["init_sha256"] != cfg.lora.init_sha256
        or not steps
        or not 0 <= report["max_first_replay_abs_ratio_minus_one"] <= cfg.rl.replay_tolerance
        or policy
        != sha256_json(
            dict(base_manifest_sha256=cfg.base_manifest_sha256, dtype=cond["dtype"], lora=report["lora"])
        )
    ):
        raise ValueError("Rollout must match the original task, weights and replay contract")
    target_canvas = report.get("target_canvas")
    if target_canvas is not None and target_canvas.get("canvas_hw") != list(group["hw"]):
        raise ValueError("Rollout canvas metadata differs from catalog canvas")
    records, assets, rollouts = [], [], []
    for i, entry in enumerate(report["rollouts"]):
        root = folder / f"{i:04d}"
        info = json.loads((root / "rollout.json").read_bytes())
        asset = rollout_canvas_asset(info)
        if (
            entry["record"] != f"{i:04d}/rollout.json"
            or info["condition"] != cond
            or info["policy_version"] != policy
            or info["seed"] != cfg.seed + i
            or entry["seed"] != info["seed"]
            or entry["image_sha256"] != info["image"]["sha256"]
            or info["trajectory"]["path"] != "trajectory.pt"
            or info["schedule"]["sde_steps"] != steps
            or len(info["schedule"]["timesteps"]) != cfg.rl.steps
            or info["replay_steps"] != len(steps)
            or info["noise_level"] != cfg.rl.noise_level
            or (target_canvas is not None and info.get("valid_rect") != target_canvas.get("valid_rect"))
        ):
            raise ValueError("Candidate provenance mismatch")
        for key in ("image", "canvas_image", "trajectory"):
            if key in info:
                meta_asset = info[key]
                file_path = root / meta_asset["path"]
                if not file_path.is_file() or sha256_bytes(file_path.read_bytes()) != meta_asset["sha256"]:
                    raise ValueError(f"Rollout file SHA256 mismatch for candidate {i:04d} {key}")
        with Image.open(root / asset["path"]) as image:
            if image.size[::-1] != tuple(group["hw"]):
                raise ValueError("Candidate is not on the catalog canvas")
            if "canvas_image" in info:
                with Image.open(root / "image.png") as exported:
                    if image.crop(info["valid_rect"]).tobytes() != exported.tobytes():
                        raise ValueError("Canvas and export differ")
        records.append(info)
        assets.append(ImageAsset("generated", root / asset["path"], content_class(group), asset["sha256"]))
        rollouts.append(SimpleNamespace(seed=info["seed"], initial_noise_sha256=info["initial_noise_sha256"]))
    return FrozenGroup(SimpleNamespace(condition_sha256=identity), policy, steps, rollouts, assets, records)


def score(cfg, *, manifest, group_id, rollout, output, device, sdpose_python):
    cfg.require_single_prompt()
    cfg.enable_spatial_rl = False
    cfg.train_lora = False
    cfg.validate()
    if cfg.judge.evaluation_mode != "group_workspace" or cfg.region.credit_protocol != "separated":
        raise ValueError("Scoring-only entry requires diagnostic separated group review")
    ((group, root, manifest_sha),) = _selected_groups([manifest], [group_id], cfg)
    frozen = verify_rollout(rollout, group, cfg)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "config.json", cfg.to_dict())
    with SDPoseWorker(sdpose_python, device=device) as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        scores = _make_group(
            None,
            cfg,
            group,
            root,
            output / "group",
            client=scoring_client(cfg),
            bank=bank,
            base_sha=cfg.base_manifest_sha256,
            policy=frozen.policy,
            number=0,
            seed=cfg.seed,
            frozen_group=frozen,
        )
    values, trace = global_advantages(
        [scores],
        cfg.rl.global_weights,
        mode="masked-gdpo" if cfg.rl.masked_min_valid else "gdpo-guarded",
        min_valid=cfg.rl.masked_min_valid,
    )
    _write_json(
        output / "result.json",
        dict(
            group_id=group_id,
            manifest_sha256=manifest_sha,
            policy=frozen.policy,
            config_signature=cfg.signature(),
            rollout_sha256=sha256_bytes((rollout / "run.json").read_bytes()),
            evaluator=evaluator,
            optimizer_steps=0,
            global_advantages=values.tolist(),
            trace=trace,
        ),
    )
    return 0
