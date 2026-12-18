"""Audit the three added signals on frozen candidates and independently rescored canvases."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from PIL import Image

from holdout_geometry import verified
from replay_anatomy import gradients, read, region_directions, replay
from src.pose_control.qwen21_full.native_rl.rewards import RewardTarget
from src.pose_control.qwen21_semantic_rl.advantage import global_advantages
from src.pose_control.qwen21_semantic_rl.anatomy_gate import gate_batch
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.evaluation import _measure, _arms_summary
from src.pose_control.qwen21_semantic_rl.local_signals import (
    adjust_pose, anatomy_coverage, anatomy_targets, endpoint_misses, face_fallback,
)
from src.pose_control.qwen21_semantic_rl.study_pose import _target_poses


def training(checkpoint):
    expected = read(checkpoint / ".commit.json")["commit_sha256"]
    rows = []
    for step in range(5, 0, -1):
        old, parent = replay(checkpoint, step, expected)
        phase = checkpoint.parent
        folder = phase / f"batch-{old['batch']:04d}" / old["group"]
        meta = read(folder / "credit.json")
        manifest = read(phase.parent / "conditions" / old["group"] / "manifest.json")
        assert manifest["pose_backend"] == "sdpose" and manifest["groups"][0]["group_id"] == old["group"]
        hw = tuple(meta["hw"])
        targets = _target_poses(manifest["groups"][0]["target_people"], hw)
        cfg = load_config(phase / "config.json")
        cfg.rl.severe_candidate_gate = cfg.rl.preserve_local_direction = cfg.rl.face_identity_fallback = True
        cfg.rl.count_penalty_floor, cfg.rl.endpoint_weight = .03, .5
        cfg.validate()
        ids = [x["cid"] for x in old["candidates"]]
        evidence = dict(ordered_ids=ids, failures=old["failures"], count_guard=old["count_guard"])
        tensors = torch.load(folder / "credit.pt", map_location="cpu", weights_only=True)
        masks, rewards, poses = [], [], []
        for i, row in enumerate(meta["candidates"]):
            raw = torch.load(folder / f"{i:04d}/masks.pt", map_location="cpu", weights_only=True)
            assert raw["region_ids"] == meta["region_ids"]
            masks.append(raw["token_masks"])
            values, detail = row["global_rewards"], row["global_details"]
            adjust_pose(values, detail, targets, row["pose_detections"]["people"], hw, cfg.rl.endpoint_weight)
            poses.append(dict(cid=ids[i], oks=detail["body17_oks"], pose=values["pose"],
                              endpoints=detail["endpoint_scores"]))
            rewards.append(values)
        masks = torch.stack(masks)
        stats = meta["region_statistics"]
        active = torch.tensor(stats["active_regions"])
        assert torch.equal(masks * active[None, :, None], tensors["masks"])
        adv = torch.tensor(meta["advantage"])
        face_fallback(meta["region_ids"], meta["candidates"], masks, tensors["scores"],
                      adv, stats, evidence, cfg.region)
        tensors["masks"] = masks * torch.tensor(stats["active_regions"])[None, :, None]
        whole, _ = global_advantages([rewards], cfg.rl.global_weights)
        batch = SimpleNamespace(advantages=adv, global_advantage=whole[0], region_ids=meta["region_ids"])
        evidence["endpoint_misses"] = endpoint_misses(meta["candidates"], ids)
        gate = gate_batch(batch, evidence)
        diag = {}
        directions = []
        if not gate["skip"]:
            grad = gradients(batch, tensors, cfg, step, diag)
            directions = region_directions(batch, tensors, ids, grad, diag)
            for i, cid in enumerate(ids):
                if cid in old["failures"]:
                    assert not (grad[i] < 0).any()
                if cid in evidence["endpoint_misses"]:
                    assert batch.global_advantage[i] <= 0
        assert all(row["local"] * row["descent"] > 0 for row in directions)
        assert all(row["opposite_in_overlap"] == row["opposite_tokens"] for row in directions)
        rows.append(dict(group=old["group"], skip=gate["skip"], poses=poses,
                         fallback=stats["face_identity_fallback"], directions=directions,
                         misses=evidence["endpoint_misses"], global_before=gate["global_before"],
                         global_after=gate["global_after"], signature=cfg.signature()))
        checkpoint, expected = Path(parent["path"]), parent["commit_sha256"]
    return rows[::-1]


def holdout(run, geometry):
    root = run / "eval-5-20261214"
    report = read(root / "eval.json")
    cfg = load_config(root / "config.json")
    assert report["evaluator"] == geometry["evaluator"]
    plan = read(run / "plan.json")
    pool = plan["pool"]
    eligibility = {}
    for key, sha in zip(pool["holdout"], plan["manifest_sha256"][len(pool["train"]):], strict=True):
        manifest = read(run / "conditions" / key / "manifest.json")
        assert manifest["manifest_sha256"] == sha and manifest["pose_backend"] == "sdpose"
        poses = _target_poses(manifest["groups"][0]["target_people"], tuple(manifest["hw"]))
        eligibility[key] = anatomy_targets(poses, cfg.region)
    groups = []
    for group, entry in zip(report["groups"], report["manifests"], strict=True):
        key, hw = group["group_id"], tuple(group["hw"])
        manifest = json.loads(verified(Path(entry["path"]), entry["sha256"]))
        assert manifest["manifest_sha256"] == group["manifest_sha256"]
        people = manifest["groups"][0]["target_people"]
        targets = tuple(_target_poses(people, hw))
        target = RewardTarget(targets, (None,) * len(targets), hw)
        arms = {}
        for name in ("parent", "u5"):
            saved = group["arms"][name]
            asset = saved["canvas_image"]
            cached = geometry["groups"][key][name]
            assert cached["sha256"] == asset["sha256"]
            verified(root / asset["path"], cached["sha256"])
            bank = SimpleNamespace(pose=SimpleNamespace(detect=lambda _: cached["detection"]))
            with Image.open(root / asset["path"]) as image:
                metrics, _ = _measure(image, SimpleNamespace(hw=hw, target_people=people), target, bank, cfg)
            assert abs(metrics["pose_oks"] - saved["metrics"]["pose_oks"]) < 1e-5
            for field in ("identity_cosine", "background"):
                metrics[field] = saved["metrics"][field]
            arms[name] = dict(metrics=metrics)
        groups.append(dict(group_id=key, arms=arms))
    return dict(groups=groups, target_anatomy_eligible=eligibility, evaluator=geometry["evaluator"],
                summary=_arms_summary(groups, ["parent", "u5"], "parent"))


def supplement(root, eligibility):
    report = read(root / "eval.json")
    assert report["judge_applied"] is False and report["seed"] == 20261214 and report["steps"] == 20
    assert {g["group_id"] for g in report["groups"]} == {k for k, v in eligibility.items() if v}
    result = {}
    for group in report["groups"]:
        key = group["group_id"]
        assert group["arms"]["parent"]["fairness"] == group["arms"]["u5"]["fairness"]
        result[key] = {}
        for arm, row in group["arms"].items():
            asset = row["canvas_image"]
            verified(root / asset["path"], asset["sha256"])
            result[key][arm] = dict(target_hands=anatomy_coverage(eligibility[key], row["reference_regions"]),
                                    detections=row["metrics"]["pose_detections"],
                                    matched_people=row["metrics"]["matched_people"])
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    run = Path(sys.argv[1]).resolve()
    held = holdout(run, read(Path(sys.argv[2])))
    print(json.dumps(dict(training=training(run / "to-05/checkpoint-000005"), holdout=held,
                          supplement=supplement(Path(sys.argv[3]), held["target_anatomy_eligible"])),
                     indent=2, allow_nan=False))
