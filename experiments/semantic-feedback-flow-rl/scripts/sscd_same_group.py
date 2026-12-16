"""Diagnostic only. Re-score Y0 and three gamma variants in a single blinded workspace."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_semantic_rl.config import claim_directory, load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.correction_group import CorrectionGroup
from src.pose_control.qwen21_semantic_rl.correspondence import task_prompt
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset, bbox_to_pixels
from src.pose_control.qwen21_semantic_rl.judge.group_reward import GroupRewardJudge, GroupCLIRunner
from src.pose_control.qwen21_semantic_rl.judge.rubric import generate_rubric
from src.pose_control.qwen21_semantic_rl.judge_study import _asset, content_class, POSE_UPLOAD_CLASS
from src.pose_control.qwen21_semantic_rl.spatial_rl import _selected_groups, _write_json, scoring_client
from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors
from src.pose_control.qwen21_semantic_rl.teacher_evaluation import effective_score


def main(args):
    output = claim_directory(args.output.resolve())
    cfg = load_config(args.run / "config.json")
    path, name, sha, hw = json.loads((args.run / "selection.json").read_bytes())["rows"][args.index]
    (group, root, digest), = _selected_groups([Path(path)], [name], cfg)
    if sha != digest:
        raise ValueError("Catalog changed")
    folder = args.run / f"group-{args.index:04d}"
    cases = json.loads((folder / "study.json").read_bytes())["cases"]
    selected = {key: case for key, case in cases.items() if key.startswith(f"residual-{args.window}-")}
    first = next(iter(selected.values()))
    images = {"original": first["failed"], **{k: v["arms"]["intervention"]["image"] for k, v in selected.items()}}
    assets = [ImageAsset("generated", Path(r["path"]), r["upload_class"], r["sha256"]) for r in images.values()]
    source = _asset(root, group["source"], "source", content_class(group))
    pose = _asset(root, group["pose"], "pose guide", POSE_UPLOAD_CLASS)
    anchors = build_anchors(group["target_people"], hw=tuple(hw), cfg=cfg.region)
    rubric = generate_rubric(scoring_client(cfg), source, pose, task_prompt(group), anchors, dynamic=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "group-semantic-reward-rollout-20261214/scripts"))
    from resume_48 import available, network, verify_binary
    exe = args.pilot / "bin/agy"
    verify_binary(exe)
    runner = GroupCLIRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
                            executable=exe, staging_root=output / "staging", use_sandbox=True)
    current = Path.cwd()
    try:
        os.chdir(args.pilot)
        route = available(cfg.judge.model)
    finally:
        os.chdir(current)
    if not route:
        raise RuntimeError("Judge not available")
    judge = GroupRewardJudge(cfg.judge, runner=runner)
    with SDPoseWorker(args.sdpose_python, device="cuda:0") as worker:
        context = SimpleNamespace(cfg=cfg, judge=judge, bank=SimpleNamespace(pose=worker),
                                  group=group, source=source, pose=pose, hw=tuple(hw), anchors=anchors,
                                  rubric=rubric, student=SimpleNamespace(prompt=task_prompt(group)),
                                  policy=first["policy_version"])
        with network(route[1]):
            reviews = CorrectionGroup.review(context, assets, output / "paired")
    if not all(r.rubric_sha256 == first["rubric_sha256"] for r in reviews):
        raise ValueError("Rubric differs from original")
    rid = first["target_region_id"]
    before = json.loads((assets[0].path.parent / "feedback.json").read_bytes())
    region = next(r for r in before["critique"]["regions"] if r["region_id"] == rid)
    x0, y0, x1, y1 = bbox_to_pixels(region["bbox"], *hw[::-1])
    measures = {}
    for key, review in zip(images, reviews, strict=True):
        raw = review.image.path.read_bytes()
        if sha256_bytes(raw) != review.image.sha256:
            raise ValueError("Reviewed image changed")
        with Image.open(BytesIO(raw)) as image:
            pixels = np.array(image.convert("RGB"), dtype=np.int16)
        if key == "original":
            reference = pixels
        delta = np.abs(pixels - reference)
        local = delta[y0:y1, x0:x1]
        r = next(r for r in review.critique["regions"] if r["region_id"] == rid)
        measures[key] = {"sha256": review.image.sha256, "target_score": effective_score(r),
                         "confidence": r["confidence"], "error": r["error_type"], "visibility": r["visibility"],
                         "clothing": review.critique["preservation"]["clothing"],
                         "roi_mae": float(local.mean()), "outside_mae": float(
                             (delta.sum() - local.sum()) / (delta.size - local.size))}
    report = {"diagnostic_only": True, "group": name, "rollout_id": first["rollout_id"],
              "region": rid, "rubric_sha256": first["rubric_sha256"], "tokens": judge.tokens, "images": measures}
    _write_json(output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("run", "output", "pilot", "sdpose-python"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--window", choices=("early", "middle", "late"), required=True)
    main(parser.parse_args())
