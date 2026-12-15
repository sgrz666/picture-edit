"""Independent geometry diagnostic for one E1 reload example, never Teacher evidence."""
import argparse
import json
from pathlib import Path

from PIL import Image

from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_semantic_rl.config import claim_directory, load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.correction_data import load_correction_data
from src.pose_control.qwen21_semantic_rl.judge.auth import bbox_to_pixels
from src.pose_control.qwen21_semantic_rl.judge_study import load_study_manifest
from src.pose_control.qwen21_semantic_rl.output_image import save_generated
from src.pose_control.qwen21_semantic_rl.rewards import build_reward_target, load_reward_bank, score_global_rewards
from src.pose_control.qwen21_semantic_rl.spatial_rl import _write_json
from src.pose_control.qwen21_semantic_rl.study_pose import build_anchors, match_candidate


def main(args):
    target_dir = claim_directory(args.output)
    root = args.teacher_dir / "hand-corrector"
    cfg = load_config(root / "config.json")
    run = json.loads((root / "run.json").read_bytes())
    smoke = run["smoke"]
    dataset = args.teacher_dir / "hand-pairs.jsonl"
    assert run["checkpoint"]["reloaded"] and sha256_bytes(dataset.read_bytes()) == run["dataset"]["sha256"]
    pair, = [r for r in load_correction_data(dataset) if (r["case_id"], r["arm"]) == (smoke["case_id"], smoke["arm"])]
    catalog = load_study_manifest(args.manifest, cfg)
    group, = [g for g in catalog["groups"] if all(g[k]["sha256"] == pair[k]["sha256"] for k in ("source", "pose"))]
    region, = [r for r in pair["critique_before"]["regions"] if r["region_id"] == pair["target_region_id"]]
    hw = tuple(pair["target_hw"])
    anchors = build_anchors(group["target_people"], hw=hw, cfg=cfg.region)
    box = bbox_to_pixels(region["bbox"], *hw[::-1])
    images = {"failed": pair["failed"], "corrected": pair["corrected"],
              "reload": {**smoke["image"], "path": str(root / smoke["image"]["path"])}}
    report = {"case_id": pair["case_id"], "target_region": region["region_id"], "box": list(box),
              "training_example": True, "checkpoint": run["checkpoint"], "measures": {}}
    with SDPoseWorker(args.sdpose_python, device=args.device) as worker:
        bank, report["evaluator"] = load_reward_bank(cfg.models_root, worker)
        with Image.open(pair["source"]["path"]) as source:
            target = build_reward_target(source.convert("RGB"), group["target_people"], bank, hw=hw)
        for label, asset in images.items():
            assert sha256_bytes(Path(asset["path"]).read_bytes()) == asset["sha256"]
            with Image.open(asset["path"]) as image:
                rgb = image.convert("RGB")
            crop = save_generated(target_dir / f"{label}-hand.png", rgb.crop(box), None)
            people = worker.detect(rgb)["people"]
            refs = match_candidate(group["target_people"], people, anchors, hw=hw, cfg=cfg.region)
            rewards, details = score_global_rewards(rgb, people, target, bank, judge_data=None)
            report["measures"][label] = {"image": asset, "crop": crop, "hand": refs[region["region_id"]],
                                         "pose_oks": rewards["pose"], "identity_cosines": details["id_cosine"],
                                         "background": rewards["background"]}
    _write_json(target_dir / "diagnostic.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("teacher-dir", "manifest", "sdpose-python", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    main(parser.parse_args())
