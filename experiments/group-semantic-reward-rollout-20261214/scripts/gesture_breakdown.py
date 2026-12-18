"""Verify individual wrist-relative gesture contributions on held-out pairs."""
import json
import math
from pathlib import Path
import sys
from holdout_geometry import verified
from src.pose_control.qwen21_full.region_rewards import pose_metrics
from src.pose_control.qwen21_semantic_rl.study_pose import _read_people, _target_poses, _match_people


def breakdown(root, geometry):
    report = json.loads((root / "eval.json").read_bytes())
    assert geometry["evaluator"] == report["evaluator"]
    for pair, manifest in zip(report["groups"], report["manifests"], strict=True):
        doc = json.loads(verified(Path(manifest["path"]), manifest["sha256"]))
        key, hw = pair["group_id"], tuple(pair["hw"])
        assert doc["manifest_sha256"] == pair["manifest_sha256"]
        targets = _target_poses(doc["groups"][0]["target_people"], hw)
        for arm, row in pair["arms"].items():
            cached = geometry["groups"][key][arm]
            assert cached["sha256"] == row["canvas_image"]["sha256"]
            people = _read_people(cached["detection"]["people"], hw)
            assignment, _ = _match_people(targets, people, math.hypot(*hw))
            scores = {}
            for i, (target, j) in enumerate(zip(targets, assignment, strict=True), 1):
                pred = people[j] if j is not None else None
                metrics = pose_metrics(target.wholebody, target.wholebody_valid,
                                       pred.wholebody if pred else None, pred.wholebody_valid if pred else None, hw)
                for side in ("left_hand", "right_hand"):
                    value = metrics[side]["gesture_reward"]
                    if value is not None:
                        scores[f"p{i}:{side}"] = value
            yield dict(group=key, arm=arm, scores=scores, original=row["metrics"]["hands_gesture"],
                       rescored=sum(scores.values()) / len(scores) if scores else None)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(list(breakdown(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_bytes()))),
                     indent=2, allow_nan=False))
