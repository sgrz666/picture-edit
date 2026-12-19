"""Verify locked Q4_K_M hand text without calling a generator or modifying the cache."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from pilot_pool import data
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.correspondence import HAND_SLOT, REPLACE_POSE_V1, task_prompt
from src.pose_control.qwen21_semantic_rl.spatial_rl import _check_pilot_transition, _selected_groups


def audit(run):
    if not __debug__:
        raise RuntimeError("Assertions required")
    old = load_config(run / "to-11/config.json")
    new = deepcopy(old)
    new.rl.two_image_prompt = True
    new.rl.dual_prompt_version = "replace_pose_v1"
    _check_pilot_transition(old, new, two_image=True)
    plan = json.loads((run / "plan.json").read_bytes())
    ids = plan["pool"]["train"] + plan["pool"]["holdout"]
    files = [run / "conditions" / key / "manifest.json" for key in ids]
    groups = _selected_groups(files, ids, new)
    rows = {}
    for (group, _, digest), pinned, path in zip(groups, plan["manifest_sha256"], files, strict=True):
        key = group["group_id"]
        doc = json.loads(path.read_bytes())
        meta = doc["provenance"]["prompt_meta"]
        assert digest == pinned and "Q4_K_M" in meta["model"] and meta["geom_status"] == "PASS"
        assert meta["geom_check_version"] == "sdpose_geom_v22"
        assert sha256_bytes(Path(meta["keypoints_json"]).read_bytes()) == meta["keypoints_sha256"]
        folder = data / "results" / key / "prompt"
        hand = (folder / "hand_description.txt").read_text(encoding="utf8").strip()
        original = (folder / "generation_prompt.txt").read_bytes()
        assert sha256_bytes(original) == meta["prompt_sha256"], key
        assert original.decode().strip() == doc["groups"][0]["prompt"], key
        prompt = task_prompt(group)
        assert group["prompt"] == REPLACE_POSE_V1.replace(HAND_SLOT, hand), key
        assert prompt.count(hand) == 1 and "<image3>" not in prompt and "<image4>" not in prompt
        rows[key] = dict(split="train" if key in plan["pool"]["train"] else "holdout",
                         hand_sha256=sha256_bytes(hand.encode()), old_sha256=meta["prompt_sha256"],
                         effective_sha256=sha256_bytes(prompt.encode()), prompt=prompt)
    assert len(rows) == 69
    return dict(signature=new.signature(), template_sha256=sha256_bytes(REPLACE_POSE_V1.encode()), rows=rows)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
