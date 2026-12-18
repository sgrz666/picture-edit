"""Evaluate only the target-qualified anatomy subset with the original two pinned arms."""
from pathlib import Path
import sys

from pilot_pool import sd
from replay_anatomy import read
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.evaluation import run_eval_arms
from src.pose_control.qwen21_semantic_rl.study_pose import _target_poses, _bind_hands, _hand_anatomy


def main(run, output):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    root = run / "eval-5-20261214"
    report = read(root / "eval.json")
    cfg = load_config(root / "config.json")
    assert cfg.signature() == report["config_sha256"] == "8d12754bfc365dd0fef20737dc471290e2279835acc33cb47692a75606015f61"
    plan = read(run / "plan.json")
    pool = plan["pool"]
    ids, paths = [], []
    for key, sha in zip(pool["holdout"], plan["manifest_sha256"][len(pool["train"]):], strict=True):
        path = run / "conditions" / key / "manifest.json"
        manifest = read(path)
        assert manifest["manifest_sha256"] == sha and manifest["pose_backend"] == "sdpose"
        poses = _target_poses(manifest["groups"][0]["target_people"], tuple(manifest["hw"]))
        if any(_hand_anatomy(hand)[0] is not None for pose in poses for hand in _bind_hands(pose, cfg.region).values()):
            ids.append(key)
            paths.append(path)
    assert set(ids) == {"author8_video_rl_vpair_319_6867ddef", "author8_video_rl_vpair_2311_6957ed91"}
    pins = dict(parent="fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0",
                u5="0161684650cf75b97a8d5f7af2a4dbe98305d1beebaa27a730c4f240ca1dc98b")
    arms = [(k, Path(report["policies"][k]["lora"]["path"]), v) for k, v in pins.items()]
    print("Target-qualified groups:", ids, flush=True)
    result = run_eval_arms(cfg, manifests=paths, group_ids=ids, arms=arms, output=output,
                           device="cuda:0", sdpose_python=sd, seed=20261214, steps=20)
    print(result["summary"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
