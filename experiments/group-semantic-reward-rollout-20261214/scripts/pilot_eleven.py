"""Three new cohorts after the approved eighth update. Default is read-only."""
import argparse
from copy import deepcopy
import os
from pathlib import Path

from pilot_50 import PilotJudge, inputs, release, room, save, sd, verify_holdout
from pilot_trust import check, read, parent_sha
from resume_48 import RoutingRunner, verify_binary
from src.pose_control.qwen21_semantic_rl.checkpoint import _read_commit
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.evaluation import run_eval_arms
from src.pose_control.qwen21_semantic_rl.spatial_rl import (
    _check_pilot_transition, _selected_groups, choose_cohort, run_spatial_rl,
)

root = Path("/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl")
source = root / "gpu1-three-20261218T125907Z"
resume = source / "to-08/checkpoint-000008"
digest = "fba0b2338a84a499808b1a85b49858cc25e2a204693f65ebce4f426a2f6110ac"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    room()
    assert sha256_bytes((source / "plan.json").read_bytes()) == "3003c62b8682ef068926b8f11d8e076abb9e830552dec5d053b21fc660ab805d"
    plan = read(source / "plan.json")
    old = load_config(resume.parent / "config.json")
    assert old.to_dict() == plan["config"] and old.lora.init_sha256 == parent_sha
    marker, _ = _read_commit(resume, old, old.base_manifest_sha256)
    assert marker["commit_sha256"] == "3bf06913113528a624ff914a428d9ea14072a33fabcfc89367c02b1a8a534bc4"
    assert marker["step"] == 8 and marker["extra"]["next_batch_index"] == 10
    assert marker["parent"]["commit_sha256"] == read(resume.parent / "checkpoint-000007/.commit.json")["commit_sha256"]
    name = Path(old.lora.init_from).name
    check(Path(old.lora.init_from), parent_sha)
    check(resume / name, digest)
    check(resume / "training.pt", marker["files"]["training.pt"])
    assert read(source / "completed.json") == dict(step=8, sha256=digest, reported_tokens=2082776)
    for binary in ("bin/agy", "probe/agy"):
        verify_binary(source / binary)
    cfg = deepcopy(old)
    cfg.judge.cache_root = str(Path.cwd() / "cache")
    cfg.rl.neutralize_overlap = cfg.rl.hand_gesture_fallback = True
    cfg.validate()
    _check_pilot_transition(old, cfg, hand_rewards=True)
    train, hold = plan["pool"]["train"], plan["pool"]["holdout"]
    ids = train + hold
    groups = _selected_groups([source / "conditions" / k / "manifest.json" for k in ids], ids, cfg)
    assert [sha for _, _, sha in groups] == plan["manifest_sha256"]
    assert [[g["group_id"], sha] for g, _, sha in groups[:len(train)]] == marker["extra"]["condition_pool_v1"]
    chosen = [choose_cohort(train, cfg, i)[0] for i in range(10, 13)]
    assert [k.split("_")[4] for k in chosen] == ["1420", "1354", "1374"]
    assert not set(chosen).intersection(p.name for p in root.glob("gpu1-*/to-*/batch-*/author*"))
    for k in chosen:
        meta = read(source / "conditions" / k / "manifest.json")["provenance"]["prompt_meta"]
        assert meta["geom_status"] == "PASS" and meta["geom_check_version"] == "sdpose_geom_v22"
        assert sha256_bytes(Path(meta["keypoints_json"]).read_bytes()) == meta["keypoints_sha256"]
    print("Verified", digest, cfg.signature(), chosen, flush=True)
    if not args.train:
        return
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    work = Path.cwd()
    assert work.parent == root and work.name.startswith("gpu1-three-") and not any(work.iterdir())
    for directory in ("conditions", "bin", "probe"):
        (work / directory).symlink_to(source / directory, target_is_directory=True)
    runner = RoutingRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
                           timeout_s=cfg.judge.timeout_s, executable=source / "bin/agy", staging_root=work / "judge")
    judge = PilotJudge(cfg.judge, runner=runner)
    judge.tokens = 2082776
    save("plan.json", dict(config=cfg.to_dict(), pool=plan["pool"], manifest_sha256=plan["manifest_sha256"],
                          resume=str(resume), resume_sha=digest, previous_tokens=judge.tokens, chosen=chosen,
                          start_step=8, rollout_limit=3, holdout=hold[:4], seed=20261214))
    common = dict(device="cuda:0", sdpose_python=sd)
    out = work / "to-11"
    report = run_spatial_rl(cfg, **common, **inputs(train), output=out, updates=3, resume=resume,
                            resume_cfg=old, group_judge=judge, hand_reward_transition=True, rollout_limit=3)
    release()
    assert report["attempted_batches"] == 3 and report["frozen_unchanged"] and report["checkpoint"]["reloaded"]
    logs = report["optimizer_updates"]
    assert all(row["accepted"] and row["post_update"]["transitions"] == 8 and
               row["first_replay_parity"] <= cfg.rl.replay_tolerance for row in logs)
    last = out / report["checkpoint"]["path"]
    sha = read(last / ".commit.json")["files"][name]
    check(last / name, sha)
    arm = "u" + str(logs[-1]["step"])
    result = run_eval_arms(cfg, **common, **inputs(hold[:4]), output=work / "eval-20261214",
                           arms=[("parent", resume / name, digest), (arm, last / name, sha)],
                           seed=20261214, steps=20)
    print(result["summary"], flush=True)
    verify_holdout(result["summary"], arm)
    save("completed.json", dict(step=logs[-1]["step"], sha256=sha, reported_tokens=judge.tokens))


if __name__ == "__main__":
    main()
