"""Step 11 -> 40-step pilot. Calibration uses training conditions only."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import torch

from audit_two_image_q4 import audit
from pilot_50 import PilotJudge, inputs, release, room, save, sd, verify_holdout
from pilot_trust import check, read, parent_sha
from resume_48 import RoutingRunner, verify_binary
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.checkpoint import _read_commit
from src.pose_control.qwen21_semantic_rl.conditioning import encode_condition
from src.pose_control.qwen21_semantic_rl.evaluation import _open_arm, _pinned_lora, _cases, run_eval_arms
from src.pose_control.qwen21_semantic_rl.sampler import prepare_schedule, sample_candidate, replay_transition
from src.pose_control.qwen21_semantic_rl.flow_sde import token_replay_parity_error
from src.pose_control.qwen21_semantic_rl.spatial_loss import gaussian_reference_kl
from src.pose_control.qwen21_semantic_rl.spatial_rl import choose_cohort, run_spatial_rl

ROOT = Path("/data/shangguanrz/pic-edit-experiments/RL/group-semantic-reward-rl")
SOURCE = ROOT / "gpu1-three-20261218T163819Z"
RESUME = SOURCE / "to-11/checkpoint-000011"
NAME = "pytorch_lora_weights.safetensors"
PIN = "a155b7e8dc9b55c89ae7746ba076e077c5f751e718a23cd1c3f695505e793ce0"
REPORT = Path(__file__).resolve().parent.parent / "calibration.json"


def preflight():
    if not __debug__:
        raise RuntimeError("Assertions required")
    room()
    assert sha256_bytes((SOURCE / "plan.json").read_bytes()) == "4880f0f08796b3671e12a23c9242359f8d3a0e186fa442f69f2203003a095686"
    plan = read(SOURCE / "plan.json")
    old = load_config(RESUME.parent / "config.json")
    assert old.to_dict() == plan["config"] and old.lora.init_sha256 == parent_sha
    marker, _ = _read_commit(RESUME, old, old.base_manifest_sha256)
    assert marker["commit_sha256"] == "86cdc647a4d2bcf1f94f04ff609276cda9f8b88ced6202b139e678d370155fda"
    assert marker["step"] == 11 and marker["extra"]["next_batch_index"] == 13
    assert read(SOURCE / "completed.json") == dict(step=11, sha256=PIN, reported_tokens=2364983)
    check(Path(old.lora.init_from), parent_sha)
    check(RESUME / NAME, PIN)
    check(RESUME / "training.pt", marker["files"]["training.pt"])
    for binary in ("bin/agy", "probe/agy"):
        verify_binary(SOURCE / binary)
    cfg = deepcopy(old)
    cfg.rl.two_image_prompt, cfg.rl.dual_prompt_version = True, "replace_pose_v1"
    prompts = audit(SOURCE)
    assert prompts["signature"] == cfg.signature()
    chosen = [choose_cohort(plan["pool"]["train"], cfg, i)[0] for i in range(13, 16)]
    assert [k.split("_")[-2] for k in chosen] == ["1106", "170", "016"]
    assert not set(chosen).intersection(p.name for p in ROOT.glob("gpu1-*/to-*/batch-*/author*"))
    print("Verified", PIN, chosen, flush=True)
    return old, cfg, plan, chosen


@torch.no_grad()
def calibrate(old, cfg, plan, chosen):
    assert not REPORT.exists()
    cases = _cases(cfg, [SOURCE / "conditions" / k / "manifest.json" for k in chosen], chosen)
    path, chain = RESUME, []
    for step in (11, 10, 9, 8):
        m = read(path / ".commit.json")
        assert m["step"] == step
        chain.append(_pinned_lora(path / NAME, m["files"][NAME], arm=str(step), base_sha=cfg.base_manifest_sha256))
        path = Path(m["parent"]["path"])
        assert read(path / ".commit.json")["commit_sha256"] == m["parent"]["commit_sha256"]
    pipe, base, policy, _ = _open_arm(cfg, chain[0], device="cuda:0")
    records, frozen, steps = [], [], [5, 9, 14]
    for i, case in enumerate(cases, 13):
        cond = encode_condition(pipe, case.prompt, {"source":case.source.path, "pose":case.pose.path},
                                target_hw=case.hw, base_sha256=base)
        th, tw = cond.target_token_hw
        def schedule(n):
            return prepare_schedule(pipe, th*tw, n, cond.prompt_embeds.device)[0].sigmas.tolist()
        before, after = schedule(10), schedule(40)
        j = i % 3
        k, sigma = steps[j], before[j+1]
        assert abs(after[k] - sigma) < .02
        for seed in (20261219, 20261220):
            roll = sample_candidate(pipe, cond, seed=seed, steps=40, policy_version=policy,
                                    sde_steps=[k], noise_level=cfg.rl.noise_level)
            row, = roll.replay
            lp, mean, var = replay_transition(pipe.transformer, cond, row, policy, noise_level=row.noise_level)
            parity = token_replay_parity_error(lp, row.old_log_prob_tokens.to(lp.device))
            assert parity <= cfg.rl.replay_tolerance and row.step_index == k
            std = math.sqrt(var)
            old_std = .7 * math.sqrt(sigma / (1-sigma) * (sigma-before[j+2]))
            assert .35 < std / old_std < .6
            records.append(dict(group=case.group_id, seed=seed, step=k, sigma=row.sigma, next_sigma=row.next_sigma,
                                old_sigma=sigma, old_std=old_std, std=std, parity=parity, kl=[],
                                condition=cond.condition_sha256, noise=roll.initial_noise_sha256))
            frozen.append((cond, row, mean, var))
            print("Calibrated trajectory", case.group_id, seed, k, std, parity, flush=True)
    for arm in chain[1:]:
        _open_arm(cfg, arm, device="cuda:0", pipe=pipe)
        for i, (cond, row, previous, var) in enumerate(frozen):
            _, mean, v = replay_transition(pipe.transformer, cond, row, policy, noise_level=row.noise_level)
            kl = float(gaussian_reference_kl(mean, previous, v))
            assert v == var and 0 < kl < math.inf
            records[i]["kl"].append(kl)
            frozen[i] = (cond, row, mean, var)
    caps = {}
    for j, k in enumerate(steps, 1):
        samples = [v for r in records if r["step"] == k for v in r["kl"]]
        assert len(samples) == 6
        old_cap = old.rl.trust_limits["max_kl_by_step"][str(j)]
        # Pilot ceiling: 50% margin above the largest replay, never above the old matched cap.
        caps[str(k)] = min(old_cap, 1.5 * max(samples))
    report = dict(parent=PIN, prompt_signature=cfg.signature(), chosen=chosen, steps=steps,
                  noise_level=cfg.rl.noise_level, chain=[a["sha256"] for a in chain], records=records,
                  limits=dict(max_kl=max(caps.values()), max_kl_by_step=caps, lr_factor=.5))
    save(REPORT, report)
    print(report["limits"])


def train(old, cfg, plan, chosen, calibration_sha):
    raw = REPORT.read_bytes()
    assert sha256_bytes(raw) == calibration_sha
    cal = json.loads(raw)
    assert cal["parent"] == PIN and cal["chosen"] == chosen and cal["prompt_signature"] == cfg.signature()
    assert cal["noise_level"] == cfg.rl.noise_level and len(cal["records"]) == 6
    for j, k in enumerate(cal["steps"], 1):
        rows = [r for r in cal["records"] if r["step"] == k]
        assert {r["seed"] for r in rows} == {20261219, 20261220}
        assert all(r["parity"] <= cfg.rl.replay_tolerance and len(r["kl"]) == 3 for r in rows)
        samples = [x for r in rows for x in r["kl"]]
        assert all(0 < x < math.inf for x in samples)
        cap = min(old.rl.trust_limits["max_kl_by_step"][str(j)], 1.5 * max(samples))
        assert cal["limits"]["max_kl_by_step"][str(k)] == cap
    work = Path.cwd()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert work.parent == ROOT and work.name.startswith("gpu1-forty-") and not any(work.iterdir())
    cfg.rl.steps, cfg.rl.sde_steps, cfg.rl.trust_limits = 40, cal["steps"], cal["limits"]
    cfg.judge.cache_root = str(work / "cache")
    cfg.validate()
    for directory in ("conditions", "bin", "probe"):
        (work / directory).symlink_to(SOURCE / directory, target_is_directory=True)
    runner = RoutingRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
                           timeout_s=cfg.judge.timeout_s, executable=SOURCE / "bin/agy", staging_root=work / "judge")
    judge = PilotJudge(cfg.judge, runner=runner)
    judge.tokens = 2364983
    hold = plan["pool"]["holdout"][:4]
    save("plan.json", dict(config=cfg.to_dict(), pool=plan["pool"], manifest_sha256=plan["manifest_sha256"],
                          resume=str(RESUME), resume_sha=PIN, previous_tokens=judge.tokens, chosen=chosen,
                          start_step=11, rollout_limit=3, holdout=hold, seed=20261214,
                          calibration_sha256=calibration_sha, limits=cal["limits"]))
    common = dict(device="cuda:0", sdpose_python=sd)
    out = work / "to-14"
    report = run_spatial_rl(cfg, **common, **inputs(plan["pool"]["train"]), output=out, updates=3,
                            resume=RESUME, resume_cfg=old, group_judge=judge, two_image_transition=True,
                            forty_limits=cal["limits"], rollout_limit=3)
    release()
    assert report["attempted_batches"] == 3 and report["frozen_unchanged"] and report["checkpoint"]["reloaded"]
    logs = report["optimizer_updates"]
    assert all(r["accepted"] and r["post_update"]["transitions"] == 8 and
               r["first_replay_parity"] <= cfg.rl.replay_tolerance for r in logs)
    last = out / report["checkpoint"]["path"]
    sha = read(last / ".commit.json")["files"][NAME]
    check(last / NAME, sha)
    arm = "u" + str(logs[-1]["step"])
    for steps in (40, 10):
        result = run_eval_arms(cfg, **common, **inputs(hold), output=work / f"eval-{steps}",
                               arms=[("parent", RESUME / NAME, PIN), (arm, last / NAME, sha)],
                               seed=20261214, steps=steps)
        print(steps, result["summary"][arm + "_minus_parent"], flush=True)
        release()
        if steps == 40:
            verify_holdout(result["summary"], arm)
    save("completed.json", dict(step=logs[-1]["step"], sha256=sha, reported_tokens=judge.tokens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--train", metavar="CALIBRATION_SHA256")
    args = parser.parse_args()
    bundle = preflight()
    if args.calibrate:
        calibrate(*bundle)
    elif args.train:
        train(*bundle, args.train)
