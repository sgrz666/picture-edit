"""Step 13 -> Step 16 40-step Helium High pilot with recalibrated SDE/KL trust limits."""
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
SOURCE = ROOT / "gpu1-forty-20261219T033623Z"
RESUME = SOURCE / "to-14/checkpoint-000013"
STEP11 = ROOT / "gpu1-three-20261218T163819Z/to-11/checkpoint-000011"
NAME = "pytorch_lora_weights.safetensors"
PIN = "a63b818a97c81a2cfc545d156fd02e48c9d0c1fa18a31b1a08ea4243d91fe69b"
STEP11_PIN = "a155b7e8dc9b55c89ae7746ba076e077c5f751e718a23cd1c3f695505e793ce0"
JUDGE_MODEL = "gemini-helium-high"
JUDGE_REV = f"{JUDGE_MODEL}@agy-1.5.30"
OLD_10STEP_CAPS = {"5": 1.121616719501617e-6, "9": 1.784e-6, "14": 2.489e-6}
KL_MARGIN = 2.5
SEEDS = (20261219, 20261220, 20261221, 20261222)
REPORT = Path(__file__).resolve().parent.parent / "calibration.json"


def preflight():
    if not __debug__:
        raise RuntimeError("Assertions required")
    room()
    assert sha256_bytes((SOURCE / "plan.json").read_bytes()) == "239978cb7971c8de88043095866b438571dc835c3f723e95301d87e49d6c2450"
    plan = read(SOURCE / "plan.json")
    old = load_config(RESUME.parent / "config.json")
    assert old.to_dict() == plan["config"] and old.lora.init_sha256 == parent_sha
    marker, _ = _read_commit(RESUME, old, old.base_manifest_sha256)
    assert marker["commit_sha256"] == "c9b7ec7b1cd3b18d795a134635ef7abb0558d05d17b40091f211d836554006e4"
    assert marker["step"] == 13 and marker["extra"]["next_batch_index"] == 15
    assert read(SOURCE / "completed.json") == dict(step=13, sha256=PIN, reported_tokens=2601876)
    check(Path(old.lora.init_from), parent_sha)
    check(RESUME / NAME, PIN)
    check(STEP11 / NAME, STEP11_PIN)
    check(RESUME / "training.pt", marker["files"]["training.pt"])
    for binary in ("bin/agy", "probe/agy"):
        verify_binary(SOURCE / binary)
    cfg = deepcopy(old)
    cfg.judge.model = JUDGE_MODEL
    cfg.judge.model_revision = JUDGE_REV
    cfg.validate()
    prompts = audit(STEP11.parent.parent)
    assert len(prompts["rows"]) == 69
    chosen = [choose_cohort(plan["pool"]["train"], cfg, i)[0] for i in range(15, 20)]
    assert [k.split("_")[-2] for k in chosen] == ["016", "508", "508", "1352", "1086"]
    print("Verified Step 13", PIN, "model=", JUDGE_MODEL, "schedule=", chosen, flush=True)
    return old, cfg, plan, chosen


@torch.no_grad()
def calibrate(old, cfg, plan, chosen):
    assert not REPORT.exists()
    # Use 3 distinct training pairs matching SDE steps 5, 9, 14 (016, 1352, 1086).
    cal_groups = [chosen[0], chosen[3], chosen[4]]
    cal_steps = [5, 9, 14]
    cases = _cases(cfg, [SOURCE / "conditions" / k / "manifest.json" for k in cal_groups], cal_groups)
    path, chain = RESUME, []
    for step in (13, 12, 11, 10, 9, 8):
        m = read(path / ".commit.json")
        assert m["step"] == step
        chain.append(_pinned_lora(path / NAME, m["files"][NAME], arm=str(step), base_sha=cfg.base_manifest_sha256))
        if step > 8:
            path = Path(m["parent"]["path"])
            assert read(path / ".commit.json")["commit_sha256"] == m["parent"]["commit_sha256"]
    pipe, base, policy, _ = _open_arm(cfg, chain[0], device="cuda:0")
    records, frozen = [], []
    for j, (case, k) in enumerate(zip(cases, cal_steps, strict=True)):
        cond = encode_condition(pipe, case.prompt, {"source": case.source.path, "pose": case.pose.path},
                                target_hw=case.hw, base_sha256=base)
        th, tw = cond.target_token_hw
        def schedule(n):
            return prepare_schedule(pipe, th * tw, n, cond.prompt_embeds.device)[0].sigmas.tolist()
        before, after = schedule(10), schedule(40)
        sigma = before[j + 1]
        assert abs(after[k] - sigma) < 0.02
        for seed in SEEDS:
            roll = sample_candidate(pipe, cond, seed=seed, steps=40, policy_version=policy,
                                    sde_steps=[k], noise_level=cfg.rl.noise_level)
            row, = roll.replay
            lp, mean, var = replay_transition(pipe.transformer, cond, row, policy, noise_level=row.noise_level)
            parity = token_replay_parity_error(lp, row.old_log_prob_tokens.to(lp.device))
            assert parity <= cfg.rl.replay_tolerance and row.step_index == k
            std = math.sqrt(var)
            old_std = cfg.rl.noise_level * math.sqrt(sigma / (1 - sigma) * (sigma - before[j + 2]))
            assert 0.35 < std / old_std < 0.6
            records.append(dict(group=case.group_id, seed=seed, step=k, sigma=row.sigma, next_sigma=row.next_sigma,
                                old_sigma=sigma, old_std=old_std, std=std, parity=parity, kl=[],
                                condition=cond.condition_sha256, noise=roll.initial_noise_sha256))
            frozen.append((cond, row, mean, var))
            print("Calibrated trajectory", case.group_id, seed, k, f"{std:.4f}", parity, flush=True)
    for arm in chain[1:]:
        _open_arm(cfg, arm, device="cuda:0", pipe=pipe)
        for i, (cond, row, previous, var) in enumerate(frozen):
            _, mean, v = replay_transition(pipe.transformer, cond, row, policy, noise_level=row.noise_level)
            kl = float(gaussian_reference_kl(mean, previous, v))
            assert v == var and 0 < kl < math.inf
            records[i]["kl"].append(kl)
            frozen[i] = (cond, row, mean, var)
    # Include observed Step 13 batch-0015 empirical SDE-5 max KL as a lower-bound reference check.
    rej = read(SOURCE / "to-14/batch-0015/rejected.json")
    emp_sde5 = max(r["kl"] for r in rej["audit"]["post_update"]["records"])
    caps = {}
    for k in cal_steps:
        samples = [v for r in records if r["step"] == k for v in r["kl"]]
        assert len(samples) == len(SEEDS) * (len(chain) - 1)
        base_max = max(samples)
        if k == 5:
            base_max = max(base_max, emp_sde5)
        caps[str(k)] = min(OLD_10STEP_CAPS[str(k)], KL_MARGIN * base_max)
    report = dict(parent=PIN, judge_model=JUDGE_MODEL, calibration_groups=cal_groups, schedule=chosen,
                  steps=cal_steps, noise_level=cfg.rl.noise_level, margin=KL_MARGIN,
                  empirical_batch15_sde5_max_kl=emp_sde5, chain=[a["sha256"] for a in chain],
                  records=records, limits=dict(max_kl=max(caps.values()), max_kl_by_step=caps, lr_factor=0.5))
    save(REPORT, report)
    print("CALIBRATED_LIMITS:", json.dumps(report["limits"], indent=2), flush=True)


def train(old, cfg, plan, chosen, calibration_sha):
    raw = REPORT.read_bytes()
    assert sha256_bytes(raw) == calibration_sha
    cal = json.loads(raw)
    assert cal["parent"] == PIN and cal["schedule"] == chosen and cal["judge_model"] == JUDGE_MODEL
    assert cal["noise_level"] == cfg.rl.noise_level and len(cal["records"]) == 3 * len(SEEDS)
    for k in cal["steps"]:
        rows = [r for r in cal["records"] if r["step"] == k]
        assert {r["seed"] for r in rows} == set(SEEDS)
        assert all(r["parity"] <= cfg.rl.replay_tolerance and len(r["kl"]) == 5 for r in rows)
        samples = [x for r in rows for x in r["kl"]]
        assert all(0 < x < math.inf for x in samples)
        base_max = max(samples)
        if k == 5:
            base_max = max(base_max, cal["empirical_batch15_sde5_max_kl"])
        cap = min(OLD_10STEP_CAPS[str(k)], KL_MARGIN * base_max)
        assert cal["limits"]["max_kl_by_step"][str(k)] == cap
    work = Path.cwd()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert work.parent == ROOT and work.name.startswith("gpu1-forty-helium-") and not any(work.iterdir())
    cfg.rl.trust_limits = cal["limits"]
    cfg.judge.cache_root = str(work / "cache")
    cfg.validate()
    for directory in ("conditions", "bin", "probe"):
        (work / directory).symlink_to(SOURCE / directory, target_is_directory=True)
    runner = RoutingRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
                           timeout_s=cfg.judge.timeout_s, executable=SOURCE / "bin/agy",
                           staging_root=Path("/data/shangguanrz/j16"))
    judge = PilotJudge(cfg.judge, runner=runner)
    judge.tokens = 2601876
    hold = plan["pool"]["holdout"][:4]
    save("plan.json", dict(config=cfg.to_dict(), pool=plan["pool"], manifest_sha256=plan["manifest_sha256"],
                          resume=str(RESUME), resume_sha=PIN, previous_tokens=judge.tokens, chosen=chosen,
                          start_step=13, rollout_limit=5, target_updates=3, holdout=hold, seed=20261214,
                          calibration_sha256=calibration_sha, limits=cal["limits"]))
    common = dict(device="cuda:0", sdpose_python=sd)
    out = work / "to-16"
    report = run_spatial_rl(cfg, **common, **inputs(plan["pool"]["train"]), output=out, updates=3,
                            resume=RESUME, resume_cfg=old, group_judge=judge,
                            forty_limits=cal["limits"], judge_model_transition=True, rollout_limit=5)
    release()
    assert report["frozen_unchanged"] and report["checkpoint"]["reloaded"]
    logs = report["optimizer_updates"]
    assert len(logs) == 3
    assert all(r["accepted"] and r["post_update"]["transitions"] == 8 and
               r["first_replay_parity"] <= cfg.rl.replay_tolerance for r in logs)
    last = out / report["checkpoint"]["path"]
    sha = read(last / ".commit.json")["files"][NAME]
    check(last / NAME, sha)
    arm = "u" + str(logs[-1]["step"])
    for steps in (40, 10):
        result = run_eval_arms(cfg, **common, **inputs(hold), output=work / f"eval-{steps}",
                               arms=[("parent", RESUME / NAME, PIN), ("step11", STEP11 / NAME, STEP11_PIN), (arm, last / NAME, sha)],
                               seed=20261214, steps=steps)
        print(steps, arm + "_minus_parent", result["summary"][arm + "_minus_parent"], flush=True)
        release()
        if steps == 40:
            verify_holdout(result["summary"], arm)
    save("completed.json", dict(step=logs[-1]["step"], sha256=sha, reported_tokens=judge.tokens))


def resume_15(old_unused, cfg_unused, plan):
    prev_run = ROOT / "gpu1-forty-helium-20261219T0803Z"
    ckpt15 = prev_run / "to-16/checkpoint-000015"
    pin15 = "462c6a7dc4434b0ef72ebf1883b65e8a859e8dc86176315f2294a6aa619c3506"
    old15 = load_config(ckpt15.parent / "config.json")
    marker, _ = _read_commit(ckpt15, old15, old15.base_manifest_sha256)
    assert marker["commit_sha256"] == "657995881d550d834d23898d0cdbfe896b85a3f6e210576a595b1978010605c8"
    assert marker["step"] == 15 and marker["extra"]["next_batch_index"] == 17
    check(ckpt15 / NAME, pin15)
    check(ckpt15 / "training.pt", marker["files"]["training.pt"])
    work = Path.cwd()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    assert work.parent == ROOT and work.name.startswith("gpu1-forty-helium-") and not any(work.iterdir())
    cfg = deepcopy(old15)
    cfg.judge.cache_root = str(work / "cache")
    cfg.validate()
    for directory in ("conditions", "bin", "probe"):
        (work / directory).symlink_to(SOURCE / directory, target_is_directory=True)
    staging = Path("/data/shangguanrz/j16")
    staging.mkdir(parents=True, exist_ok=True)
    runner = RoutingRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
                           timeout_s=cfg.judge.timeout_s, executable=SOURCE / "bin/agy", staging_root=staging)
    judge = PilotJudge(cfg.judge, runner=runner)
    judge.tokens = 2886383
    chosen15 = [choose_cohort(plan["pool"]["train"], cfg, i)[0] for i in range(17, 20)]
    hold = plan["pool"]["holdout"][:4]
    save("plan.json", dict(config=cfg.to_dict(), pool=plan["pool"], manifest_sha256=plan["manifest_sha256"],
                          resume=str(ckpt15), resume_sha=pin15, step13_resume=str(RESUME), step13_sha=PIN,
                          previous_tokens=judge.tokens, chosen=chosen15, start_step=15, rollout_limit=3,
                          target_updates=1, holdout=hold, seed=20261214))
    common = dict(device="cuda:0", sdpose_python=sd)
    out = work / "to-16"
    report = run_spatial_rl(cfg, **common, **inputs(plan["pool"]["train"]), output=out, updates=1,
                            resume=ckpt15, resume_cfg=old15, group_judge=judge, rollout_limit=3)
    release()
    assert report["frozen_unchanged"] and report["checkpoint"]["reloaded"]
    logs = report["optimizer_updates"]
    assert len(logs) == 1
    assert all(r["accepted"] and r["post_update"]["transitions"] == 8 and
               r["first_replay_parity"] <= cfg.rl.replay_tolerance for r in logs)
    last = out / report["checkpoint"]["path"]
    sha = read(last / ".commit.json")["files"][NAME]
    check(last / NAME, sha)
    arm = "u" + str(logs[-1]["step"])
    for steps in (40, 10):
        result = run_eval_arms(cfg, **common, **inputs(hold), output=work / f"eval-{steps}",
                               arms=[("parent", RESUME / NAME, PIN), ("step11", STEP11 / NAME, STEP11_PIN), (arm, last / NAME, sha)],
                               seed=20261214, steps=steps)
        print(steps, arm + "_minus_parent", result["summary"][arm + "_minus_parent"], flush=True)
        release()
        if steps == 40:
            verify_holdout(result["summary"], arm)
    save("completed.json", dict(step=logs[-1]["step"], sha256=sha, reported_tokens=judge.tokens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--train", metavar="CALIBRATION_SHA256")
    mode.add_argument("--resume-15", action="store_true")
    args = parser.parse_args()
    bundle = preflight()
    if args.calibrate:
        calibrate(*bundle)
    elif args.train:
        train(*bundle, args.train)
    elif args.resume_15:
        resume_15(bundle[0], bundle[1], bundle[2])
