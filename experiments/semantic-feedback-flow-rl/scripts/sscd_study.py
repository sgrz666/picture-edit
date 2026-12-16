"""E2/E3 paired GPU study. One preordered actionable seed per Source/Pose, no Student updates."""
from __future__ import annotations

import argparse
from contextlib import chdir
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch

from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_semantic_rl.config import claim_directory, load_config, sha256_json
from src.pose_control.qwen21_semantic_rl.correction_group import CorrectionGroup, _asset_record, _budget
from src.pose_control.qwen21_semantic_rl.distill_v2 import DistillV2, TeacherQuery, Teachers
from src.pose_control.qwen21_semantic_rl.distill_v2_runner import _protocol
from src.pose_control.qwen21_semantic_rl.judge.group_reward import GroupRewardJudge
from src.pose_control.qwen21_semantic_rl.rewards import load_reward_bank
from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline
from src.pose_control.qwen21_semantic_rl.spatial_rl import _policy_version, _selected_groups, _write_json
from src.pose_control.qwen21_semantic_rl.teacher_evaluation import CONTROLS, paired_summary
from src.pose_control.qwen21_semantic_rl.timestep_policy import TimestepPolicy, WINDOWS


def variants():
    for window in WINDOWS:
        timing = TimestepPolicy(window)
        for gamma in (.25, .5, 1.):
            yield f"residual-{window}-{gamma}", DistillV2("residual", gamma, timing, candidates=1)
        yield f"velocity-{window}", DistillV2("feedback_aligned", timing=timing, candidates=1)


@torch.no_grad()
def evaluate(stage, teachers, seed, options):
    root = stage.directory
    # Selection precedes all arm outcomes. No replacements after a failed correction.
    f = next((f for f in stage.diagnose(teachers, options["velocity-middle"], seed) if f.region), None)
    if f is None:
        return {}
    controls = stage._candidates(f, teachers, options["velocity-middle"], root / "E2", evaluate=True)
    results, _ = stage.score_repairs(f, controls, root / "E2")
    arms = {name: results[name][0] for name in (*CONTROLS, "corrector")}
    first = results["intervention"][0]
    interventions = {"velocity-middle": first}
    query = TeacherQuery.encode(stage.pipe, f, residual=True)
    plain = replace(query, neutral=None)
    for window in WINDOWS:
        folder = root / f"E3-{window}"
        names = [k for k, v in options.items() if v.timing.window == window and k not in interventions]
        generated = [stage.intervention(query if options[k].method == "residual" else plain,
                                        teachers, options[k], folder / k) for k in names]
        ratings, _ = stage.score_repairs(f, generated, folder)
        interventions.update(zip(names, ratings["intervention"], strict=True))
    return {name: {**f.record(), "binding": f.binding, "condition_key": stage.condition_key,
                   "failed": _asset_record(f.trajectory.image), "student_budget_sha256": _budget(f.trajectory.rollout),
                   "arms": {**arms, "intervention": intervention}} for name, intervention in interventions.items()}


def main(args):
    output = claim_directory(args.output.resolve())
    cfg = load_config(args.config)
    cfg.judge.evaluation_mode = "group_workspace"
    cfg.judge.group_reward.repair_scores = True
    cfg.enable_dynamic_rubric = False
    cfg.distill.mode = "on_policy"
    cfg.lora.init_from = str(args.student.resolve())
    cfg.lora.init_sha256 = args.student_sha
    cfg.validate()
    cfg.require_single_prompt()
    _write_json(output / "config.json", cfg.to_dict())
    paths = json.loads(args.screened.read_bytes())
    selected = _selected_groups(list(dict.fromkeys(Path(row[0]) for row in paths)), [r[1] for r in paths], cfg)
    keys = set()
    for (g, _, sha), row in zip(selected, paths, strict=True):
        if sha != row[2] or g["group_id"] != row[1]:
            raise ValueError("Catalog order or digest changed since screening")
        keys.add(sha256_json([g["source"]["sha256"], g["pose"]["sha256"]]))
    if len(keys) != len(paths):
        raise ValueError("Repeated Source/Pose")
    _write_json(output / "selection.json", {"rows": paths, "seed": cfg.seed})
    # The older server pilot also has a resume_48.py that appends a conflicting relative-path
    # guide. Pin the transport to the same checkout as the absolute-path workspace validator.
    transport = Path(__file__).resolve().parents[2] / "group-semantic-reward-rollout-20261214/scripts"
    if not (transport / "resume_48.py").is_file():
        raise FileNotFoundError(transport / "resume_48.py")
    sys.path.insert(0, str(transport))
    from resume_48 import RoutingRunner, verify_binary
    pilot = args.pilot.resolve()
    exe = pilot / "bin/agy"
    verify_binary(exe)
    verify_binary(pilot / "probe/agy")

    class StudyRunner(RoutingRunner):
        # The pilot probe resolves probe/agy relative to cwd. Scope this to each synchronous
        # transport call, never to the model, data or SDPose worker.
        def run_once(self, *args, **kwargs):
            with chdir(pilot):
                return super().run_once(*args, **kwargs)

        def numeric_patch(self, issues):
            with chdir(pilot):
                return super().numeric_patch(issues)

    runner = StudyRunner(model=cfg.judge.model, reasoning_effort=cfg.judge.reasoning_effort,
                         executable=exe, staging_root=output / "staging", use_sandbox=True)
    judge = GroupRewardJudge(cfg.judge, runner=runner)
    if args.prior:
        # Count the metered cost of interrupted calls, including empty/invalid responses.
        for prior in args.prior:
            if json.loads((prior / "config.json").read_bytes()) != cfg.to_dict():
                raise ValueError("Prior study used a different configuration")
            if json.loads((prior / "selection.json").read_bytes()) != {"rows": paths, "seed": cfg.seed}:
                raise ValueError("Prior study used a different selection")
            judge.tokens += sum(json.loads(path.read_bytes())["total_usage"].get("total_tokens", 0)
                                for path in prior.glob("group-*/**/judge_results/usage.json"))
        judge.tokens += sum(json.loads(path.read_bytes())["tokens"] for path in args.diagnostic_usage)
        _write_json(output / "previous_usage.json", {"tokens": judge.tokens,
                                                      "diagnostics": [str(p.resolve()) for p in args.diagnostic_usage],
                                                      "runs": [str(p.resolve()) for p in args.prior]})
    options = dict(variants())
    records = {name: [] for name in options}
    torch.manual_seed(cfg.seed)
    print("Loading verified base and adapters", flush=True)
    pipe, base, _, _ = load_pipeline(cfg, "cuda:0", train_lora=True)
    teachers = Teachers.load(pipe.transformer, cfg, args.teacher_dir, args.teacher_sha)
    if keys & teachers.training_conditions:
        raise ValueError("Corrector training overlap")
    teachers.verify(pipe.transformer)
    policy = _policy_version(pipe.transformer, base, 0)
    (output / "staging").mkdir(exist_ok=True)
    with SDPoseWorker(args.sdpose_python, device="cuda:0") as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        _write_json(output / "evaluator.json", evaluator)
        for i, (group, root, _) in enumerate(selected):
            started = time.monotonic()
            folder = output / f"group-{i:04d}"
            print("Condition", i, group["group_id"], flush=True)
            stage = CorrectionGroup(pipe, cfg, group, root, bank=bank, judge=judge,
                                    policy=policy, directory=folder)
            cases = evaluate(stage, teachers, cfg.seed + i * cfg.rl.group_size * 2, options)
            teachers.verify(pipe.transformer)
            if _policy_version(pipe.transformer, base, 0) != policy:
                raise RuntimeError("Evaluation modified the Student")
            for name, row in cases.items():
                records[name].append(row)
            _write_json(folder / "study.json", {"cases": cases, "seconds": time.monotonic() - started,
                                                 "tokens_so_far": judge.tokens, "group_id": group["group_id"]})
            print("Completed", i+1, "actionable", len(records["velocity-middle"]), "tokens", judge.tokens, flush=True)
        for name, rows in records.items():
            report = {"schema": "teacher_evaluation_v2", "protocol": _protocol(cfg, options[name], teachers, evaluator),
                      "cases": rows, "catalogs": [[r[1], r[2]] for r in paths], "heldout_conditions": sorted(keys),
                      "rollouts": len(paths) * cfg.rl.group_size, "actionable": len(rows), "summary": paired_summary(rows)}
            _write_json(output / f"{name}.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("config", "student", "teacher-dir", "output", "screened", "pilot", "sdpose-python"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--student-sha", required=True)
    parser.add_argument("--teacher-sha", required=True)
    parser.add_argument("--prior", type=Path, action="append", help="Carry metered usage from an interrupted study")
    parser.add_argument("--diagnostic-usage", type=Path, action="append", default=[])
    main(parser.parse_args())
