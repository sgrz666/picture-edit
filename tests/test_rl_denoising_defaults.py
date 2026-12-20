"""Production rollout / ODE budgets and the separate, signed replay schedules."""
import argparse
from pathlib import Path

import pytest
import yaml

from scripts.train import run_native_dual_rl_pipeline, run_native_v7_dual_rl_pipeline
from scripts.train.train_semantic_feedback_rl import build_parser
from src.pose_control.qwen21_full.native_rl import cli, regional_cli
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.sampler import intervention_step

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", [None, "semantic_feedback_rl.yaml", "semantic_feedback_rl_group_reward.yaml"])
def test_semantic_defaults(name):
    cfg = load_config(CONFIGS / name if name else None)
    assert (cfg.rl.steps, cfg.rl.eval_steps) == (40, 40)
    assert cfg.rl.sde_steps == [5, 9, 14] and cfg.rl.sde_mode == "cycle"


def test_heldout_evaluation_defaults():
    args = build_parser().parse_args(["eval", "--manifest", "m", "--group-id", "g", "--output", "out"])
    assert args.steps == 40
    ablations = yaml.safe_load((CONFIGS / "semantic_feedback_rl_ablations.yaml").read_text("utf8"))
    assert ablations["protocol"]["heldout_ode_steps"] == 40


@pytest.mark.parametrize("name,positions", [
    ("early", [5, 9, 14]), ("middle", [18, 22, 27]),
    ("late", [31, 35, 39]), ("spread", [9, 22, 35]),
])
def test_signed_window_matches_runtime(name, positions):
    cfg = load_config(CONFIGS / "semantic_feedback_rl_group_reward.yaml")
    cfg.rl.sde_window = name
    cfg.rl.replay_epochs = 1
    cfg.validate()
    assert cfg.rl.sde_steps == positions
    sigmas = [(40 - i) / 40 for i in range(41)]
    assert [intervention_step(name, sigmas, i) for i in range(6)] == [(i,) for i in positions * 2]


@pytest.mark.parametrize("pipeline,positions", [
    (run_native_dual_rl_pipeline, [5, 18, 31]),
    (run_native_v7_dual_rl_pipeline, [5, 9, 14]),
])
def test_native_launchers_pass_full_schedule_to_trainer(pipeline, positions, tmp_path):
    options = pipeline.build_parser().parse_args(["train", "--exp-root", str(tmp_path)])
    cmd = pipeline.build_rl_args(options, tmp_path / "cfg.json", "cuda:0", action="check-data")
    actual = cli._arguments(cmd[cmd.index("check-data"):])
    assert (actual.steps, actual.eval_steps) == (40, 40)
    assert actual.sde_indices == positions


def test_standalone_and_regional_defaults():
    args = cli._arguments(["check-data", "--config", "cfg.json"])
    assert (args.steps, args.eval_steps, args.sde_indices) == (40, 40, [14])
    parser = argparse.ArgumentParser()
    regional_cli.add_arguments(parser)
    opts = parser.parse_args([])
    regional_cli.configure_arguments(parser, opts)
    assert regional_cli.ROLLOUT_STEPS == 40
    assert opts.sde_indices == [5, 9, 14]
