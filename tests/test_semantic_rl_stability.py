"""CPU-only checks of identity, missingness, guarded updates and the CLI event contract."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch
from PIL import Image

from src.pose_control.qwen21_semantic_rl import rewards, spatial_rl, policy_audit
from src.pose_control.qwen21_semantic_rl.advantage import global_advantages
from src.pose_control.qwen21_semantic_rl.catalog import group_foreground
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes, JudgeConfigSpec, RLConfigSpec
from src.pose_control.qwen21_semantic_rl.correspondence import correspondence, task_prompt
from src.pose_control.qwen21_semantic_rl.judge import gemini_cli
from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError, make_backend
from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss
from tests.test_semantic_rl_rewards import _person
from tests.test_semantic_rl_prompt_exploration import example, compile_example

SWAP = [["p1", "p2"], ["p2", "p1"]]


def test_swap_uses_target_order_for_identity_and_every_prompt():
    group = dict(example(), person_mapping=SWAP)
    texts = compile_example(group)["prompts"]
    assert task_prompt(group) == texts["P0"]["text"]
    assert all("Person 1 in <image1> to Person 2 in <image2>" in t["text"] for t in texts.values())
    people = [_person(20), _person(100)]
    image = Image.new("RGB", (160, 128))
    a, b = np.eye(2, dtype=np.float32)
    features = iter([(a, b), (b, a), (a, b)])
    bank = SimpleNamespace(
        pose=SimpleNamespace(detect=lambda _: dict(people=people[::-1])), _faces=lambda *args: next(features)
    )
    target = rewards.build_reward_target(image, people, bank, hw=(128, 160), person_mapping=correspondence(group))
    right, rd = rewards.score_global_rewards(image, people, target, bank, judge_data=None)
    wrong, wd = rewards.score_global_rewards(image, people, target, bank, judge_data=None)
    assert right["identity"] == 1 and wrong["identity"] < right["identity"] and not rd["id_swap"] and wd["id_swap"]
    assert right["pose"] == wrong["pose"] == 1
    for bad in (SWAP[:1], [SWAP[0], SWAP[0]], [["p1", "p1"], ["p2", "p1"]]):
        with pytest.raises(ValueError):
            correspondence(dict(group, person_mapping=bad))


@pytest.mark.parametrize(
    "visibility,part,state,score",
    [
        ("occluded_normal", "face", "occluded_normal", None),
        ("not_visible", "face", "detector_review", None),
        ("missing_abnormal", "body", "confirmed_missing", 0.0),
    ],
)
def test_identity_evidence(visibility, part, state, score):
    details = dict(id_cosine=[None], matched_people=0, person_identity={"0": 0.0})
    row = dict(person_id="p1", body_part=part, visibility=visibility, confidence=0.9)
    assert rewards.identity_observations(details, dict(regions=[row]), 0.5) == ({"p1": state}, score)


def test_masked_gdpo_keeps_seven_and_neutralizes_only_the_missing_entry():
    group = [dict(identity=x) for x in [0.81, 0.85, 0.79, 0.84, 0.86, 0.80, 0.82, None]]
    cfg = dict(groups=[group], weights={"identity": 0.32})
    assert not global_advantages(**cfg)[0].any()
    values, trace = global_advantages(**cfg, mode="masked-gdpo", min_valid=7)
    assert values[0, -1] == 0 and values[0, 2] < 0 < values[0, 4]
    assert trace["groups"][0]["dimensions"]["identity"]["coverage"] == 7 / 8
    assert not global_advantages(**cfg, mode="masked-gdpo", min_valid=8)[0].any()
    group[-1]["identity"] = 0.0
    assert torch.allclose(
        global_advantages(**cfg, mode="masked-gdpo", min_valid=8)[0], global_advantages(**cfg)[0]
    )


def test_negative_mix_is_an_explicit_ablation():
    cfg = RLConfigSpec(region_objective="spatialflow_paper", spatialflow_warmup_steps=0)

    def grad(mode):
        x = torch.zeros(1, 2, requires_grad=True)
        info = {}
        r, g = spatial_policy_loss(
            x,
            x.detach(),
            torch.tensor([[[1.0, 0.0]]]),
            torch.tensor([[-1.0]]),
            torch.tensor([2.0]),
            cfg=replace(cfg, severe_mix=mode),
            severe_regions=torch.tensor([[True]]),
            diagnostics=info,
        )
        return info["mixed_advantages"].item(), torch.autograd.grad(r + g, x)[0][0, 0]

    assert grad("clip") == (0.0, 0.0)
    assert grad("preserve_negative") == (-0.5, 0.5)


def test_rollback_restores_adamw_moments_and_exceptions():
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    param.grad = torch.ones_like(param)
    optimizer.step()
    before = param.detach().clone()
    moments = {k: v.clone() for k, v in optimizer.state[param].items()}
    cfg = RLConfigSpec(trust_limits={"max_kl": 0.05, "lr_factor": 0.5}, post_update_samples=8, replay_epochs=1)

    def audit(kl):
        return dict(
            records=[
                dict(
                    token_ratio_min=1.0,
                    token_ratio_max=1.0,
                    sequence_ratio=1.0,
                    regions={},
                    kl=kl,
                    token_clip_fraction=0.0,
                )
            ]
        )

    rejected = policy_audit.guarded_step(optimizer, [param], cfg, lambda: audit(0.06))
    assert not rejected["accepted"] and optimizer.param_groups[0]["lr"] == 0.05
    assert torch.equal(param, before) and param.grad is None
    assert all(torch.equal(optimizer.state[param][k], v) for k, v in moments.items())
    param.grad = torch.ones_like(param)
    with pytest.raises(RuntimeError):
        policy_audit.guarded_step(optimizer, [param], cfg, lambda: audit(float("nan")))
    assert torch.equal(param, before) and optimizer.param_groups[0]["lr"] == 0.05
    param.grad = torch.ones_like(param)
    assert policy_audit.guarded_step(optimizer, [param], cfg, lambda: audit(0.01))["accepted"]
    assert not torch.equal(param, before)
    with pytest.raises(ValueError):
        policy_audit.validate_limits(replace(cfg, post_update_samples=4))


def test_geometry_blocks_grasp_inference_from_close_wrists_and_wrong_direction():
    from src.pose_control.qwen21_semantic_rl.prompt_exploration.grounding import grounded
    from src.pose_control.qwen21_semantic_rl.prompt_exploration.captioner import request

    g = example()
    row = dict(
        person="p1",
        part="left_hand",
        relation="holds",
        other="p2",
        other_part="right_hand",
        confidence=0.95,
        evidence="pose",
    )
    description = dict(
        hand_interactions=[row], spatial_relations=[dict(row, relation="below", other_part="right_elbow")]
    )
    req = request(g, "deployment-compatible")
    req["action_evidence"] = [dict(row, kind="visual_contact")]
    accepted, rejected = grounded(description, req)
    assert len(rejected) == 2 and not accepted["hand_interactions"]
    req["action_evidence"].append(dict(row, kind="grasp_pose"))
    assert grounded(description, req)[0]["hand_interactions"] == [row]
    for i in range(113, 134):
        req["target_people"][1]["points"][i] = [55, 52]
    assert not grounded(description, req)[0]["hand_interactions"]


def test_pool_is_reproducible_and_no_duplicates():
    cfg = load_config()
    cfg.rl.shuffle_pool = True
    choices = [spatial_rl.choose_cohort(list(range(10)), cfg, i) for i in range(5)]
    assert choices[3] == spatial_rl.choose_cohort(list(range(10)), cfg, 3)
    assert all(len(set(c)) == cfg.rl.groups_per_update for c in choices)
    assert len(set(map(tuple, choices))) > 1


def test_group_mask_binding_does_not_use_target_rgb(tmp_path):
    def image(path, color):
        Image.new("RGB", (64, 32), color).save(tmp_path / path)
        return dict(path=path, sha256=sha256_bytes((tmp_path / path).read_bytes()))

    g = dict(
        hw=[32, 64],
        source=image("a.png", "gray"),
        foreground=dict(source=image("fg.png", "white"), target=image("fg2.png", "white")),
    )
    assert group_foreground(tmp_path, g)["target"].all()
    g["foreground"]["source"]["sha256"] = "bad"
    with pytest.raises(ValueError, match="SHA256"):
        group_foreground(tmp_path, g)


def test_default_cli_uses_only_high_and_requires_visual_receipt(monkeypatch, tmp_path):
    cfg = load_config(Path(__file__).parents[1] / "configs/semantic_feedback_rl.yaml")
    assert cfg.judge_backend == cfg.judge.backend == "gemini_cli"
    assert make_backend(JudgeConfigSpec()).model == cfg.judge.model == gemini_cli.MODEL
    cfg.judge.cache_root = str(tmp_path)
    cfg.judge.allowed_upload_classes = []
    client = JudgeClient(cfg.judge)
    assert client.ledger is None
    path = tmp_path / "img.png"
    Image.new("RGB", (10, 10)).save(path)
    inputs = [ImageAsset.from_file("source", path, "photo")]

    def call():
        return client.evaluate(
            "test", inputs, schema_name="test", schema={"type": "object"}, validator=lambda r: r["ok"]
        )

    assert call().error == "upload_not_authorized"
    cfg.judge.allowed_upload_classes = ["photo"]
    monkeypatch.setattr(client.backend, "_executable", lambda: "agy")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    events = [
        dict(event="init", init=dict(model=gemini_cli.MODEL)),
        dict(
            event="step_update",
            step_update=dict(
                step_type="tool",
                step_index=1,
                state="DONE",
                tool_name="view_file",
                tool_info=dict(parameters={"path": "input-000.png"}),
            ),
        ),
        dict(
            event="result",
            result=dict(
                conversation_id="fixture",
                num_turns=1,
                status="SUCCESS",
                structured_output=dict(ok=True),
                usage=dict(total_tokens=123),
            ),
        ),
    ]

    def stream():
        return "\n".join(map(json.dumps, events)).encode()

    def fake(args, **kw):
        assert args[args.index("--model") + 1] == gemini_cli.MODEL and args[args.index("--effort") + 1] == "high"
        assert "--continue" not in args and "DEEPSEEK_API_KEY" not in kw["env"]
        return SimpleNamespace(returncode=0, stdout=stream())

    monkeypatch.setattr(gemini_cli.subprocess, "run", fake)
    result = call()
    assert result.status == "ok" and result.usage["total_tokens"] == 123 and result.cost_cny_upper_bound is None
    assert call().cache_hit
    with pytest.raises(BackendError, match="missing_images"):
        gemini_cli._validate_events(stream(), {"input-000.png", "input-001.png"})
    events[0]["init"]["model"] = "wrong"
    with pytest.raises(BackendError, match="model_mismatch"):
        gemini_cli._validate_events(stream(), {"input-000.png"})
