"""Network-free tests of signed candidate suppression and interrupted hard batches."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch

from src.pose_control.qwen21_semantic_rl import checkpoint, spatial_rl as rl
from src.pose_control.qwen21_semantic_rl.anatomy_gate import HARD_REASON, count_guard, diagnosis, gate_batch
from src.pose_control.qwen21_semantic_rl.config import load_config


def config():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/semantic_feedback_rl_group_reward.yaml")
    cfg.lora.init_from, cfg.lora.init_sha256 = "parent", "a" * 64
    cfg.rl.trust_limits = {"max_kl": .01, "lr_factor": .5}
    cfg.rl.gradient_checkpointing = False
    cfg.rl.shuffle_pool = True
    cfg.rl.max_skipped_batches = 2
    cfg.validate()
    return cfg


def candidate(i, severe=True):
    return dict(candidate_id=f"C{i:02}", anatomy_diagnosis=dict(severe_anatomy_defect=severe),
                preservation=dict(person_count_correct=True), regions=[])


def test_signature_legacy_and_scope():
    cfg = config()
    assert cfg.rl.severe_candidate_gate
    signed = cfg.signature()
    cfg.rl.severe_candidate_gate = False
    assert cfg.signature() != signed and "severe_candidate_gate" not in cfg.to_dict()["rl"]
    cfg.rl.severe_candidate_gate = True
    cfg.rl.groups_per_update = 2
    with pytest.raises(ValueError, match="Severe candidate gate"):
        cfg.validate()


def test_three_rollout_transition_is_explicit_and_locks_trust():
    from copy import deepcopy
    new = config()
    new.rl.neutralize_overlap = new.rl.hand_gesture_fallback = False
    new.rl.require_hand_signal = True
    old = deepcopy(new)
    old.rl.preserve_local_direction = old.rl.face_identity_fallback = old.rl.severe_candidate_gate = False
    old.rl.count_penalty_floor, old.rl.endpoint_weight = None, 0.
    with pytest.raises(ValueError, match="locked"):
        rl._check_pilot_transition(old, new)
    rl._check_pilot_transition(old, new, local_rewards=True)
    new.rl.trust_limits["max_kl"] *= 2
    with pytest.raises(ValueError, match="locked"):
        rl._check_pilot_transition(old, new, local_rewards=True)


def test_forty_transition_keeps_optimizer_and_caps_locked():
    from copy import deepcopy
    new = config()
    new.rl.require_hand_signal = True
    old = deepcopy(new)
    old.rl.two_image_prompt = False
    old.rl.dual_prompt_version = None
    old.rl.steps, old.rl.sde_steps = 10, [1, 2, 3]
    old.rl.trust_limits["max_kl_by_step"] = {str(k): .01 for k in (1, 2, 3)}
    new.rl.steps, new.rl.sde_steps = 40, [5, 9, 14]
    new.rl.trust_limits["max_kl_by_step"] = {str(k): .005 for k in new.rl.sde_steps}
    limits = deepcopy(new.rl.trust_limits)
    rl._check_pilot_transition(old, new, two_image=True, forty_limits=limits)
    with pytest.raises(ValueError):
        rl._check_pilot_transition(old, new, two_image=True)
    new.rl.lr *= 2
    with pytest.raises(ValueError):
        rl._check_pilot_transition(old, new, two_image=True, forty_limits=limits)


def test_hand_transition_requires_opt_in_and_locks_lr():
    from copy import deepcopy
    new = config()
    new.rl.require_hand_signal = True
    old = deepcopy(new)
    old.rl.neutralize_overlap = old.rl.hand_gesture_fallback = False
    assert "neutralize_overlap" not in old.to_dict()["rl"]
    assert old.signature() != new.signature()
    with pytest.raises(ValueError, match="locked"):
        rl._check_pilot_transition(old, new)
    rl._check_pilot_transition(old, new, hand_rewards=True)
    new.rl.lr *= 2
    with pytest.raises(ValueError, match="locked"):
        rl._check_pilot_transition(old, new, hand_rewards=True)


@pytest.mark.parametrize("shared", [False, True])
def test_opposed_overlap_neutral_and_hand_gate_checks_support(shared):
    cfg = config().rl
    masks = torch.tensor([[[1., .5, 0.], [0., .7, 1.]]])
    if shared:
        masks[:, 1] = masks[:, 0]
    batch = SimpleNamespace(masks=masks, advantages=torch.tensor([[.2, -1.]]),
        global_advantage=torch.tensor([.4]), severe_tokens=None, severe_regions=None,
        region_ids=("p1:left_hand", "p1_p2:interaction"))
    x = torch.zeros(1, 3, requires_grad=True)
    a, b = rl.spatial_policy_loss(x, x.detach(), masks, batch.advantages, batch.global_advantage, cfg=cfg)
    grad, = torch.autograd.grad(a + cfg.lambda_global * b, x)
    assert grad[0, 1] == 0
    if shared:
        assert grad[0, 0] == 0
    else:
        assert grad[0, 0] < 0 < grad[0, 2]
    assert rl._has_hand_signal(batch, cfg) is not shared


def test_protected_face_penalty_cannot_spread_to_hand_only_slots():
    cfg = config().rl
    masks = torch.tensor([[[1., 1., 0.], [0., 1., 1.]]])
    x = torch.zeros(1, 3, requires_grad=True)
    a, b = rl.spatial_policy_loss(x, x.detach(), masks, torch.tensor([[.2, -3.]]),
        torch.tensor([-1.]), cfg=cfg, severe_regions=torch.tensor([[False, True]]))
    grad, = torch.autograd.grad(a + cfg.lambda_global * b, x)
    assert grad[0, 0] < 0 and (grad[0, 1:] > 0).all()


def test_reordered_mixed_batch_keeps_negatives_and_normal_candidates():
    rows = [candidate(i, i == 1) for i in range(1, 5)]
    rows[1]["preservation"]["person_count_correct"] = False
    rows[2]["regions"] = [dict(body_part="body", evaluable=True, severity="severe", region_id="p1:body")]
    ids = ["C04", "C02", "C01", "C03"]
    evidence = diagnosis(dict(candidates=rows), ids, 4)
    batch = SimpleNamespace(advantages=torch.tensor([[2., -1.]] * 4),
                            global_advantage=torch.tensor([1., -2., 3., 1.]))
    assert not gate_batch(batch, evidence)["skip"]
    assert batch.global_advantage.tolist() == [1., -2., 0., 0.]
    assert batch.advantages.tolist() == [[2., -1.]] + [[0., -1.]] * 3
    with pytest.raises(ValueError):
        diagnosis(dict(candidates=rows), ["C04"] * 4, 4)
    rows[0]["anatomy_diagnosis"]["severe_anatomy_defect"] = None
    with pytest.raises(ValueError):
        diagnosis(dict(candidates=rows), ids, 4)


@pytest.mark.parametrize("scores,wrong,expected,skip", [
    ([0, 0, 0, 0], [1, 2, 3, 4], [0, -.5, 0, 0], True),
    ([1, 1, 1, 1], [], [2, -.5, 1, .1], False),
    ([0, 0, 1, 1], [1, 2], [-.03, -.5, 1, .1], False),
    ([1, 1, 0, 1], [1], [0, -.5, 0, .1], False),
    ([0, 0, 0, 0], [], [0, -.5, 0, 0], True),
])
def test_count_guard_independent_of_group_variance(scores, wrong, expected, skip):
    rows = [candidate(i, False) for i in range(1, 5)]
    for i in wrong:
        rows[i-1]["preservation"]["person_count_correct"] = False
    ids = [r["candidate_id"] for r in rows]
    evidence = diagnosis(dict(candidates=rows[::-1]), ids, 4)
    result = count_guard(evidence, [dict(person_count=x) for x in scores], .03)
    batch = SimpleNamespace(advantages=torch.tensor([[1., -1.]] * 4),
                            global_advantage=torch.tensor([2., -.5, 1., .1]))
    gate = gate_batch(batch, result)
    assert gate["skip"] is skip
    assert gate["global_after"] == pytest.approx(expected)
    assert gate["count_guard"]["all_wrong"] == (len(wrong) == 4 and not any(scores))
    for i, cid in enumerate(ids):
        assert batch.advantages[i].tolist() == ([0., -1.] if cid in result["failures"] else [1., -1.])


@pytest.mark.parametrize("score", [None, .5, float("nan"), True])
def test_count_missing_is_not_a_defect(score):
    with pytest.raises(ValueError, match="binary"):
        count_guard(dict(ordered_ids=["C01"], failures={}), [dict(person_count=score)], .03)


@pytest.mark.parametrize("direction", [-1., 1.])
def test_local_conflict_keeps_direction_and_outside_gradient(direction):
    cfg = config()
    assert cfg.rl.preserve_local_direction
    signed = cfg.signature()
    masks = torch.tensor([[[1., .5, 0., 0.]]])
    local = torch.tensor([[direction * .25]])
    global_value = torch.tensor([-direction * 2.])

    def gradient(enabled, step=0):
        cfg.rl.preserve_local_direction = enabled
        x = torch.zeros(1, 4, requires_grad=True)
        a, b = rl.spatial_policy_loss(x, x.detach(), masks, local, global_value,
                                      cfg=cfg.rl, update_index=step)
        return torch.autograd.grad(cfg.rl.lambda_region * a + cfg.rl.lambda_global * b, x)[0]

    old = gradient(False)
    assert signed != cfg.signature() and "preserve_local_direction" not in cfg.to_dict()["rl"]
    new = gradient(True)
    assert (old[0, :2] * direction > 0).all()
    assert (new[0, :2] * direction < 0).all()
    assert torch.equal(old[:, 2:], new[:, 2:])
    cfg.rl.spatialflow_warmup_steps = 10
    assert torch.equal(gradient(False), gradient(True))


def test_region_protection_never_reverses_severe_penalty():
    cfg = config().rl
    x = torch.zeros(1, 4, requires_grad=True)
    a, b = rl.spatial_policy_loss(x, x.detach(), torch.ones(1, 1, 4),
        torch.tensor([[.3]]), torch.tensor([-1.]), cfg=cfg,
        severe_tokens=torch.tensor([[True, False, False, False]]))
    grad, = torch.autograd.grad(cfg.lambda_region * a + cfg.lambda_global * b, x)
    assert grad[0, 0] > 0 and (grad[0, 1:] < 0).all()


def test_hard_group_never_steps_and_resumes_without_judging_again(tmp_path, monkeypatch):
    cfg = config()
    active = torch.nn.Linear(1, 1)
    initial = active.weight.detach().clone()
    saved = {}
    calls = []
    selected = [({"group_id": "group"}, tmp_path, "catalog")]
    monkeypatch.setattr(rl, "_selected_groups", lambda *a: selected)
    monkeypatch.setattr(rl, "load_pipeline", lambda *a: (SimpleNamespace(transformer=active), "sha", None, {}))
    monkeypatch.setattr(rl, "select_trainable_and_frozen", lambda t: ([t.weight], []))
    monkeypatch.setattr(rl, "_policy_version", lambda *a: "v")
    monkeypatch.setattr(rl, "_frozen_digest", lambda *a: "digest")
    monkeypatch.setattr(rl, "lora_parameters_digest", lambda *a: "lora")
    monkeypatch.setattr(rl, "SDPoseWorker", lambda *a, **k: nullcontext())
    monkeypatch.setattr(rl, "load_reward_bank", lambda *a: (None, None))
    monkeypatch.setattr(rl, "prepare_replay", lambda *a, **k: pytest.fail("unexpected replay"))

    def save(path, model, optimizer, **kw):
        assert kw["step"] == 0
        saved.update(step=0, policy_version="v", commit_sha256="commit", extra=kw["extra"],
                     run_signature=cfg.signature())
        saved_optimizers.append(optimizer)
        return saved

    saved_optimizers = []
    monkeypatch.setattr(checkpoint, "save_checkpoint", save)
    monkeypatch.setattr(checkpoint, "load_checkpoint", lambda *a, **k: saved)

    class StopAfterSkip(Exception):
        pass

    def group(pipe, cfg, group, root, directory, *, group_judge, schedule_index, **kw):
        calls.append((schedule_index, group_judge.tokens))
        if schedule_index:
            raise StopAfterSkip
        response = dict(candidates=[candidate(i, False) for i in range(1, 9)])
        for row in response["candidates"]:
            row["preservation"]["person_count_correct"] = False
        rewards = [{k: (0 if k == "person_count" else i / 8) for k in cfg.rl.global_weights} for i in range(8)]
        ids = [row["candidate_id"] for row in response["candidates"]]
        results = directory / "judge_results"
        results.mkdir(parents=True)
        common = dict(group_id=directory.name, policy_version="v")
        rl._write_json(directory / "credit.json", dict(**common, config_signature=cfg.signature()))
        rl._write_json(results / "response_validated.json", response)
        (directory / "judge_workspace").mkdir()
        rl._write_json(directory / "judge_workspace/manifest.json", {"person_count": 2})
        rl._write_json(results / "reward.json", dict(**common, ordered_anonymous_ids=ids, global_rewards=rewards))
        rl._write_json(results / "metrics.json", dict(**common, status="ok", total_usage={"total_tokens": 13}))
        group_judge.tokens += 13
        evidence = count_guard(diagnosis(response, ids, 8), rewards, cfg.rl.count_penalty_floor)
        return SimpleNamespace(advantages=torch.ones(8, 1), anatomy=evidence), rewards

    monkeypatch.setattr(rl, "_make_group", group)
    phase = tmp_path / "first"

    def run(output, resume=None, limit=None):
        rl.run_spatial_rl(cfg, manifests=[], group_ids=["group"], output=output, device="cpu",
                          sdpose_python=Path("unused"), updates=1, resume=resume, rollout_limit=limit,
                          group_judge=SimpleNamespace(tokens=0))

    with pytest.raises(StopAfterSkip):
        run(phase)
    note = json.loads((phase / "batch-0000/skipped.json").read_bytes())
    assert note["reason"] == HARD_REASON and note["tokens_after"] == 13 and len(note["failures"]) == 8
    assert note["count_guard"]["all_wrong"]
    assert torch.equal(initial, active.weight) and not saved_optimizers[0].state
    with pytest.raises(StopAfterSkip):
        run(tmp_path / "second", phase / "checkpoint-000000")
    assert calls == [(0, 0), (1, 13), (1, 13)]
    cfg.rl.save_every = 1
    with pytest.raises(RuntimeError, match="Rollout limit reached"):
        run(tmp_path / "limited", limit=1)
    assert calls[3:] == [(0, 0)]
    with pytest.raises(RuntimeError, match="exhausted"):
        cfg.rl.max_skipped_batches = 0
        run(tmp_path / "limit")
    cfg.rl.max_skipped_batches = 2
    proof = phase / "batch-0000/group/judge_results/response_validated.json"
    proof.write_bytes(proof.read_bytes() + b" ")
    with pytest.raises(ValueError, match="evidence mismatch"):
        run(tmp_path / "tampered", phase / "checkpoint-000000")


def test_helium_high_cli_support_turns_and_pilot_transition(tmp_path):
    from copy import deepcopy
    from src.pose_control.qwen21_semantic_rl.judge.backends import BackendError
    from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import GroupCLIRunner
    from src.pose_control.qwen21_semantic_rl.judge.group_reward.event_validator import validate_tool_events

    runner = GroupCLIRunner(model="gemini-helium-high", reasoning_effort="high", staging_root=tmp_path)
    assert runner.model == "gemini-helium-high"

    manifest = {"required_files": [], "optional_files": [], "metadata_files": []}
    for turns in (1, 2, 3):
        events = [
            {"event": "init", "init": {"model": "gemini-helium-high"}},
            {"event": "result", "result": {
                "conversation_id": "conv-helium", "status": "SUCCESS",
                "num_turns": turns, "structured_output": {"ok": True}, "usage": {},
            }},
        ]
        rep = validate_tool_events(
            events, expected_model="gemini-helium-high", expected_effort="high",
            workspace_root=tmp_path, manifest=manifest, require_all_images=False,
        )
        assert rep.model == "gemini-helium-high" and rep.num_turns == turns

    for bad_turns in (0, 4, True):
        events = [
            {"event": "init", "init": {"model": "gemini-helium-high"}},
            {"event": "result", "result": {
                "conversation_id": "conv-helium", "status": "SUCCESS",
                "num_turns": bad_turns, "structured_output": {"ok": True}, "usage": {},
            }},
        ]
        with pytest.raises(BackendError, match="cli_incomplete_session"):
            validate_tool_events(
                events, expected_model="gemini-helium-high", expected_effort="high",
                workspace_root=tmp_path, manifest=manifest, require_all_images=False,
            )

    old = config()
    old.lora.init_from, old.lora.init_sha256 = "lora", "a" * 64
    old.rl.steps, old.rl.sde_steps = 10, [1, 2, 3]
    old.rl.trust_limits = {"max_kl": 1e-6, "lr_factor": 0.5, "max_kl_by_step": {"1": 1e-6, "2": 1e-6, "3": 1e-6}}
    old.rl.require_hand_signal = True
    old.judge.model = "gemini-4-hydrogen-high"
    old.judge.model_revision = "gemini-4-hydrogen-high@agy-1.5.30"
    new = deepcopy(old)
    new.judge.model = "gemini-helium-high"
    new.judge.model_revision = "gemini-helium-high@agy-1.5.30"
    with pytest.raises(ValueError, match="locked training variable"):
        rl._check_pilot_transition(old, new)
    rl._check_pilot_transition(old, new, judge_model=True)

    old40 = deepcopy(old)
    old40.rl.steps, old40.rl.sde_steps = 40, [5, 9, 14]
    old40.rl.two_image_prompt, old40.rl.dual_prompt_version = True, "replace_pose_v1"
    old40.rl.trust_limits = {"max_kl": 8.4e-7, "lr_factor": 0.5, "max_kl_by_step": {"5": 1.5e-7, "9": 3.4e-7, "14": 8.4e-7}}
    new40 = deepcopy(old40)
    new40.judge.model, new40.judge.model_revision = "gemini-helium-high", "gemini-helium-high@agy-1.5.30"
    new40.rl.trust_limits = {"max_kl": 1.4e-6, "lr_factor": 0.5, "max_kl_by_step": {"5": 5.4e-7, "9": 6.0e-7, "14": 1.4e-6}}
    rl._check_pilot_transition(old40, new40, forty_limits=new40.rl.trust_limits, judge_model=True)
    bad40 = deepcopy(new40)
    bad40.rl.trust_limits["max_kl"] = 2.0e-6
    bad40.rl.trust_limits["max_kl_by_step"]["5"] = 2.0e-6
    with pytest.raises(ValueError, match="Invalid calibrated 40-step transition"):
        rl._check_pilot_transition(old40, bad40, forty_limits=bad40.rl.trust_limits, judge_model=True)
