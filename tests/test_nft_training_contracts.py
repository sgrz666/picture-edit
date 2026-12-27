"""Cross-component regressions for NFT rollout, resume and evaluation."""
from dataclasses import replace
from copy import deepcopy
import json

import pytest
import torch

from src.pose_control.qwen21_semantic_rl.nft_regions import RegionScores, prepare_regions
from src.pose_control.qwen21_semantic_rl import nft_ablation as ab
from scripts.train import run_diffusion_nft as cli
from tests.test_nft_rectification_gates import _valid_matrix, _eval_report
from src.pose_control.qwen21_semantic_rl import nft_validation_gate as gate
from src.pose_control.qwen21_semantic_rl import nft_calibration as cal


def test_flat_face_and_hand_still_excluded_from_global_loss():
    masks = torch.zeros(2, 4, 8)
    masks[:, 2, 2] = 0.5
    masks[:, 3, 4] = 1.0
    raw = masks.clone()
    raw[0, 0, 0] = raw[1, 0, 1] = raw[:, 1, 3] = 1
    protected = torch.zeros(2, 8, dtype=torch.bool)
    protected[:, 5] = True
    scores = RegionScores((88, 77), ("p1:face", "p1:left_hand", "p2:right_hand", "p2:body"),
                          masks, torch.tensor([[0., 0., 1., 0.], [0., 0., -1., 0.]]), protected)
    valid = torch.tensor([1., 1., 1., 1., 1., 1., .5, 0.])
    old = prepare_regions(scores, (77, 88), valid, "D")
    new = prepare_regions(replace(scores, ungated_masks=raw), (77, 88), valid, "D")
    assert torch.equal(new.masks, old.masks) and torch.equal(new.weights, old.weights)
    assert new.reserved.tolist() == [
        [False, True, True, True, False, True, False, False],
        [True, False, True, True, False, True, False, False],
    ]
    assert new.diagnostics["coverage"]["outside_coverage"] == pytest.approx(2.5 / 6.5)


def test_unsigned_templates_never_pass_input_lock_preflight(tmp_path):
    parser = cli.build_parser()
    assert not cli.cmd_preflight(parser.parse_args(["preflight"]))["verified"]
    assert not cli.cmd_dry_run(parser.parse_args(["dry-run"]))["all_arms_wired"]
    manifest, lock = tmp_path / "matrix.json", tmp_path / "lock.json"
    m = _valid_matrix()
    manifest.write_text(json.dumps(m), encoding="utf-8")
    lock.write_text("{}", encoding="utf-8")
    for args in ([], ["--lock", str(manifest)], ["--lock", str(lock)]):
        with pytest.raises(ValueError, match="lock"):
            cli.cmd_preflight(parser.parse_args(["preflight", "--manifest", str(manifest), *args]))
    with pytest.raises(ValueError, match="lock"):
        ab.validate_ablation_matrix(m, require_formal_budget=True)
    for change in ("blank", "replace", "budget"):
        altered = deepcopy(m)
        if change == "blank":
            altered["calibration"]["velocity_calibration_sha256"] = None
        elif change == "replace":
            altered["parent_lora_sha256"] = altered["parent_lora"]["file_sha256"] = "e" * 64
        else:
            altered["arms"]["A"]["optimizer_steps_per_update"] = 8
        altered["matrix_sha256"] = ab.canonical_matrix_digest(altered)
        with pytest.raises(ValueError):
            ab.validate_ablation_matrix(altered, require_formal_budget=True,
                                        expected_lock=m if change == "replace" else dict(altered))


def test_duplicate_bank_cannot_reach_apply(tmp_path):
    ledger = ab.BatchResumeLedger(tmp_path / "ledger.json")
    with pytest.raises(RuntimeError, match="uplicate"):
        ab.execute_atomic_batch(update_index=1, prompt_ids=["a", "b"], ledger=ledger,
                                collect_and_score_fn=lambda pid: ("reused", 100, {"pid": pid}),
                                apply_update_fn=lambda _: pytest.fail("update after duplicate"))


def test_formal_lock_rejects_shared_velocity_thresholds():
    matrix = _valid_matrix()
    cal = matrix["calibration"]
    cal["velocity_calibration_by_arm"]["D"] = cal["velocity_calibration_by_arm"]["C"]
    cal["velocity_calibration_sha256"] = ab.sha256_json(cal["velocity_calibration_by_arm"])
    matrix["matrix_sha256"] = ab.canonical_matrix_digest(matrix)
    with pytest.raises(ValueError, match="distinct"):
        ab.validate_ablation_matrix(matrix, expected_lock=deepcopy(matrix), require_formal_budget=True)


def test_ambiguous_request_is_never_automatically_rebilled(tmp_path):
    path = tmp_path / "requests.db"
    def interrupted(pid):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        ab.execute_atomic_batch(update_index=1, prompt_ids=["a"], ledger=ab.BatchResumeLedger(path),
                                collect_and_score_fn=interrupted, apply_update_fn=lambda _: pytest.fail())
    with pytest.raises(RuntimeError, match="billing"):
        ab.execute_atomic_batch(update_index=1, prompt_ids=["a"], ledger=ab.BatchResumeLedger(path),
                                collect_and_score_fn=lambda _: pytest.fail("Duplicate judge request"),
                                apply_update_fn=lambda _: pytest.fail())


def test_dry_orchestration_recovers_without_manual_cache_and_never_reapplies(tmp_path):
    args = cli.build_parser().parse_args(["formal-run", "--allow-formal-training", "--test-double",
                                          "--ledger", str(tmp_path / "resume.json")])
    args.fail_on_prompt = "prompt_07"
    with pytest.raises(RuntimeError, match="simulated_failure"):
        cli.cmd_formal_run(args)
    args.fail_on_prompt = None
    result = cli.cmd_formal_run(args)
    assert result["applied_updates"] == 60
    assert result["collected_groups"] == 480 - 7
    assert result["reused_groups"] == 7
    assert result["optimizer_updates"] == result["external_calls"] == 0
    for arm in "ABCDEF":
        assert result["arms"][arm]["validation_steps"] == [1, 5, 10]
        assert result["arms"][arm]["completed_updates"] == 10
    again = cli.cmd_formal_run(args)
    assert again["applied_updates"] == again["collected_groups"] == 0


def test_grpo_accumulates_eight_groups_before_one_proposal(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import sampler
    from src.pose_control.qwen21_semantic_rl.nft_policy import PolicyState
    from src.pose_control.qwen21_semantic_rl.spatial_rl import SpatialBatch
    from tests.test_semantic_rl_edit_nft import TinyLoRA, Euler
    from tests.test_semantic_rl_rollout import TinyPipeline, _condition

    entry, recipe = ab.resolve_arm(_valid_matrix()["arms"]["A"])
    assert recipe is None
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    pipe = TinyPipeline()
    model = pipe.transformer = TinyLoRA().eval()
    cfg = cli.load_config(cli.DEFAULT_CONFIG_YAML).rl
    state = PolicyState(model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    tasks = []
    for j in range(8):
        cond = _condition(pipe, tmp_path, prompt=f"prompt{j}")
        rows = [sampler.sample_candidate(pipe, cond, seed=j*8+i, steps=40, policy_version="old",
                                         sde_steps=([5, 9, 14][j % 3],), noise_level=cfg.noise_level)
                for i in range(8)]
        batch = SpatialBatch(cond, rows, torch.ones(8, 1, 16), torch.tensor([[1.], [-1.]]*4),
                             region_ids=("p1:face",))
        tasks.append((batch, torch.ones(16)))
    kwargs = dict(rl=cfg, limits={"kl_by_step": {str(i): 1. for i in (5, 9, 14)}}, policy_version="old")
    with pytest.raises(ValueError):
        entry(model, opt, state, tasks[:7], **kwargs)
    assert not opt.state
    result = entry(model, opt, state, tasks, **kwargs)
    assert result["accepted"] and len(result["checks"]) == 64 and state.updates == 1
    assert opt.state[model.lora_A]["step"].item() == 1


def test_gate_checks_actual_evaluator_original_sft_noise_and_candidate(tmp_path):
    val, reg = [f"v{i}" for i in range(20)], [f"r{i}" for i in range(4)]
    pins = dict(base_manifest_sha256="1"*64, parent_lora_file_sha256="3"*64, parent_lora_digest="4"*64,
                validation_20_ids=val, regression_4_ids=reg, excluded_test_ids=["independent"],
                evaluator_signature={"pose_backend": "sdpose"}, validation_manifest_shas=list(map(ab.sha256_json, val)),
                regression_manifest_shas=list(map(ab.sha256_json, reg)))
    with pytest.raises(ValueError, match="SFT"):
        gate.build_validation_gate_lock(**pins, sft_baseline_sha256="3"*64)
    lock = gate.build_validation_gate_lock(**pins, sft_baseline_sha256="2"*64)
    def run(report):
        return gate.evaluate_combined_gate(lock, val_report=report, reg_report=_eval_report(reg), arm="arm_d")
    for issue in ("device", "absent", "noise", "manifest", "sft", "candidate"):
        report = _eval_report(val)
        report["evaluator_signature"] = pins["evaluator_signature"]
        if issue == "device":
            report["evaluator"] = {"pose_backend": "sdpose", "device": "cpu"}
        elif issue == "absent":
            report.pop("evaluator")
        elif issue == "noise":
            report["groups"][0]["arms"]["sft"]["fairness"]["initial_noise_sha256"] = "a"*64
        elif issue == "manifest":
            report["manifests"][0]["sha256"] = "b"*64
        elif issue == "sft":
            report["policies"]["sft"] = report["policies"]["parent"]
        else:
            report["policies"]["arm_d"]["lora"]["sha256"] = "6"*64
        with pytest.raises(ValueError):
            run(report)
    report = _eval_report(val)
    for g in report["groups"]:
        g["arms"]["sft"]["metrics"]["hands_gesture"] = .9
    assert not run(report)["passed"]
    result = run(_eval_report(val))
    tracker = gate.GateStateTracker(tmp_path / "gate.json", lock_sha256=lock["lock_sha256"])
    with pytest.raises(ValueError, match="checkpoint"):
        tracker.record_gate(step=1, checkpoint={"step": 1, "lora_file_sha256": "7"*64}, gate_result=result)


def test_real_calibration_requires_independent_groups_and_actual_recipe():
    recipe = cli.EditRecipe.pilot("joint", prompts=1, updates=1)
    settings = dict(recipe=recipe, lora_rank=32, base_manifest_sha256="1"*64, parent_lora_digest="2"*64)
    def build(n):
        return cal.build_velocity_calibration(
            {i: [(i+1)*j*1e-8 for j in range(1, 8*n+1)] for i in range(40)},
            **settings, parent_lora_file_sha256="3"*64, training_pair_ids=[f"train{j}" for j in range(n)],
            bank_shas=[ab.sha256_json(i) for i in range(n)], scoring_sha256="4"*64)
    def verify(doc, **kw):
        return cal.load_and_verify_calibration(
            doc, **{**settings, "parent_lora_file_sha256": "3"*64, "scoring_sha256": "4"*64,
                    "allowed_train_ids": [f"train{i}" for i in range(4)], "require_real": True, **kw})
    doc = build(4)
    limits, _ = verify(doc)
    assert len(limits) == 40 and doc["by_position"]["1"]["n"] == 32
    for kw in ({"scoring_sha256": "5"*64}, {"parent_lora_file_sha256": "6"*64},
               {"recipe": replace(recipe, prompts=8)}, {"recipe": replace(recipe, anomaly_guard=True)},
               {"allowed_train_ids": ["train1"]}):
        with pytest.raises(ValueError):
            verify(doc, **kw)
    with pytest.raises(ValueError, match="independent"):
        verify(build(2))
    for key in ("bank_shas", "limits_by_index", "training_pair_ids"):
        changed = deepcopy(doc)
        changed[key][0] = changed[key][1]
        changed["calibration_sha256"] = ab.sha256_json({k: v for k, v in changed.items() if k != "calibration_sha256"})
        with pytest.raises(ValueError):
            verify(changed)


def test_calibration_uses_saved_endpoints_and_rolls_back(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import sampler, edit_nft
    from tests.test_semantic_rl_edit_nft import TinyLoRA, Euler, _joint_scores_factory
    from tests.test_semantic_rl_rollout import TinyPipeline, _condition
    from src.data.canvas_contract import native_pad
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    pipe = TinyPipeline()
    pipe.transformer = TinyLoRA().eval()
    cond = _condition(pipe, tmp_path, prompt="cal")
    canvas = native_pad((61, 59))
    recipe = cli.EditRecipe.pilot("joint", prompts=1, candidates=3, times=4, updates=1)
    policy = edit_nft.rollout_version("a"*64, cli.lora_parameters_digest(pipe.transformer), 0)
    rows = tuple(sampler.sample_candidate(pipe, cond, seed=s, steps=40, policy_version=policy) for s in range(3))
    scores = _joint_scores_factory()(cond, canvas, rows)
    monkeypatch.setattr(edit_nft, "sample_candidate", lambda *a, **kw: pytest.fail("resampled"))
    observed = cal.measure_proposal(pipe, recipe, "a"*64, "scorer", [(cond, canvas, rows, scores)])
    assert len(observed) == 40 and all(len(v) == 3 and max(v) > 0 for v in observed.values())
    assert pipe.transformer.lora_A.item() == .125
    stale = (replace(rows[0], policy_version="stale"), *rows[1:])
    with pytest.raises(ValueError):
        cal.measure_proposal(pipe, recipe, "a"*64, "scorer", [(cond, canvas, stale, scores)])


def test_saved_nft_batch_restarts_from_last_unscored_prompt(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import sampler, edit_nft, nft_scoring
    from tests.test_semantic_rl_edit_nft import TinyLoRA, Euler, _joint_scores_factory
    from tests.test_semantic_rl_rollout import TinyPipeline, _condition
    from src.data.canvas_contract import native_pad

    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    pipe = TinyPipeline()
    pipe.transformer = TinyLoRA().eval()
    cfg = edit_nft.EditRecipe.pilot("joint", prompts=2, candidates=3, times=4, updates=1)
    trainer = edit_nft.EditNFT(pipe, cfg, base_sha256="a"*64, reward_protocol="unit", velocity_limits=[10.]*40)
    tasks = {k: (_condition(pipe, tmp_path, prompt=k), native_pad((61, 59))) for k in ("a", "b")}
    calls = []
    # Use local test files in place of the external judge. Exercise real sampling, resume and Adam.
    def collect(pid, cond, cv, rows):
        calls.append(pid)
        if calls == ["a", "b"]:
            raise ab.UnbilledGroupError("test failure before payment")
        torch.save([r.final_latent for r in rows], tmp_path / f"{pid}.pt")
        return {"group_id": pid, "sha256": ab.sha256_json(pid), "seeds": [x.seed for x in rows]}, 1
    def restore(ref, *, condition, policy, **kwargs):
        tensors = torch.load(tmp_path / (ref["group_id"]+".pt"), weights_only=True)
        rows = tuple(sampler.Rollout(s, "n", t, (), (), condition.condition_sha256, policy, .7,
                     dict(sigmas=Euler.sigmas.tolist(), timesteps=Euler.timesteps.tolist(), sde_steps=[]))
                     for s, t in zip(ref["seeds"], tensors, strict=True))
        return rows, _joint_scores_factory()(condition, native_pad((61, 59)), rows)
    monkeypatch.setattr(nft_scoring, "restore_scored_group", restore)
    def run():
        return ab.run_nft_batch(trainer, tasks, seed=42, signature={"signature_sha256": "unit"},
                                ledger=ab.BatchResumeLedger(tmp_path / "resume.db"), collect=collect)
    with pytest.raises(RuntimeError, match="test failure"):
        run()
    assert trainer.state.updates == 0 and not trainer.optimizer.state
    receipt = run()
    assert calls == ["a", "b", "b"] and receipt["reused_groups"] == 1
    assert receipt["accepted"] and trainer.state.updates == 1 and receipt["backward_calls"] == 24
