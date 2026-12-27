"""Comprehensive offline regression tests for Tasks 1, 2, and 3 of the Gemini-to-NFT rectification."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl import edit_nft as nft, sampler
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_json
from src.pose_control.qwen21_semantic_rl.nft_ablation import (
    BatchResumeLedger,
    UnbilledGroupError,
    build_phase1_ablation_matrix,
    build_single_group_acceptance_manifest,
    canonical_matrix_digest,
    execute_atomic_batch,
    validate_ablation_matrix,
    validate_single_group_acceptance_manifest,
    verify_runtime_binding,
)
from src.pose_control.qwen21_semantic_rl.nft_calibration import (
    build_velocity_calibration,
    load_and_verify_calibration,
)
from src.pose_control.qwen21_semantic_rl.nft_scoring import (
    GroupBillingLedger,
    compute_global_scores,
    derive_nft_scores,
    extract_severe_candidates,
)
from src.pose_control.qwen21_semantic_rl.nft_validation_gate import (
    GateStateTracker,
    build_validation_gate_lock,
    evaluate_combined_gate,
)
from tests.test_semantic_rl_edit_nft import Euler, TinyLoRA, _PEFTTinyLoRA
from tests.test_semantic_rl_rollout import TinyPipeline, _condition


# ---------------- TASK 1: Global Formula, 3-Objective Derivation, Reuse & Fault Injection ----------------


def test_global_score_formula_explicit_missingness_and_applicability():
    seeds = (10, 11)
    rows = [
        {"judge_overall": 0.8, "identity": 0.9, "pose": 0.7, "preserve_clothing": 0.8, "background": 0.6, "person_count": 1.0},
        {"judge_overall": 0.4, "identity": 0.5, "pose": 0.6, "preserve_clothing": 0.7, "background": 0.5, "person_count": 1.0},
    ]
    scores, rec = compute_global_scores(rows, seeds)
    assert scores[10] == pytest.approx(0.5*0.8 + 0.2*0.9 + 0.12*0.7 + 0.1*0.8 + 0.05*0.6 + 0.03*1.0)
    assert rec["excluded_not_applicable"] == {}

    # When target background is unaligned, background is excluded and remaining weights renormalize to 1.0.
    rows_no_bg = [{**r, "background": None} for r in rows]
    scores_nobg, rec_nobg = compute_global_scores(rows_no_bg, seeds, target_background_aligned=False)
    assert "background" in rec_nobg["excluded_not_applicable"]
    assert sum(rec_nobg["active_weights"].values()) == pytest.approx(1.0)
    assert scores_nobg[10] > scores_nobg[11]

    # Evaluator failure (missing required pose or missing applicable identity) MUST abort, never coerce to 0.
    with pytest.raises(ValueError, match="Missing or nonfinite required global reward 'pose'"):
        compute_global_scores([{**rows[0], "pose": None}, rows[1]], seeds)
    with pytest.raises(ValueError, match="Missing or nonfinite required global reward 'identity'"):
        compute_global_scores([{**rows[0], "identity": None}, rows[1]], seeds, target_identity_eligible=True)


def test_one_group_response_derives_all_three_objectives_and_single_score_call_across_1_4_10_times(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    seeds = (100, 101, 102)
    region_ids = ("p1:face", "p1:right_hand")
    masks = torch.zeros(3, 2, 16)
    masks[:, 0, :4] = 1.0
    masks[:, 1, 4:8] = 1.0
    adv = torch.tensor([[0.15, -0.9981], [-0.40, 0.50], [0.25, 0.45]])
    protected = torch.zeros(3, 16, dtype=torch.bool)
    global_rows = [
        {"judge_overall": 0.7, "identity": 0.85, "pose": 0.6, "preserve_clothing": 0.8, "background": 0.5, "person_count": 1.0},
        {"judge_overall": 0.5, "identity": 0.70, "pose": 0.5, "preserve_clothing": 0.7, "background": 0.5, "person_count": 1.0},
        {"judge_overall": 0.8, "identity": 0.90, "pose": 0.8, "preserve_clothing": 0.9, "background": 0.6, "person_count": 1.0},
    ]
    anatomy = {"ordered_ids": ["C01", "C02", "C03"], "failures": {}}

    g_out, _ = derive_nft_scores(
        objective="global", seeds=seeds, region_ids=region_ids, masks=masks, advantages=adv,
        protected=protected, global_rewards=global_rows, anatomy=anatomy, ordered_cids=["C01", "C02", "C03"],
    )
    s_out, _ = derive_nft_scores(
        objective="spatial", seeds=seeds, region_ids=region_ids, masks=masks, advantages=adv,
        protected=protected, global_rewards=global_rows, anatomy=anatomy, ordered_cids=["C01", "C02", "C03"],
    )
    j_out, _ = derive_nft_scores(
        objective="joint", seeds=seeds, region_ids=region_ids, masks=masks, advantages=adv,
        protected=protected, global_rewards=global_rows, anatomy=anatomy, ordered_cids=["C01", "C02", "C03"],
    )
    assert set(g_out.keys()) == set(seeds)
    torch.testing.assert_close(s_out.advantages, adv)
    assert j_out.global_scores == g_out and torch.equal(j_out.regions.advantages, s_out.advantages)

    # Verify 1, 4, and 10 noise positions each consume EXACTLY ONE scoring call per group.
    for k in (1, 4, 10):
        pipe = TinyPipeline()
        pipe.transformer = TinyLoRA().eval()
        cond = _condition(pipe, tmp_path, prompt=f"k{k}")
        canvas = native_pad((61, 59))
        calls = {"n": 0}

        def _score_once(c, cv, rows):
            calls["n"] += 1
            s = tuple(r.seed for r in rows)
            out, _ = derive_nft_scores(
                objective="joint", seeds=s, region_ids=region_ids, masks=masks, advantages=adv,
                protected=protected, global_rewards=global_rows, anatomy=anatomy, ordered_cids=["C01", "C02", "C03"],
            )
            return out

        recipe = nft.EditRecipe.pilot("joint", prompts=1, candidates=3, times=k)
        tr = nft.EditNFT(pipe, recipe, base_sha256="a" * 64, reward_protocol="test-v1", velocity_limits=[10.0] * 40)
        rec = tr.step([(cond, canvas)], _score_once, seed=500 + k)
        assert rec["accepted"] and calls["n"] == 1 and rec["backward_calls"] == 3 * k


def test_arm_e_distinguishes_reviewed_clean_from_missing_review():
    seeds = (1, 2)
    # Reviewed & clean passes cleanly with empty severe_candidates.
    clean = extract_severe_candidates({"ordered_ids": ["C01", "C02"], "failures": {}}, ["C01", "C02"], seeds, require_review=True)
    assert clean == {}
    # Missing review result MUST fail for Arm E!
    with pytest.raises(ValueError, match="missing review result"):
        extract_severe_candidates(None, ["C01", "C02"], seeds, require_review=True)


def test_billing_ledger_separates_visual_repairs_retries_and_failures():
    ledger = GroupBillingLedger(max_total_tokens=1_000_000, max_calls=10)
    ledger.record_group_eval(
        group_id="g1", policy_version="p1", status="ok",
        metrics={
            "cache_hit": False,
            "attempts": 2,
            "sessions": [
                {"kind": "visual", "usage": {"total_tokens": 120_000}},
                {"kind": "numeric_patch", "usage": {"total_tokens": 3_500}},
            ],
        },
    )
    ledger.record_group_eval(group_id="g2", policy_version="p1", status="error", metrics=None, error="incomplete_reads")
    s = ledger.summary()
    assert s["visual_calls"] == 1 and s["repair_calls"] == 1 and s["retries"] == 1 and s["failed_calls"] == 1
    assert s["visual_tokens"] == 120_000 and s["repair_tokens"] == 3_500 and s["total_tokens"] == 123_500


def test_fault_injection_aborts_whole_batch_without_update(tmp_path, monkeypatch):
    """Verify missing image read, duplicate seed, swapped SHA, missing reply, and specialist failure all abort."""
    from src.pose_control.qwen21_semantic_rl.judge.group_reward.reward_adapter import resolve_candidate_mapping

    # 1. Swapped image SHA caught by resolve_candidate_mapping
    mapping = {
        "C01": {"candidate_id": "C01", "true_index": 0, "asset_sha256": "a" * 64},
        "C02": {"candidate_id": "C02", "true_index": 1, "asset_sha256": "b" * 64},
    }
    with pytest.raises(ValueError, match="Asset SHA256 mismatch"):
        resolve_candidate_mapping(mapping, expected_count=2, expected_asset_shas=["b" * 64, "a" * 64])

    # 2. Duplicate seed, missing image read, missing reply, and specialist failure abort EditNFT.step without touching LoRA.
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    pipe = TinyPipeline()
    pipe.transformer = TinyLoRA().eval()
    tasks = [(_condition(pipe, tmp_path, prompt="p1"), native_pad((61, 59)))]
    tr = nft.EditNFT(pipe, nft.EditRecipe.pilot("global", prompts=1, candidates=3, times=2),
                     base_sha256="a" * 64, reward_protocol="fault-v1", velocity_limits=[10.0] * 40)

    def _fail_missing_image(*args):
        raise ValueError("Gemini group judge did not read all 20 required images (read=19, expected=20)")

    def _fail_missing_reply(*args):
        raise RuntimeError("Group judge failed: empty_response")

    def _fail_specialist(*args):
        raise RuntimeError("Specialist SDPose evaluator failed on candidate 0: cuda_oom")

    def _fail_dup_seed(cond, canvas, rows):
        return {rows[0].seed: 0.5, rows[1].seed: 0.7}  # Missing 3rd seed

    for fn in (_fail_missing_image, _fail_missing_reply, _fail_specialist, _fail_dup_seed):
        with pytest.raises((ValueError, RuntimeError)):
            tr.step(tasks, fn, seed=300)
        assert tr.pipe.transformer.lora_A.item() == 0.125
        assert tr.state.updates == 0 and not tr.optimizer.state


# ---------------- TASK 2: Six-Arm Matrix Validation, CLI Dry-Run & Atomic Batch Orchestrator ----------------


def _valid_matrix():
    return build_phase1_ablation_matrix(
        base_manifest_sha256="1" * 64,
        parent_lora_sha256="2" * 64,
        parent_lora_tensor_digest="3" * 64,
        parent_commit_sha256="4" * 64,
        dataset_sha256="5" * 64,
        validation_sha256="6" * 64,
        regression_sha256="7" * 64,
        test_sha256="8" * 64,
        sample_order_sha256="9" * 64,
        cli_version="agy-1.6.2",
        cli_sha256="a" * 64,
        global_formula_sha256="b" * 64,
        velocity_calibration_by_arm={name: sha256_json(name) for name in "BCDEF"},
        validation_gate_sha256="e" * 64,
        kl_calibration_sha256="d" * 64,
        reward_protocol="group-face-hand-v1:expected:rank0",
    )


def test_all_reproduced_config_bugs_and_tamper_rehash_rejected():
    base = _valid_matrix()
    lock = deepcopy(base)
    validate_ablation_matrix(base, expected_lock=lock, expected_matrix_sha256=lock["matrix_sha256"], require_formal_budget=True)

    # Bug 1: Replacing parent SHA
    m1 = deepcopy(base)
    m1["parent_lora_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        validate_ablation_matrix(m1)

    # Bug 2: Changing ONLY B-F inner candidates to 2 (outer remains 8)
    m2 = deepcopy(base)
    for aid in ("B", "C", "D", "E", "F"):
        m2["arms"][aid]["recipe"]["candidates"] = 2
    m2["matrix_sha256"] = canonical_matrix_digest(m2)
    with pytest.raises(ValueError, match="outer/inner mismatch"):
        validate_ablation_matrix(m2)

    # Bug 3: Changing Arm A to edit_nft
    m3 = deepcopy(base)
    m3["arms"]["A"]["algorithm"] = "edit_nft"
    m3["arms"]["A"]["recipe"] = deepcopy(m3["arms"]["B"]["recipe"])
    m3["matrix_sha256"] = canonical_matrix_digest(m3)
    with pytest.raises(ValueError, match="Arm A must be spatial_grpo"):
        validate_ablation_matrix(m3)

    # Bug 4: Setting Arm E anomaly_guard to None
    m4 = deepcopy(base)
    m4["arms"]["E"]["recipe"]["anomaly_guard"] = None
    m4["matrix_sha256"] = canonical_matrix_digest(m4)
    with pytest.raises(ValueError, match="anomaly_guard must be strict bool"):
        validate_ablation_matrix(m4)

    # Bug 5: Tampering AND recomputing matrix_sha256 (caught by independent lock!)
    m5 = deepcopy(base)
    m5["seed"] = 999999
    m5["matrix_sha256"] = canonical_matrix_digest(m5)
    with pytest.raises(ValueError, match="differs from independently locked digest"):
        validate_ablation_matrix(m5, expected_lock=lock, expected_matrix_sha256=lock["matrix_sha256"])

    # Bug 6: Replacing holdout validation manifest SHA against lock
    m6 = deepcopy(base)
    m6["datasets"]["validation_sha256"] = "e" * 64
    m6["matrix_sha256"] = canonical_matrix_digest(m6)
    with pytest.raises(ValueError, match="differs from independent lock"):
        validate_ablation_matrix(m6, expected_lock=lock)

    # Bug 7: Changing judge/CLI version on resume runtime binding
    with pytest.raises(ValueError, match="Runtime scoring 'cli_version' differs"):
        verify_runtime_binding(
            base,
            arm_id="D",
            loaded_base_sha="1" * 64,
            loaded_parent_file_sha="2" * 64,
            loaded_parent_tensor_digest="3" * 64,
            loaded_lora_rank=32,
            scoring_signature={
                "model": "gemini-helium-high",
                "cli_version": "agy-1.5.30",  # Changed on resume!
                "cli_sha256": "a" * 64,
                "protocol": "group-face-hand-v1",
                "score_mode": "expected",
                "rank_advantage_weight": 0.0,
            },
            calibration_sha256="c" * 64,
            old_policy_version="old-v1",
        )


def test_single_group_manifest_isolated_from_formal_manifest():
    sg = build_single_group_acceptance_manifest(
        base_manifest_sha256="1" * 64,
        parent_lora_sha256="2" * 64,
        parent_lora_path="/path/lora.safetensors",
        parent_lora_tensor_digest="3" * 64,
        parent_commit_sha256="4" * 64,
        parent_stage="semantic_rl_step16",
        train_pair_id="pair_001",
        condition_manifest_sha256="5" * 64,
        validation_sha256="6" * 64,
        regression_sha256="7" * 64,
        test_sha256="8" * 64,
        reward_protocol="group-face-hand-v1:expected:rank0",
        cli_sha256="a" * 64,
        global_formula_sha256="b" * 64,
        velocity_calibration_sha256="c" * 64,
    )
    validate_single_group_acceptance_manifest(sg)
    with pytest.raises(ValueError):
        validate_ablation_matrix(sg)
    with pytest.raises(ValueError):
        validate_single_group_acceptance_manifest(_valid_matrix())


def test_six_arm_cli_preflight_and_dry_run_zero_io(tmp_path):
    from scripts.train.run_diffusion_nft import build_parser, cmd_dry_run, cmd_preflight

    mpath = tmp_path / "matrix.json"
    m = _valid_matrix()
    mpath.write_text(json.dumps(m), encoding="utf-8")
    lock = tmp_path / "trusted.json"
    lock.write_text(json.dumps({"matrix_sha256": m["matrix_sha256"]}), encoding="utf-8")
    parser = build_parser()

    pre = cmd_preflight(parser.parse_args(["preflight", "--manifest", str(mpath), "--lock", str(lock)]))
    assert pre["verified"] and pre["external_calls"] == 0 and pre["real_rollouts"] == 0 and pre["optimizer_updates"] == 0

    dry = cmd_dry_run(parser.parse_args(["dry-run", "--manifest", str(mpath), "--lock", str(lock)]))
    assert dry["all_arms_wired"] and dry["arms_checked"] == 6
    assert dry["external_calls"] == 0 and dry["real_rollouts"] == 0 and dry["optimizer_updates"] == 0
    for aid in ("A", "B", "C", "D", "E", "F"):
        assert dry["arms"][aid]["effective_candidates"] == 640
    for aid in ("B", "C", "D", "E", "F"):
        assert dry["arms"][aid]["candidate_time_pairs_per_update"] == 256
        assert dry["arms"][aid]["optimizer_steps_per_update"] == 1


def test_atomic_batch_last_group_failure_aborts_and_resume_never_double_bills(tmp_path):
    ledger_path = tmp_path / "ledger.json"
    ledger = BatchResumeLedger(ledger_path)
    prompts = [f"p{i}" for i in range(8)]
    billed_calls = []
    updates = []

    def _collect_fail_last(pid: str):
        if pid == "p7":
            raise UnbilledGroupError("last_group_judge_failed")
        billed_calls.append(pid)
        return f"bank_{pid}", 100_000, {"pid": pid}

    with pytest.raises(RuntimeError, match="last_group_judge_failed"):
        execute_atomic_batch(
            update_index=1, prompt_ids=prompts, ledger=ledger,
            collect_and_score_fn=_collect_fail_last,
            apply_update_fn=lambda batch: updates.append(batch) or {"accepted": True},
        )
    # Must NOT update on the first 7 groups!
    assert updates == []
    assert len(billed_calls) == 7

    # Resume from disk: must NOT re-bill p0..p6, only collect p7!
    resumed_ledger = BatchResumeLedger(ledger_path)
    resumed_calls = []

    def _collect_resume(pid: str):
        resumed_calls.append(pid)
        return f"bank_{pid}", 100_000, {"pid": pid}

    rec = execute_atomic_batch(
        update_index=1, prompt_ids=prompts, ledger=resumed_ledger,
        collect_and_score_fn=_collect_resume,
        apply_update_fn=lambda batch: updates.append(batch) or {"accepted": True},
    )
    assert rec["accepted"] and len(updates) == 1 and len(updates[0]) == 8
    assert resumed_calls == ["p7"]
    assert updates[0] == [{"pid": pid} for pid in prompts]

    # Attempting to re-consume bank_p0 on update 2 MUST be blocked!
    with pytest.raises(RuntimeError, match="already consumed"):
        execute_atomic_batch(
            update_index=2, prompt_ids=["p0"], ledger=resumed_ledger,
            collect_and_score_fn=lambda pid: ("bank_p0", 100_000, {"pid": pid}),
            apply_update_fn=lambda batch: {"accepted": True},
        )


# ---------------- TASK 3: Velocity Calibration, Rollback & Persistent Validation Stop Gate ----------------


def test_velocity_calibration_rejects_holdout_leak_missing_pos_and_placeholders():
    recipe_strat = nft.EditRecipe.pilot("joint", prompts=1, candidates=8, times=4)
    recipe_unif = nft.EditRecipe(prompts=1, candidates=8, times=4, time_sampling="uniform", clip=1.0)
    meas = {p: [1e-5 * (p + 1), 2e-5 * (p + 1)] for p in range(1, 40)}

    # Leak validation or test ID -> rejected.
    with pytest.raises(ValueError, match="leaked holdout"):
        build_velocity_calibration(
            meas, recipe=recipe_strat, lora_rank=32, base_manifest_sha256="1" * 64,
            parent_lora_file_sha256="2" * 64, parent_lora_digest="3" * 64,
            training_pair_ids=["t1", "v1"], excluded_validation_ids=["v1"],
        )

    # Valid stratified calibration (positions 1..39).
    cal = build_velocity_calibration(
        meas, recipe=recipe_strat, lora_rank=32, base_manifest_sha256="1" * 64,
        parent_lora_file_sha256="2" * 64, parent_lora_digest="3" * 64,
        training_pair_ids=["t1", "t2"], excluded_validation_ids=["v1"], excluded_test_ids=["te1"],
    )
    limits, _ = load_and_verify_calibration(
        cal, recipe=recipe_strat, lora_rank=32, base_manifest_sha256="1" * 64,
        parent_lora_digest="3" * 64, expected_sha256=cal["calibration_sha256"],
    )
    assert len(limits) == 40

    # Uniform recipe needs position 0 -> missing pos 0 MUST fail!
    with pytest.raises(ValueError, match="missing required positions"):
        load_and_verify_calibration(
            cal, recipe=recipe_unif, lora_rank=32, base_manifest_sha256="1" * 64, parent_lora_digest="3" * 64,
        )

    # Flat placeholder 1.0 MUST be rejected!
    flat_meas = {p: [0.5] for p in range(1, 40)}
    flat_cal = build_velocity_calibration(
        flat_meas, recipe=recipe_strat, lora_rank=32, base_manifest_sha256="1" * 64,
        parent_lora_file_sha256="2" * 64, parent_lora_digest="3" * 64,
        training_pair_ids=["t1"], p95_multiplier=2.0, max_multiplier=2.0,
    )
    with pytest.raises(ValueError, match="placeholder"):
        load_and_verify_calibration(
            flat_cal, recipe=recipe_strat, lora_rank=32, base_manifest_sha256="1" * 64, parent_lora_digest="3" * 64,
        )


def test_audit_over_limit_and_nonfinite_restore_all_state_and_clear_grad(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "prepare_schedule", lambda *args: (Euler(), 0.))
    pipe = TinyPipeline()
    pipe.transformer = TinyLoRA().eval()
    tasks = [(_condition(pipe, tmp_path, prompt="p1"), native_pad((61, 59)))]
    recipe = nft.EditRecipe.pilot("global", prompts=1, candidates=3, times=4)
    tr = nft.EditNFT(pipe, recipe, base_sha256="a" * 64, reward_protocol="audit-v1", velocity_limits=[10.0] * 40)
    scorer = lambda c, cv, rows: {r.seed: float(i) for i, r in enumerate(rows)}

    r1 = tr.step(tasks, scorer, seed=10)
    assert r1["accepted"] and r1["audit_positions_per_candidate"] == 1
    assert r1["audit_coverage_rate"] == pytest.approx(0.25)
    assert all("audited_position" in c and c["passed"] for c in r1["checks"])

    # Snapshot all state after step 1.
    p = tr.pipe.transformer.lora_A
    cur1, old1, ref1 = p.detach().clone(), tr.state.old.weights[0].clone(), tr.state.reference.weights[0].clone()
    opt1 = {k: v.clone() for k, v in tr.optimizer.state[p].items()}

    # Inject non-finite velocity prediction during audit -> must raise AND restore ALL state + clear grad!
    def _nan_audit(probes):
        raise FloatingPointError("Nonfinite proposed policy")

    monkeypatch.setattr(tr, "_audit", _nan_audit)
    with pytest.raises(FloatingPointError):
        tr.step(tasks, scorer, seed=10)
    assert tr.state.updates == 1 and p.grad is None
    assert torch.equal(p, cur1) and torch.equal(tr.state.old.weights[0], old1) and torch.equal(tr.state.reference.weights[0], ref1)
    for k, v in opt1.items():
        assert torch.equal(tr.optimizer.state[p][k], v)


def _eval_report(group_ids, *, seed=20261214, delta_overrides=None, arm_n_overrides=None, evaluator_error=None):
    base = {
        "identity_cosine": (0.65, len(group_ids)),
        "pose_oks": (0.72, len(group_ids)),
        "background": (0.80, len(group_ids)),
        "hands_placement": (0.68, len(group_ids)),
        "hands_gesture": (0.60, len(group_ids)),
        "person_count": (1.00, len(group_ids)),
    }
    deltas = dict(delta_overrides or {})
    arm_ns = dict(arm_n_overrides or {})
    parent_m, arm_m, diff_m = {}, {}, {}
    for k, (val, n) in base.items():
        d = deltas.get(k, 0.005)
        an = arm_ns.get(k, n)
        parent_m[k] = {"mean": val, "measured_groups": n}
        arm_m[k] = {"mean": val + d, "measured_groups": an}
        diff_m[k] = {"mean": d, "measured_groups": min(an, n)}
    policies = {"parent": "3", "sft": "2", "arm_d": "5"}
    def point(i, name):
        values = arm_m if name == "arm_d" else parent_m
        return {
            "metrics": {k: v["mean"] if i < v["measured_groups"] else None for k, v in values.items()},
            "fairness": {"condition_sha256": sha256_json(i), "initial_noise_sha256": sha256_json([i]),
                         "sampler": "custom_euler", "schedule": {"timesteps": list(range(40)), "sde_steps": []}},
        }
    return {
        "seed": seed,
        "steps": 40,
        "base_manifest_sha256": "1" * 64,
        "evaluator": {"pose_backend": "sdpose"},
        "evaluator_error": evaluator_error,
        "policies": {k: {"lora": {"sha256": v * 64}} for k, v in policies.items()},
        "manifests": [{"sha256": sha256_json(gid)} for gid in group_ids],
        "groups": [{"group_id": gid, "arms": {name: point(i, name) for name in policies}}
                   for i, gid in enumerate(group_ids)],
        "summary": {"parent": parent_m, "arm_d": arm_m, "arm_d_minus_parent": diff_m},
    }


def test_validation_stop_gate_all_failure_modes_and_persistent_counter(tmp_path):
    val_ids = [f"v{i:02d}" for i in range(20)]
    reg_ids = [f"r{i:02d}" for i in range(4)]
    test_ids = [f"te{i:02d}" for i in range(20)]
    lock = build_validation_gate_lock(
        base_manifest_sha256="1" * 64,
        sft_baseline_sha256="2" * 64,
        parent_lora_file_sha256="3" * 64,
        parent_lora_digest="4" * 64,
        validation_20_ids=val_ids,
        regression_4_ids=reg_ids,
        excluded_test_ids=test_ids,
        eval_seed=20261214,
        evaluator_signature={"pose_backend": "sdpose"},
        validation_manifest_shas=list(map(sha256_json, val_ids)),
        regression_manifest_shas=list(map(sha256_json, reg_ids)),
        max_consecutive_failures=2,
    )
    state_path = tmp_path / "gate_state.json"
    tracker = GateStateTracker(state_path, lock_sha256=lock["lock_sha256"], max_consecutive_failures=2)

    # 1. Passing report -> approves checkpoint U01.
    ok_res = evaluate_combined_gate(
        lock, val_report=_eval_report(val_ids), reg_report=_eval_report(reg_ids), arm="arm_d",
    )
    assert ok_res["passed"]
    e1 = tracker.record_gate(step=1, checkpoint={"step": 1, "sha": "ckpt1", "lora_file_sha256": "5"*64}, gate_result=ok_res)
    assert e1["passed"] and e1["approved_checkpoint"]["sha"] == "ckpt1" and e1["consecutive_failures"] == 0

    # 2. Hand gesture drop -> fails gate, approved_checkpoint stays ckpt1, last_checkpoint becomes ckpt2!
    fail_gesture = evaluate_combined_gate(
        lock, val_report=_eval_report(val_ids, delta_overrides={"hands_gesture": -0.06}),
        reg_report=_eval_report(reg_ids), arm="arm_d",
    )
    assert not fail_gesture["passed"] and any("hands_gesture" in f for f in fail_gesture["failures"])
    e2 = tracker.record_gate(step=5, checkpoint={"step": 5, "sha": "ckpt5", "lora_file_sha256": "5"*64}, gate_result=fail_gesture)
    assert not e2["passed"] and not e2["stopped"] and e2["consecutive_failures"] == 1
    assert tracker.state["approved_checkpoint"]["sha"] == "ckpt1"
    assert tracker.state["last_checkpoint"]["sha"] == "ckpt5"

    # 3. Missing person on second check -> 2 consecutive failures -> STOPPED!
    fail_person = evaluate_combined_gate(
        lock, val_report=_eval_report(val_ids, delta_overrides={"person_count": -0.10}),
        reg_report=_eval_report(reg_ids), arm="arm_d",
    )
    assert not fail_person["passed"] and any("person_count" in f for f in fail_person["failures"])
    e3 = tracker.record_gate(step=10, checkpoint={"step": 10, "sha": "ckpt10", "lora_file_sha256": "5"*64}, gate_result=fail_person)
    assert e3["stopped"] and e3["consecutive_failures"] == 2
    assert tracker.state["approved_checkpoint"]["sha"] == "ckpt1"

    # 4. Restart: reload GateStateTracker -> retains failure count, approved_checkpoint, and stopped=True!
    reloaded = GateStateTracker(state_path, lock_sha256=lock["lock_sha256"])
    assert reloaded.state["consecutive_failures"] == 2 and reloaded.state["stopped"]
    assert reloaded.state["approved_checkpoint"]["sha"] == "ckpt1"
    with pytest.raises(RuntimeError, match="already stopped"):
        reloaded.record_gate(step=11, checkpoint={"step": 11, "sha": "ckpt11"}, gate_result=ok_res)

    # 5. Coverage drop, evaluator failure, and seed mismatch are rejected/raise!
    cov_drop = evaluate_combined_gate(
        lock, val_report=_eval_report(val_ids, arm_n_overrides={"identity_cosine": 18}),
        reg_report=_eval_report(reg_ids), arm="arm_d",
    )
    assert not cov_drop["passed"] and any("coverage_drop:identity_cosine" in f for f in cov_drop["failures"])
    with pytest.raises(RuntimeError, match="Evaluator failure"):
        evaluate_combined_gate(
            lock, val_report=_eval_report(val_ids, evaluator_error="sdpose_worker_crashed"),
            reg_report=_eval_report(reg_ids), arm="arm_d",
        )
    with pytest.raises(ValueError, match="Eval seed mismatch"):
        evaluate_combined_gate(
            lock, val_report=_eval_report(val_ids, seed=999), reg_report=_eval_report(reg_ids), arm="arm_d",
        )


def test_gemini_nft_group_scorer_end_to_end_and_incomplete_read_abort(tmp_path, monkeypatch):
    """Test GeminiNFTGroupScorer directly with 20-image GroupWorkspace (pass vs 19/20 incomplete read vs SDPose fail)."""
    from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import GroupEvaluationResult
    from src.pose_control.qwen21_semantic_rl.judge.group_reward.manifest import FACE_HAND_PROTOCOL
    from src.pose_control.qwen21_semantic_rl.nft_scoring import (
        GeminiNFTGroupScorer,
        GroupBillingLedger,
        TaskScoringContext,
    )
    from src.pose_control.qwen21_semantic_rl.sampler import Rollout

    # Create tiny source & pose PNGs in an isolated catalog dir (so _condition doesn't overwrite them)
    import hashlib
    hw = (64, 64)
    cat_dir = tmp_path / "catalog"
    cat_dir.mkdir()
    src_path = cat_dir / "source.png"
    pose_path = cat_dir / "pose.png"
    Image.new("RGB", hw, (120, 140, 160)).save(src_path)
    Image.new("RGB", hw, (10, 20, 30)).save(pose_path)
    src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
    pose_sha = hashlib.sha256(pose_path.read_bytes()).hexdigest()

    def _person(cx):
        pts = [[cx, 32.0]] * 134
        # Place face (23..90) and hands (91..111, 112..132) inside 64x64
        for i in range(23, 91):
            pts[i] = [cx + (i % 5) - 2.0, 16.0 + (i % 3)]
        for i in range(91, 112):
            pts[i] = [cx - 8.0 + (i % 4), 38.0 + (i % 4)]
        for i in range(112, 133):
            pts[i] = [cx + 8.0 + (i % 4), 38.0 + (i % 4)]
        pts[0], pts[5], pts[6], pts[9], pts[10], pts[11], pts[12] = (
            [cx, 16.0], [cx - 6, 26.0], [cx + 6, 26.0], [cx - 8, 38.0], [cx + 8, 38.0], [cx - 5, 48.0], [cx + 5, 48.0],
        )
        return {"box_xyxy": [cx - 12, 8, cx + 12, 58], "points": pts, "scores": [0.95] * 134}

    target_people = [_person(20.0), _person(44.0)]
    group = {
        "group_id": "synthetic_dual_test",
        "hw": list(hw),
        "prompt": "Move both people into the target pose.",
        "source": {"path": "source.png", "sha256": src_sha, "upload_class": "xiaohongshu_real_person_rgb"},
        "pose": {"path": "pose.png", "sha256": pose_sha, "upload_class": "pose_skeleton_render"},
        "source_people": target_people,
        "target_people": target_people,
    }
    cfg = load_config("configs/semantic_feedback_rl_face_hand.yaml")
    cfg = replace(
        cfg,
        rl=replace(cfg.rl, group_size=8, endpoint_weight=0.0, two_image_prompt=False),
        region=replace(cfg.region, min_valid=4, std_floor=0.01, min_hand_diagonal_px=1.0),
    )

    class _FakePose:
        def __init__(self, fail=False):
            self.fail = fail
        def detect(self, image):
            if self.fail:
                raise RuntimeError("sdpose_worker_boom")
            return {"people": target_people, "raw_detections": 2}

    class _FakeBank:
        def __init__(self, fail=False):
            self.pose = _FakePose(fail=fail)
        def _faces(self, image, boxes):
            return (torch.ones(512).numpy(), torch.ones(512).numpy())

    class _FakeJudge:
        def __init__(self, read_count=20):
            self.read_count = read_count
        def _cli_identity(self):
            return "agy-1.5.30", "5" * 64
        def evaluate_group(self, ws):
            cids = ws.manifest["read_order"]
            cands = []
            for idx, cid in enumerate(cids):
                sc = 3 if idx % 2 == 0 else 1
                dist = {"0": 0, "1": 100, "2": 0, "3": 0, "4": 0} if sc == 1 else {"0": 0, "1": 0, "2": 0, "3": 100, "4": 0}
                regs = []
                for reg_spec in ws.manifest["applicable_regions"]:
                    rid = reg_spec["region_id"] if isinstance(reg_spec, dict) else reg_spec
                    pid, part = rid.split(":")
                    attrs = {}
                    if part == "face":
                        # No face contrast, while hands still have training signal.
                        attrs = {k: {"score": 3, "confidence": 0.9} for k in ("identity", "structure", "detail")}
                    elif part in ("left_hand", "right_hand"):
                        attrs = {k: {"score": sc, "confidence": 0.9} for k in ("topology", "wrist", "shape", "texture")}
                    elif part == "interaction":
                        attrs = {"contact": {"score": sc, "confidence": 0.9}}
                    regs.append({
                        "region_id": rid, "person_id": pid, "body_part": part,
                        "visibility": "visible", "evaluable": True, "score": sc,
                        "score_distribution": dist, "confidence": 0.9,
                        "bbox": {"p1:face": [235, 255, 343, 630], "p2:face": [610, 255, 718, 630]}.get(
                            rid, [100, 100, 900, 900]),
                        "error_type": "none", "severity": "none",
                        "evidence": "ok", "correction_hint": "", "attributes": attrs,
                        "gesture_mismatch": False, "protocol_version": FACE_HAND_PROTOCOL,
                    })
                cands.append({
                    "candidate_id": cid, "overall_score": sc, "overall_distribution": dist,
                    "overall_evidence": "ok", "preservation": {
                        "pose": sc, "identity": sc, "clothing": sc, "background": sc, "person_count_correct": True,
                    },
                    "anatomy_diagnosis": {"severe_anatomy_defect": False, "defect_types": [], "affected_regions": [], "evidence": "ok", "summary": "ok"},
                    "regions": regs, "correction_suggestions": [],
                })
            reg_id_list = [r["region_id"] if isinstance(r, dict) else r for r in ws.manifest["applicable_regions"]]
            rankings = [{"dimension": d, "rank_groups": [[c] for c in cids], "excluded": [], "evidence": "ok"}
                        for d in ("overall", *reg_id_list)]
            raw = {"group_id": ws.group_id, "candidates": cands, "rankings": rankings}
            (ws.judge_results / "response_validated.json").write_text(json.dumps(raw), encoding="utf-8")
            from src.pose_control.qwen21_semantic_rl.judge.group_reward.rank_compiler import compile_group_rankings
            from src.pose_control.qwen21_semantic_rl.judge.group_reward.score_compiler import compile_expected_scores
            comp_s = compile_expected_scores(raw, score_mode="expected", strict_anatomy_gate=True, protocol_version=FACE_HAND_PROTOCOL)
            comp_r = compile_group_rankings(raw, cids)
            result = GroupEvaluationResult(
                status="ok", error=None, cache_key="k1", cache_hit=False, latency_s=1.0, attempts=1,
                session_sha256="s" * 64, model=cfg.judge.model, effort=cfg.judge.reasoning_effort,
                raw_response=raw, validated_response=raw, compiled_scores=comp_s, compiled_rankings=comp_r,
                event_report=None, validation_report=None,
                usage={"total_tokens": 50_000},
                metrics={
                    "status": "ok", "cache_hit": False, "attempts": 1,
                    "model": cfg.judge.model, "cli_sha256": "5" * 64, "cli_version": "agy-1.5.30",
                    "protocol_version": FACE_HAND_PROTOCOL,
                    "required_files_read_count": self.read_count, "required_files_expected_count": 20,
                    "sessions": [{"kind": "visual", "usage": {"total_tokens": 50_000}}],
                },
            )
            (ws.judge_results / "metrics.json").write_text(json.dumps(result.metrics), encoding="utf-8")
            return result

    pipe = TinyPipeline()
    cond = _condition(pipe, tmp_path, prompt="dual")
    canvas = native_pad(hw)
    rows = tuple(
        Rollout(seed=10 + i, initial_noise_sha256="n" * 64, final_latent=torch.randn(1, 16, 64, dtype=torch.bfloat16),
                replay=(), step_latents=(), condition_sha256=cond.condition_sha256,
                policy_version="old-v1", noise_level=0.0,
                schedule={"timesteps": Euler.timesteps.tolist(), "sigmas": Euler.sigmas.tolist(), "sde_steps": []})
        for i in range(8)
    )
    client = SimpleNamespace(ledger=None, backend=SimpleNamespace(revision="gemini-helium-high@agy-1.5.30"))
    decode_fn = lambda p, lat, size: Image.new("RGB", size, (int(lat.abs().sum().item()) % 200 + 20, 100, 120))

    # Case 1: Incomplete reads (19/20) MUST abort!
    scorer_bad_reads = GeminiNFTGroupScorer(
        cfg=cfg, objective="joint", pipe=pipe, client=client, bank=_FakeBank(),
        group_judge=_FakeJudge(read_count=19), output_root=tmp_path / "run_19",
        tasks_by_condition_sha={cond.condition_sha256: TaskScoringContext(group=group, root=cat_dir)},
        expected_required_images=20, decode_fn=decode_fn,
    )
    with pytest.raises(ValueError, match="did not read all 20 required images"):
        scorer_bad_reads(cond, canvas, rows)
    assert scorer_bad_reads.billing.failed_calls == 1

    # Case 2: SDPose failure MUST abort!
    scorer_bad_pose = GeminiNFTGroupScorer(
        cfg=cfg, objective="joint", pipe=pipe, client=client, bank=_FakeBank(fail=True),
        group_judge=_FakeJudge(read_count=20), output_root=tmp_path / "run_pose_err",
        tasks_by_condition_sha={cond.condition_sha256: TaskScoringContext(group=group, root=cat_dir)},
        expected_required_images=20, decode_fn=decode_fn,
    )
    with pytest.raises(RuntimeError, match="sdpose_worker_boom"):
        scorer_bad_pose(cond, canvas, rows)

    # Case 3: Duplicate seed MUST abort before touching judge!
    with pytest.raises(ValueError, match="Duplicate"):
        scorer_bad_reads(cond, canvas, (rows[0], rows[0], *rows[2:]))

    # Case 4: Valid 20/20 group -> returns JointScores cleanly with billing & receipt!
    scorer_ok = GeminiNFTGroupScorer(
        cfg=cfg, objective="joint", pipe=pipe, client=client, bank=_FakeBank(),
        group_judge=_FakeJudge(read_count=20), output_root=tmp_path / "run_ok",
        tasks_by_condition_sha={cond.condition_sha256: TaskScoringContext(group=group, root=cat_dir)},
        expected_required_images=20, decode_fn=decode_fn,
    )
    joint_scores = scorer_ok(cond, canvas, rows)
    assert set(joint_scores.global_scores.keys()) == set(range(10, 18))
    assert joint_scores.regions.seeds == tuple(range(10, 18))
    assert scorer_ok.billing.visual_calls == 1 and scorer_ok.billing.total_tokens == 50_000
    assert len(scorer_ok.receipts) == 1 and scorer_ok.receipts[0]["required_files_read_count"] == 20
    regions = joint_scores.regions
    for i, rid in enumerate(regions.region_ids):
        if rid.endswith(":face"):
            assert not regions.advantages[:, i].any()
            assert not regions.masks[:, i].any()
            assert regions.ungated_masks[:, i].any()
    from src.pose_control.qwen21_semantic_rl.nft_scoring import seal_scored_group, restore_scored_group
    ref = seal_scored_group(scorer_ok.receipts[0], purpose="calibration")
    assert ref["group_id"] == group["group_id"]
    options = dict(condition=cond, policy="old-v1", signature=scorer_ok.scorer_signature(),
                   recipe=nft.EditRecipe.pilot("joint"), purpose="calibration")
    restored_rows, restored = restore_scored_group(ref, **options)
    assert [r.seed for r in restored_rows] == [r.seed for r in rows]
    assert restored.global_scores == joint_scores.global_scores
    assert torch.equal(restored.regions.masks, regions.masks)
    assert torch.equal(restored.regions.ungated_masks, regions.ungated_masks)
    with pytest.raises(ValueError):
        restore_scored_group(ref, **{**options, "purpose": "training"})
    with pytest.raises(ValueError):
        restore_scored_group(ref, **{**options, "policy": "stale"})
    (Path(ref["path"]) / "credit.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA"):
        restore_scored_group(ref, **options)
