"""Offline contracts for isolated Arm D 5-step pilot (`1x8x4x5`):
- Manifest, 5-pair order digest, fixed root seed 2027010100 (single offset in sampler), 40 candidate seeds.
- Calibration & training isolation: 4 calibration banks recalibrated for updates=5 with rollback (40x32=1,280 values),
  and old updates=1 calibration strictly rejected by updates=5 recipe.
- Scorer signature compatibility: schema_retries=0 keeps exact signature `2efd581d1f58...`, while repair_scores=False
  alters it (`29fb13ec...`), so zero-retry + pre-request repair budget gating (`max_repair_calls=0`) protects quota
  without drifting scorer signature.
- Continuous 5-step vs interrupted-at-step-2 resumed-to-5 bit-exact parity (Current, Old, Reference, Adam, RNG, seeds, ledger)
  plus bank re-consumption blocking.
- Four fault-recovery scenarios (scored-bank ready, weights written before ledger commit, ledger committed with incomplete
  checkpoint, evaluation interrupted) + ambiguous pending_request hard stop.
- Pre-request persistent request budget (failures consume quota, survives restart, records all attempts, blocks numeric repair).
- Step 1/5 validation gate lock (`check_schedule=(1, 5)`): Step 1 any comparison failure halts immediately before Step 2;
  Step 1 vs Step 5 baseline drift detection.
- Per-hand learning signals distinguishing topology vs texture-only activation, and hard stop with preserved evidence when
  effective hand gradient is absent.
"""
from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.train import run_diffusion_nft as cli
from src.data.canvas_contract import native_pad
from contextlib import nullcontext
from src.pose_control.qwen21_semantic_rl import sampler as _sampler_mod
from src.pose_control.qwen21_semantic_rl.conditioning import Condition, condition_digest
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_json
from src.pose_control.qwen21_semantic_rl.d5_pilot import (
    AmbiguousRecoveryError,
    BaselineDriftError,
    BudgetExhaustedError,
    D5_PILOT_CHECK_SCHEDULE,
    D5_PILOT_DEFAULT_TRAIN_IDS,
    D5_PILOT_EXPECTED_ORDER_SHA,
    D5_PILOT_EXPECTED_SCORER_SHA,
    D5_PILOT_ROOT_SEED,
    IncompleteCheckpointError,
    NoEffectiveHandGradientError,
    PersistentRequestBudget,
    RepairBudgetExhaustedError,
    build_d5_pilot_manifest,
    calibrate_d5_from_banks,
    d5_pilot_candidate_seeds,
    d5_pilot_recipe,
    run_d5_pilot_loop,
    summarize_step_learning_signals,
    training_order_digest,
    validate_d5_pilot_manifest,
    verify_baseline_eval_consistency,
    write_synthetic_verified_bank,
)
from src.pose_control.qwen21_semantic_rl.edit_nft import EditNFT, EditRecipe, rollout_version
from src.pose_control.qwen21_semantic_rl.judge.group_reward.cli_runner import (
    GroupCLIRunner,
    GroupRewardJudge,
)
from src.pose_control.qwen21_semantic_rl.judge.group_reward.workspace import GroupWorkspace
from src.pose_control.qwen21_semantic_rl.lora import lora_parameters_digest
from src.pose_control.qwen21_semantic_rl.nft_ablation import BatchResumeLedger, verify_runtime_binding
from src.pose_control.qwen21_semantic_rl.nft_calibration import (
    build_velocity_calibration,
    load_and_verify_calibration,
)
from src.pose_control.qwen21_semantic_rl.nft_scoring import scorer_signature
from src.pose_control.qwen21_semantic_rl.nft_validation_gate import build_validation_gate_lock
from src.pose_control.qwen21_semantic_rl.rollout_bank import seal as seal_bank
from src.pose_control.qwen21_semantic_rl.sampler import sample_candidate


REAL_5_ORDER = [
    ("author4_pair_808_6426fda6", "125a44335351ade4ad023224ebe820dce751ea251b7605e52a1453743cc7d5d8"),
    ("pair_046_6a9ba735", "7b749f4445cb3bb668da1b987e70e7a25d8a0624e17b09f9eadc715619b150a0"),
    ("author5_pair_188_6831a9f5", "4e6e1fb4f7add75240df5ed37bbbf4f1ac254fe2661eeaa01ec162117c203186"),
    ("author6_pair_226_6871ee96", "3103ee09318e4b75ffa22dc4482a3c7e867cf8669d8215090c7c0a17e9e8672c"),
    ("author5_pair_115_65f57d79", "a5cc8cae520ffa006ec9513b37da6d2e8c78f79fbc1012f2556caf7c6ea0befa"),
]


class _ToyScheduler:
    config = {}
    sigmas = torch.linspace(1.0, 0.0, 41)
    timesteps = sigmas[:-1] * 1000.0

    def step(self, velocity, t, latent, *, return_dict):
        return (latent - velocity / 40.0,)


class _ToyLoraBlock(torch.nn.Module):
    def __init__(self, adapter_name: str = "semantic_rl"):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({adapter_name: torch.nn.Linear(64, 4, bias=False)})
        self.lora_B = torch.nn.ModuleDict({adapter_name: torch.nn.Linear(4, 64, bias=False)})
        self.adapter_name = adapter_name

    def forward(self, z):
        return self.lora_B[self.adapter_name](self.lora_A[self.adapter_name](z))


class _ToyTransformer(torch.nn.Module):
    def __init__(self, adapter_name: str = "semantic_rl"):
        super().__init__()
        self.frozen_proj = torch.nn.Linear(64, 64, bias=False)
        for p in self.frozen_proj.parameters():
            p.requires_grad_(False)
        self.block = _ToyLoraBlock(adapter_name)
        self.config = SimpleNamespace(in_channels=64)

    def cache_context(self, name):
        return nullcontext()

    def forward(self, **inputs):
        z = inputs["hidden_states"]
        ts = inputs["timestep"].to(z.dtype).view(-1, 1, 1)
        text = int((~inputs["img_mask"][0]).sum())
        base = self.frozen_proj(z)
        delta = 100.0 * self.block(z)
        out = torch.tanh(base + delta) * (0.5 + 1.0 * ts)
        return (torch.cat([z.new_zeros(1, text, 64), out], dim=1),)


def _make_pipe(adapter_name: str = "semantic_rl"):
    gen = torch.Generator().manual_seed(12345)
    model = _ToyTransformer(adapter_name)
    with torch.no_grad():
        model.frozen_proj.weight.copy_(torch.randn(64, 64, generator=gen) * 0.05)
        model.block.lora_A[adapter_name].weight.copy_(torch.randn(4, 64, generator=gen) * 0.5)
        model.block.lora_B[adapter_name].weight.copy_(torch.randn(64, 4, generator=gen) * 1e-3)
    model.eval()
    return SimpleNamespace(
        transformer=model, scheduler=_ToyScheduler(), vae_scale_factor=16, latent_channels=64,
        _pack_latents=lambda latents, b, c, h, w: latents.reshape(b, c, h * w).transpose(1, 2),
    )


@pytest.fixture(autouse=True)
def _patch_toy_schedule(monkeypatch):
    monkeypatch.setattr(_sampler_mod, "prepare_schedule", lambda *args, **kwargs: (_ToyScheduler(), 0.0))


def _d5_cfg():
    base = load_config(Path("configs/semantic_feedback_rl_face_hand.yaml"))
    return replace(
        base,
        judge=replace(base.judge, schema_retries=0),
        region=replace(
            base.region,
            count_dispute_policy="duplicate_box_review_v2",
            reservation_policy="pre_eligibility_union_v1",
        ),
    )


def _make_cond(label: str, base_sha: str, canvas):
    g = torch.Generator().manual_seed(int(sha256_json(["d5_test_cond", label])[:8], 16))
    refs = (
        ("source", Path(f"test/{label}/source.png"), sha256_json(["src", label]), (4, 4)),
        ("pose", Path(f"test/{label}/pose.png"), sha256_json(["pose", label]), (4, 4)),
    )
    prompt = f"test {label}"
    img_mask = torch.tensor([[False, True, True, True, True, False, True, True, True, True, False, True, True, True, True]])
    embeds = torch.randn(1, img_mask.size(1), 5, generator=g)
    csha = condition_digest(
        prompt, base_sha, canvas.canvas_hw,
        ((r, s, hw) for r, _, s, hw in refs), embeds.dtype,
    )
    return Condition(
        prompt=prompt,
        references=refs,
        target_hw=canvas.canvas_hw,
        base_sha256=base_sha,
        condition_sha256=csha,
        reference_latents=torch.randn(1, 32, 64, generator=g),
        prompt_embeds=embeds,
        prompt_mask=None,
        img_mask=img_mask,
    )


def _write_bank(
    root: Path,
    pid: str,
    cond: Condition,
    rows: tuple,
    *,
    purpose: str,
    policy: str,
    sig: dict,
    cfg,
    n_tok: int,
    hand_active: bool = True,
    texture_only_slot: str | None = "p1:left_hand",
):
    return write_synthetic_verified_bank(
        root, pid=pid, cond=cond, canvas=native_pad((64, 64), center=False), rows=rows,
        purpose=purpose, policy=policy, sig=sig, cfg=cfg,
        hand_active=hand_active, texture_only_slot=texture_only_slot,
    )


def _make_d5_fixture(tmp_path: Path):
    cfg = _d5_cfg()
    sig = scorer_signature(cfg, "joint", "agy-1.5.30", cli.AGY_SHA256)
    base_sha = cfg.base_manifest_sha256
    parent_file_sha = cfg.lora.init_sha256
    sft_sha = "090c7c4d44fe3c849f7354fb72204fce33ec1080ee653b6a0c65ea5ab00695d3"
    canvas = native_pad((64, 64), center=False)

    pipe_cal = _make_pipe()
    parent_digest = lora_parameters_digest(pipe_cal.transformer)
    policy0 = rollout_version(base_sha, parent_digest, 0)

    cal_ids = [f"cal_pair_{i:02d}" for i in range(4)]
    cal_conds = [(_make_cond(cid, base_sha, canvas), canvas) for cid in cal_ids]
    cal_refs = []
    for idx, (cid, (cond, cv)) in enumerate(zip(cal_ids, cal_conds)):
        s0 = 2026122900 + idx * 8
        rows = tuple(sample_candidate(pipe_cal, cond, seed=s0 + j, steps=40, policy_version=policy0, sde_steps=())
                     for j in range(8))
        cal_refs.append(_write_bank(
            tmp_path / "cal_banks" / cid, cid, cond, rows,
            purpose="calibration", policy=policy0, sig=sig, cfg=cfg, n_tok=canvas.token_count,
        ))
    cal_out = calibrate_d5_from_banks(
        pipe=pipe_cal, conditions=cal_conds, bank_refs=cal_refs,
        base_sha256=base_sha, parent_lora_file_sha256=parent_file_sha, parent_lora_digest=parent_digest,
        lora_rank=32, signature=sig, allowed_train_ids=cal_ids,
    )
    cal_doc = cal_out["calibration"]

    val_ids = [f"val_{i:02d}" for i in range(20)]
    reg_ids = [f"reg_{i:02d}" for i in range(4)]
    val_shas = [sha256_json(["val", x]) for x in val_ids]
    reg_shas = [sha256_json(["reg", x]) for x in reg_ids]
    eval_sig = {"pose_backend": "sdpose", "estimator": "SDPose-Wholebody", "detector": "YOLO11x"}
    gate_lock = build_validation_gate_lock(
        base_manifest_sha256=base_sha, sft_baseline_sha256=sft_sha,
        parent_lora_file_sha256=parent_file_sha, parent_lora_digest=parent_digest,
        validation_20_ids=val_ids, regression_4_ids=reg_ids,
        validation_manifest_shas=val_shas, regression_manifest_shas=reg_shas,
        excluded_test_ids=[f"test_{i:02d}" for i in range(20)],
        eval_seed=cfg.eval_seed, steps=40, evaluator_signature=eval_sig,
        check_schedule=D5_PILOT_CHECK_SCHEDULE, max_consecutive_failures=1,
    )
    manifest = build_d5_pilot_manifest(
        base_manifest_sha256=base_sha, parent_lora_sha256=parent_file_sha,
        parent_lora_path=str(cfg.lora.init_from), parent_lora_tensor_digest=parent_digest,
        parent_commit_sha256=cfg.face_hand.parent_commit_sha256, parent_stage=cfg.face_hand.parent_stage,
        sft_baseline_sha256=sft_sha, train_pairs=REAL_5_ORDER,
        validation_sha256=sha256_json(val_ids), regression_sha256=sha256_json(reg_ids),
        test_sha256=sha256_json([f"test_{i:02d}" for i in range(20)]),
        reward_protocol=sig["signature_sha256"], judge_model=cfg.judge.model,
        cli_version="agy-1.5.30", cli_sha256=cli.AGY_SHA256,
        global_formula_sha256=sha256_json(dict(cfg.rl.global_weights)),
        config_signature=cfg.signature(), validation_gate_sha256=gate_lock["lock_sha256"],
        lineage_sha256="d" * 64, velocity_calibration_sha256=cal_doc["calibration_sha256"],
        root_seed=D5_PILOT_ROOT_SEED, eval_seed=cfg.eval_seed,
    )
    tasks_map = {pid: (_make_cond(pid, base_sha, canvas), canvas) for pid, _ in REAL_5_ORDER}

    def make_eval_fn(*, fail_step1_suite: str | None = None, drift_step5_sft: bool = False):
        def _eval(step: int, ckpt_meta: dict):
            arm_name = f"arm_d_u{step:02d}"

            def _suite(ids_list, mshas, suite_name):
                groups = []
                for gid in ids_list:
                    fair = {"initial_noise_sha256": sha256_json(["n", gid]),
                            "condition_sha256": sha256_json(["c", gid]),
                            "schedule": {"timesteps": list(range(40)), "sde_steps": []}}
                    base_m = {"identity_cosine": 0.72, "pose_oks": 0.88, "background": 0.45,
                              "hands_placement": 0.80, "hands_gesture": 0.58, "person_count": 1.0}
                    cand_m = dict(base_m)
                    if step == 1 and fail_step1_suite == suite_name:
                        cand_m["hands_placement"] = 0.70  # drop 0.10 > 0.03 / 0.04
                    sft_img_sha = sha256_json(["img", gid, "sft", "DRIFT" if (step == 5 and drift_step5_sft) else "OK"])
                    groups.append({
                        "group_id": gid,
                        "arms": {
                            "parent": {"fairness": fair, "metrics": base_m, "image": {"sha256": sha256_json(["img", gid, "parent"])}},
                            "sft": {"fairness": fair, "metrics": base_m, "image": {"sha256": sft_img_sha}},
                            arm_name: {"fairness": fair, "metrics": cand_m, "image": {"sha256": sha256_json(["img", gid, arm_name])}},
                        },
                    })
                return {
                    "seed": cfg.eval_seed, "steps": 40, "base_manifest_sha256": base_sha,
                    "evaluator": eval_sig, "manifests": [{"sha256": s} for s in mshas],
                    "policies": {
                        "parent": {"lora": {"sha256": parent_file_sha}},
                        "sft": {"lora": {"sha256": sft_sha}},
                        arm_name: {"lora": {"sha256": ckpt_meta["lora_file_sha256"]}},
                    },
                    "groups": groups,
                }
            return _suite(val_ids, val_shas, "validation_20"), _suite(reg_ids, reg_shas, "regression_4")
        return _eval

    return SimpleNamespace(
        cfg=cfg, sig=sig, base_sha=base_sha, parent_file_sha=parent_file_sha,
        parent_digest=parent_digest, sft_sha=sft_sha, canvas=canvas,
        cal_ids=cal_ids, cal_refs=cal_refs, cal_out=cal_out, cal_doc=cal_doc,
        vel_limits=tuple(cal_doc["limits_by_index"]),
        gate_lock=gate_lock, manifest=manifest, tasks_map=tasks_map,
        make_eval_fn=make_eval_fn,
    )


def test_d5_order_digest_and_scorer_signature_compatibility():
    assert training_order_digest(REAL_5_ORDER, root_seed=D5_PILOT_ROOT_SEED) == D5_PILOT_EXPECTED_ORDER_SHA
    seeds = d5_pilot_candidate_seeds(D5_PILOT_ROOT_SEED)
    assert len(seeds) == 5 and all(len(row) == 8 for row in seeds)
    flat = [s for row in seeds for s in row]
    assert len(flat) == 40 and flat[0] == 2027010100 and flat[-1] == 2027010139

    cfg_retry1 = replace(_d5_cfg(), judge=replace(_d5_cfg().judge, schema_retries=1))
    cfg_retry0 = _d5_cfg()
    cfg_no_repair = replace(
        cfg_retry0,
        judge=replace(cfg_retry0.judge, group_reward=replace(cfg_retry0.judge.group_reward, repair_scores=False)),
    )
    sig1 = scorer_signature(cfg_retry1, "joint", "agy-1.5.30", cli.AGY_SHA256)
    sig0 = scorer_signature(cfg_retry0, "joint", "agy-1.5.30", cli.AGY_SHA256)
    sig_nr = scorer_signature(cfg_no_repair, "joint", "agy-1.5.30", cli.AGY_SHA256)
    assert sig1["signature_sha256"] == sig0["signature_sha256"] == D5_PILOT_EXPECTED_SCORER_SHA
    assert sig_nr["signature_sha256"].startswith("29fb13ec")


def test_calibration_isolation_and_u1_rejection(tmp_path):
    fx = _make_d5_fixture(tmp_path)
    assert fx.cal_out["total_measurements"] == 40 * 32 == 1280
    assert fx.cal_out["external_calls"] == 0 and fx.cal_out["committed_updates"] == 0
    for pos in range(40):
        row = fx.cal_doc["by_position"][str(pos)]
        assert row["n"] == 32
        assert row["limit"] == max(row["p95"] * 3.0, row["max"] * 2.0, 1e-6)

    # Old updates=1 calibration MUST be rejected for D5 updates=5 recipe
    u1_cal = build_velocity_calibration(
        {int(k): v for k, v in fx.cal_out["raw_measurements_by_position"].items()},
        recipe=EditRecipe.pilot("joint", updates=1, prompts=1),
        lora_rank=32, base_manifest_sha256=fx.base_sha,
        parent_lora_file_sha256=fx.parent_file_sha, parent_lora_digest=fx.parent_digest,
        training_pair_ids=fx.cal_ids, bank_shas=[r["sha256"] for r in fx.cal_refs],
        scoring_sha256=fx.sig["signature_sha256"],
    )
    with pytest.raises(ValueError, match="Calibration recipe does not match"):
        load_and_verify_calibration(
            u1_cal, recipe=d5_pilot_recipe(), lora_rank=32, base_manifest_sha256=fx.base_sha,
            parent_lora_digest=fx.parent_digest, require_real=True,
            scoring_sha256=fx.sig["signature_sha256"], parent_lora_file_sha256=fx.parent_file_sha,
            allowed_train_ids=fx.cal_ids,
        )

    # verify_runtime_binding supports D5 manifest
    binding = verify_runtime_binding(
        fx.manifest, arm_id="D", loaded_base_sha=fx.base_sha,
        loaded_parent_file_sha=fx.parent_file_sha, loaded_parent_tensor_digest=fx.parent_digest,
        loaded_lora_rank=32, scoring_signature=fx.sig,
        calibration_sha256=fx.cal_doc["calibration_sha256"],
        old_policy_version=rollout_version(fx.base_sha, fx.parent_digest, 0),
    )
    assert binding["arm_id"] == "D"


def test_continuous_5step_vs_interrupted_at_2_bit_exact_and_no_bank_reuse(tmp_path):
    fx = _make_d5_fixture(tmp_path)

    def credit_loader(ref):
        return json.loads((Path(ref["path"]) / "credit.json").read_text(encoding="utf-8")).get("audit")

    def run_dir(bdir: Path, interrupt_at: int | None):
        torch.manual_seed(20270102)
        random.seed(20270102)
        np.random.seed(20270102)
        pipe = _make_pipe()
        tr = EditNFT(pipe, d5_pilot_recipe(), base_sha256=fx.base_sha,
                     reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
        seen_seeds = []

        def collect(pid, cond, cv, rows):
            seen_seeds.append([r.seed for r in rows])
            return _write_bank(
                bdir / "banks" / f"{pid}_{rows[0].seed}", pid, cond, rows,
                purpose="training", policy=rows[0].policy_version, sig=fx.sig, cfg=fx.cfg,
                n_tok=fx.canvas.token_count,
            ), 1234

        if interrupt_at is None:
            res = run_d5_pilot_loop(
                trainer=tr, cfg=fx.cfg, output_dir=bdir, manifest=fx.manifest,
                gate_lock=fx.gate_lock, tasks_by_pair=fx.tasks_map, signature=fx.sig,
                collect_fn=collect, eval_gate_fn=fx.make_eval_fn(), credit_audit_loader=credit_loader,
            )
            return tr, res, seen_seeds, torch.get_rng_state()

        run_d5_pilot_loop(
            trainer=tr, cfg=fx.cfg, output_dir=bdir, manifest=fx.manifest,
            gate_lock=fx.gate_lock, tasks_by_pair=fx.tasks_map, signature=fx.sig,
            collect_fn=collect, eval_gate_fn=fx.make_eval_fn(), credit_audit_loader=credit_loader,
            stop_after_step=interrupt_at,
        )
        # Re-seed with garbage before loading checkpoint to prove RNG is restored from checkpoint
        torch.manual_seed(999999)
        pipe2 = _make_pipe()
        tr2 = EditNFT(pipe2, d5_pilot_recipe(), base_sha256=fx.base_sha,
                      reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
        res2 = run_d5_pilot_loop(
            trainer=tr2, cfg=fx.cfg, output_dir=bdir, manifest=fx.manifest,
            gate_lock=fx.gate_lock, tasks_by_pair=fx.tasks_map, signature=fx.sig,
            collect_fn=collect, eval_gate_fn=fx.make_eval_fn(), credit_audit_loader=credit_loader,
        )
        return tr2, res2, seen_seeds, torch.get_rng_state()

    tr_c, res_c, seeds_c, rng_c = run_dir(tmp_path / "cont", interrupt_at=None)
    tr_r, res_r, seeds_r, rng_r = run_dir(tmp_path / "resumed", interrupt_at=2)

    assert seeds_c == seeds_r == d5_pilot_candidate_seeds(D5_PILOT_ROOT_SEED)
    assert lora_parameters_digest(tr_c.pipe.transformer) == lora_parameters_digest(tr_r.pipe.transformer)
    with torch.no_grad(), tr_c.state.old.use():
        old_c = lora_parameters_digest(tr_c.pipe.transformer)
    with torch.no_grad(), tr_r.state.old.use():
        old_r = lora_parameters_digest(tr_r.pipe.transformer)
    with torch.no_grad(), tr_c.state.reference.use():
        ref_c = lora_parameters_digest(tr_c.pipe.transformer)
    with torch.no_grad(), tr_r.state.reference.use():
        ref_r = lora_parameters_digest(tr_r.pipe.transformer)
    assert old_c == old_r
    assert ref_c == ref_r == fx.parent_digest

    adam_c = tr_c.optimizer.state_dict()["state"]
    adam_r = tr_r.optimizer.state_dict()["state"]
    assert set(adam_c) == set(adam_r)
    for k in adam_c:
        assert torch.equal(adam_c[k]["exp_avg"], adam_r[k]["exp_avg"])
        assert torch.equal(adam_c[k]["exp_avg_sq"], adam_r[k]["exp_avg_sq"])
        assert torch.equal(adam_c[k]["step"], adam_r[k]["step"])
    assert torch.equal(rng_c, rng_r)
    assert res_c["completed_updates"] == res_r["completed_updates"] == 5
    assert res_r["budget"]["visual_attempts"] == 5

    # Consumed bank cannot be reused for another update
    ledger = BatchResumeLedger(tmp_path / "cont" / "d5_pilot.sqlite", scope=fx.manifest["matrix_sha256"])
    used_bank_sha = next(iter(ledger.state["consumed_banks"]))
    assert ledger.is_bank_consumed(used_bank_sha)
    with pytest.raises(RuntimeError, match="Duplicate bank consumption"):
        ledger.record_update_commit(6, [used_bank_sha])


def test_four_fault_recovery_scenarios_and_ambiguous_pending_stop(tmp_path):
    fx = _make_d5_fixture(tmp_path)

    def make_collect(bdir: Path, counter: list[int]):
        def _collect(pid, cond, cv, rows):
            counter[0] += 1
            return _write_bank(
                bdir / "banks" / f"{pid}_{rows[0].seed}", pid, cond, rows,
                purpose="training", policy=rows[0].policy_version, sig=fx.sig, cfg=fx.cfg,
                n_tok=fx.canvas.token_count,
            ), 1000
        return _collect

    # Scenario 1: Scored bank returned, crashed before update -> resume reuses bank (0 extra visual calls!)
    d1 = tmp_path / "fault1_scored"
    calls1 = [0]
    tr1 = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                  reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    with pytest.raises(RuntimeError, match="after_score_step2"):
        run_d5_pilot_loop(
            trainer=tr1, cfg=fx.cfg, output_dir=d1, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d1, calls1),
            eval_gate_fn=fx.make_eval_fn(), inject_fault="after_score_step2",
        )
    assert calls1[0] == 2
    tr1b = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                   reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    res1 = run_d5_pilot_loop(
        trainer=tr1b, cfg=fx.cfg, output_dir=d1, manifest=fx.manifest, gate_lock=fx.gate_lock,
        tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d1, calls1),
        eval_gate_fn=fx.make_eval_fn(),
    )
    assert res1["completed_updates"] == 5 and calls1[0] == 5
    assert any(e["kind"] == "reused_prebilled_bank" and e["step"] == 2 for e in res1["recovered_events"])

    # Scenario 2: Weights written & checkpoint verified, crashed before ledger commit -> reconcile without re-updating
    d2 = tmp_path / "fault2_weights_written"
    calls2 = [0]
    tr2 = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                  reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    with pytest.raises(RuntimeError, match="after_checkpoint_before_ledger_commit_step2"):
        run_d5_pilot_loop(
            trainer=tr2, cfg=fx.cfg, output_dir=d2, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d2, calls2),
            eval_gate_fn=fx.make_eval_fn(), inject_fault="after_checkpoint_before_ledger_commit_step2",
        )
    assert calls2[0] == 2
    tr2b = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                   reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    res2 = run_d5_pilot_loop(
        trainer=tr2b, cfg=fx.cfg, output_dir=d2, manifest=fx.manifest, gate_lock=fx.gate_lock,
        tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d2, calls2),
        eval_gate_fn=fx.make_eval_fn(),
    )
    assert res2["completed_updates"] == 5 and calls2[0] == 5
    assert any(e["kind"] == "reconciled_written_checkpoint_to_ledger" and e["step"] == 2 for e in res2["recovered_events"])

    # Scenario 3: Ledger committed, checkpoint incomplete/corrupted -> MUST STOP with IncompleteCheckpointError
    d3 = tmp_path / "fault3_corrupt_ckpt"
    calls3 = [0]
    tr3 = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                  reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    with pytest.raises(RuntimeError, match="after_ledger_commit_corrupt_checkpoint_step2"):
        run_d5_pilot_loop(
            trainer=tr3, cfg=fx.cfg, output_dir=d3, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d3, calls3),
            eval_gate_fn=fx.make_eval_fn(), inject_fault="after_ledger_commit_corrupt_checkpoint_step2",
        )
    tr3b = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                   reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    with pytest.raises(IncompleteCheckpointError):
        run_d5_pilot_loop(
            trainer=tr3b, cfg=fx.cfg, output_dir=d3, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d3, calls3),
            eval_gate_fn=fx.make_eval_fn(),
        )
    assert calls3[0] == 2  # zero extra calls after abort

    # Scenario 4: Evaluation interrupted at step 1 -> resume runs ONLY validation without re-training step 1
    d4 = tmp_path / "fault4_eval_interrupted"
    calls4 = [0]
    tr4 = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                  reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    with pytest.raises(RuntimeError, match="before_eval_step1"):
        run_d5_pilot_loop(
            trainer=tr4, cfg=fx.cfg, output_dir=d4, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d4, calls4),
            eval_gate_fn=fx.make_eval_fn(), inject_fault="before_eval_step1",
        )
    assert calls4[0] == 1
    tr4b = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                   reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    res4 = run_d5_pilot_loop(
        trainer=tr4b, cfg=fx.cfg, output_dir=d4, manifest=fx.manifest, gate_lock=fx.gate_lock,
        tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d4, calls4),
        eval_gate_fn=fx.make_eval_fn(),
    )
    assert res4["completed_updates"] == 5 and calls4[0] == 5 and "1" in res4["validations"] and "5" in res4["validations"]

    # Scenario 5: Ambiguous pending_request -> MUST STOP immediately
    d5 = tmp_path / "fault5_pending"
    led5 = BatchResumeLedger(d5 / "d5_pilot.sqlite", scope=fx.manifest["matrix_sha256"])
    led5.state["pending_request"] = "U01:author4_pair_808_6426fda6"
    led5.save()
    tr5 = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                  reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    with pytest.raises(AmbiguousRecoveryError, match="Unknown external billing status"):
        run_d5_pilot_loop(
            trainer=tr5, cfg=fx.cfg, output_dir=d5, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=make_collect(d5, [0]),
            eval_gate_fn=fx.make_eval_fn(),
        )


def test_persistent_pre_request_budget_charges_failures_survives_restart_and_blocks_repairs(tmp_path):
    db = tmp_path / "budget.sqlite"
    b1 = PersistentRequestBudget(db, scope="d5_test", max_visual_calls=2, max_repair_calls=0, max_total_tokens=100_000)

    # Attempt 1 fails -> still consumes 1 visual request and is logged!
    r1 = b1.authorize_request(kind="visual", group_id="g1", attempt=1)
    b1.record_result(r1, status="failed", tokens=5000, error="agy_exit_code_3")
    assert b1.summary()["visual_attempts"] == 1 and b1.summary()["failed_attempts"] == 1

    # Numeric repair blocked BEFORE issuing request when max_repair_calls=0!
    with pytest.raises(RepairBudgetExhaustedError):
        b1.authorize_request(kind="numeric_patch", group_id="g1", attempt=1, repair_attempt=1)

    # Restart process -> cumulative count preserved!
    b2 = PersistentRequestBudget(db, scope="d5_test", max_visual_calls=2, max_repair_calls=0, max_total_tokens=100_000)
    assert b2.summary()["visual_attempts"] == 1 and b2.summary()["remaining_visual_calls"] == 1
    r2 = b2.authorize_request(kind="visual", group_id="g2", attempt=1)
    b2.record_result(r2, status="succeeded", tokens=9000)
    assert len(b2.summary()["attempts"]) == 2

    # Attempt 3 blocked BEFORE request!
    with pytest.raises(BudgetExhaustedError):
        b2.authorize_request(kind="visual", group_id="g3", attempt=1)

    # Verify GroupRewardJudge enforces pre-request budget BEFORE calling custom_executor or numeric_patch
    cfg = replace(_d5_cfg(), judge=replace(_d5_cfg().judge, cache_root=str(tmp_path / "jcache")))
    exec_calls = [0]

    def fake_exec(ws, prompt, evp, stp):
        exec_calls[0] += 1
        return [], 1, 0.1, ws.judge_workspace

    b_zero = PersistentRequestBudget(tmp_path / "bzero.sqlite", scope="z", max_visual_calls=1, max_repair_calls=0)
    req_used = b_zero.authorize_request(kind="visual", group_id="prev", attempt=1)
    b_zero.record_result(req_used, status="failed", tokens=100, error="prior_fail")

    judge = GroupRewardJudge(cfg.judge, custom_executor=fake_exec, request_budget=b_zero)
    # Direct repair check: blocked BEFORE runner.numeric_patch is ever invoked
    repair_called = [False]
    judge.runner = SimpleNamespace(numeric_patch=lambda issues: repair_called.__setitem__(0, True))
    with pytest.raises(RepairBudgetExhaustedError):
        judge._repair(SimpleNamespace(group_id="g1"), {}, ["sum!=100"], SimpleNamespace(session_sha256="s0"), 1, lambda *a, **k: None)
    assert repair_called[0] is False
    assert exec_calls[0] == 0


def test_step1_gate_failure_halts_immediately_and_baseline_drift_detected(tmp_path):
    fx = _make_d5_fixture(tmp_path)
    calls = [0]
    d_fail = tmp_path / "step1_fail"
    tr = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                 reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)

    def collect(pid, cond, cv, rows):
        calls[0] += 1
        return _write_bank(
            d_fail / "banks" / f"{pid}_{rows[0].seed}", pid, cond, rows,
            purpose="training", policy=rows[0].policy_version, sig=fx.sig, cfg=fx.cfg,
            n_tok=fx.canvas.token_count,
        ), 1000

    res = run_d5_pilot_loop(
        trainer=tr, cfg=fx.cfg, output_dir=d_fail, manifest=fx.manifest, gate_lock=fx.gate_lock,
        tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=collect,
        eval_gate_fn=fx.make_eval_fn(fail_step1_suite="regression_4"),
    )
    assert res["stopped_by_gate"] is True
    assert res["completed_updates"] == 1
    assert calls[0] == 1  # Never entered step 2!
    assert res["approved_checkpoint"] is None
    assert res["last_checkpoint"]["step"] == 1
    assert res["validations"]["1"]["passed"] is False

    # Baseline drift between Step 1 and Step 5 MUST raise BaselineDriftError
    d_drift = tmp_path / "step5_drift"
    tr2 = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                  reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    with pytest.raises(BaselineDriftError, match="Baseline image drift"):
        run_d5_pilot_loop(
            trainer=tr2, cfg=fx.cfg, output_dir=d_drift, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig,
            collect_fn=lambda pid, cond, cv, rows: (
                _write_bank(d_drift / "banks" / f"{pid}_{rows[0].seed}", pid, cond, rows,
                            purpose="training", policy=rows[0].policy_version, sig=fx.sig, cfg=fx.cfg,
                            n_tok=fx.canvas.token_count), 1000
            ),
            eval_gate_fn=fx.make_eval_fn(drift_step5_sft=True),
        )


def test_learning_signals_distinguish_texture_only_and_halt_on_zero_hand_gradient(tmp_path):
    fx = _make_d5_fixture(tmp_path)

    # 1) Normal step distinguishes topology_active vs texture_only_active per hand
    d_ok = tmp_path / "sig_ok"
    tr = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                 reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)
    res = run_d5_pilot_loop(
        trainer=tr, cfg=fx.cfg, output_dir=d_ok, manifest=fx.manifest, gate_lock=fx.gate_lock,
        tasks_by_pair=fx.tasks_map, signature=fx.sig,
        collect_fn=lambda pid, cond, cv, rows: (
            _write_bank(d_ok / "banks" / f"{pid}_{rows[0].seed}", pid, cond, rows,
                        purpose="training", policy=rows[0].policy_version, sig=fx.sig, cfg=fx.cfg,
                        n_tok=fx.canvas.token_count, hand_active=True, texture_only_slot="p1:left_hand"), 1000
        ),
        eval_gate_fn=fx.make_eval_fn(),
        credit_audit_loader=lambda ref: json.loads((Path(ref["path"]) / "credit.json").read_text(encoding="utf-8")).get("audit"),
        stop_after_step=1,
    )
    sig1 = res["step_reports"][0]["learning_signals"]
    assert sig1["has_effective_hand_gradient"] is True
    assert sig1["per_hand"]["p1:left_hand"]["texture_only_active"] is True
    assert sig1["per_hand"]["p1:left_hand"]["signal_regime"] == "texture_only_active"
    assert sig1["per_hand"]["p1:right_hand"]["topology_active"] is True
    assert sig1["per_hand"]["p1:right_hand"]["signal_regime"] == "topology_active"
    assert sig1["global"]["global_grad_norm"] >= 0.0

    # 2) Zero effective hand gradient MUST stop immediately and preserve scene without resampling
    d_zero = tmp_path / "sig_zero_hand"
    calls_zero = [0]
    tr_z = EditNFT(_make_pipe(), d5_pilot_recipe(), base_sha256=fx.base_sha,
                   reward_protocol=fx.sig["signature_sha256"], velocity_limits=fx.vel_limits)

    def collect_zero_hand(pid, cond, cv, rows):
        calls_zero[0] += 1
        return _write_bank(
            d_zero / "banks" / f"{pid}_{rows[0].seed}", pid, cond, rows,
            purpose="training", policy=rows[0].policy_version, sig=fx.sig, cfg=fx.cfg,
            n_tok=fx.canvas.token_count, hand_active=False,
        ), 1000

    with pytest.raises(NoEffectiveHandGradientError):
        run_d5_pilot_loop(
            trainer=tr_z, cfg=fx.cfg, output_dir=d_zero, manifest=fx.manifest, gate_lock=fx.gate_lock,
            tasks_by_pair=fx.tasks_map, signature=fx.sig, collect_fn=collect_zero_hand,
            eval_gate_fn=fx.make_eval_fn(),
            credit_audit_loader=lambda ref: json.loads((Path(ref["path"]) / "credit.json").read_text(encoding="utf-8")).get("audit"),
        )
    assert calls_zero[0] == 1  # Never resampled!
    assert (d_zero / "halted_no_hand_gradient_step_01.json").is_file()


def test_cli_d5_pilot_preflight_simulate_and_live_block(tmp_path):
    cfg = _d5_cfg()
    cfg_path = tmp_path / "d5_zero_retry.json"
    cfg_path.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    # Live mode without --preflight/--simulate MUST be rejected
    with pytest.raises(RuntimeError, match="Live D5 pilot training is disabled"):
        cli.main(["d5-pilot", "--config", str(cfg_path)])

    # Non-zero schema_retries config MUST be rejected by d5-pilot
    bad_cfg = replace(cfg, judge=replace(cfg.judge, schema_retries=1))
    bad_cfg_path = tmp_path / "d5_retry1.json"
    bad_cfg_path.write_text(json.dumps(bad_cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="zero visual retries"):
        cli.main(["d5-pilot", "--config", str(bad_cfg_path), "--preflight"])

    # Template preflight succeeds with 0 external calls and lists all 40 seeds
    assert cli.main(["d5-pilot", "--config", str(cfg_path), "--preflight"]) == 0

    # Offline simulation succeeds end-to-end with 0 real updates and bit-exact resume
    sim_dir = tmp_path / "sim_cli"
    assert cli.main(["d5-pilot", "--config", str(cfg_path), "--simulate", "--output", str(sim_dir)]) == 0
    assert (sim_dir / "continuous_5steps" / "d5_pilot_summary.json").is_file()
    assert (sim_dir / "interrupted_at_2_resumed" / "d5_pilot_summary.json").is_file()

    # calibrate-limits rejects conflicting --pilot-updates 5 with --arm
    with pytest.raises(ValueError, match="Cannot combine --arm with non-default --pilot-updates"):
        cli.main([
            "calibrate-limits", "--config", str(cfg_path), "--pool", str(tmp_path / "p.json"),
            "--bank-list", str(tmp_path / "b.json"), "--bank-list-sha256", "a" * 64,
            "--output", str(tmp_path / "cal.json"),
            "--pilot-updates", "5", "--arm", "D",
        ])
