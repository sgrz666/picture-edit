"""Comprehensive offline verification for Phase 1 Face-Hand Spatial DiffusionNFT / GRPO (P1-P5, P9)."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import RLConfigSpec, load_config, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.face_hand_credit import ARMS, allocate, fuse
from src.pose_control.qwen21_semantic_rl.face_hand_eval import (
    build_blind_review_packet,
    render_comparison_html,
    summarize_five_arm_eval,
)
from src.pose_control.qwen21_semantic_rl.face_hand_runner import (
    ARM_DIRS,
    UnifiedBudgetLedger,
    build_task_plan,
    evaluate_stop_gate,
    inspect_run_status,
    make_arm_config,
    prepare_run,
    run_five_arm_loop,
)
from src.pose_control.qwen21_semantic_rl import face_hand_train as fh_train
from src.pose_control.qwen21_semantic_rl.flow_sde import TokenReplay
from src.pose_control.qwen21_semantic_rl.nft_policy import PolicyState
from src.pose_control.qwen21_semantic_rl.rollout_bank import (
    digest as file_digest,
    rebuild_index,
    restore_batch,
    save_derived_reward,
    seal as seal_bank,
    verify as verify_bank,
    verify_derived_reward,
)
from src.pose_control.qwen21_semantic_rl.spatial_nft import spatial_nft_loss
from src.pose_control.qwen21_semantic_rl.spatial_rl import run_spatial_rl

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "人脸手部空间强化学习五组消融-20261220"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"exp_{name}", EXP / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------- P1: Data splits, independent test, Q4KM gates ----------------

def test_p1_splits_with_independent_test_zero_leak_and_no_pair1345():
    prep = _load_script("prepare")
    verified = []
    # 20 val + 20 test + 25 train near + 10 full + Pair 1345
    for i in range(60):
        pid = "author3_video_rl_vpair_1345_6a4b906b" if i == 25 else f"pair_{i:03d}"
        shot_kind = "full" if i >= 50 else "near"
        elig = [] if shot_kind == "full" else ["both", "interaction", "hand", "face"]
        verified.append({
            "id": pid, "note": f"note_{i:03d}", "notes": [f"note_{i:03d}"],
            "sha": [f"{i:03d}a" * 16, f"{i:03d}b" * 16],
            "shot": shot_kind, "category": elig[0] if elig else "full",
            "eligible": elig, "all_eligible": list(elig),
            "pair": {"source_frame_id": f"s{i}", "target_frame_id": f"t{i}"},
        })
    res = prep.build_splits_with_test(
        verified,
        validation_quota={"both": 2, "interaction": 2, "hand": 2, "face": 2},
        test_quota={"both": 2, "interaction": 2, "hand": 2, "face": 2},
        train_quota={"near": 12, "full": 6},
        blocked_notes={"note_000"},
        prior_train_notes={"note_001"},
    )
    assert res["ready"] is True
    assert len(res["validation"]) == 8 and len(res["test"]) == 8 and len(res["train"]) == 18
    val_notes = {r["note"] for r in res["validation"]}
    test_notes = {r["note"] for r in res["test"]}
    train_notes = {r["note"] for r in res["train"]}
    assert not (val_notes & test_notes)
    assert not (val_notes & train_notes)
    assert not (test_notes & train_notes)
    assert "note_000" not in (val_notes | test_notes | train_notes)
    assert "note_001" not in (val_notes | test_notes)
    assert "author3_video_rl_vpair_1345_6a4b906b" not in {r["id"] for r in res["test"]}


def test_p1_q4km_text_gates():
    prep = _load_script("prepare")
    good = (
        "The person on the left lifts their right forearm near shoulder height with index and middle fingers "
        "forming an open V gesture while the thumb holds the ring and pinky fingers tucked against the palm. "
        "Their left wrist stays relaxed beside the waist with all five fingers naturally curved inward. "
        "The person on the right bends their left elbow across the torso to rest an open palm lightly "
        "above the opposite shoulder while their right hand hangs downward with fingers softly extended."
    )
    assert prep.verify_q4km_text_gates(good) == []
    assert "non_english_chars" in prep.verify_q4km_text_gates(good + " 测试.")
    assert "gender_or_age_term" in prep.verify_q4km_text_gates(good + " The woman smiles.")
    assert "thinking_or_wordcount_leak" in prep.verify_q4km_text_gates(good + " (75 words).")
    assert "trailing_boilerplate" in prep.verify_q4km_text_gates(good + " Keep all other elements unchanged.")
    assert "not_single_paragraph" in prep.verify_q4km_text_gates(good + "\nSecond line.")


# ---------------- P2/Config: Face-hand config, legacy signature preservation, zero-arg CLI ----------------

def test_config_face_hand_yaml_arms_validation_and_legacy_rejection(tmp_path):
    legacy = load_config(ROOT / "configs" / "semantic_feedback_rl_group_reward.yaml")
    assert "face_hand" not in legacy.to_dict()
    base = load_config(ROOT / "configs" / "semantic_feedback_rl_face_hand.yaml")
    assert base.judge.group_reward.face_hand is True
    sigs = set()
    for arm in ARMS:
        limits = {"kl_by_step": {"5": 5e-7, "9": 6e-7, "14": 1e-6}} if arm == "A" else {"velocity_mse": 0.05}
        acfg = make_arm_config(base, arm, limits=limits)
        sigs.add(acfg.signature())
    assert len(sigs) == 5
    # Top-level rollout_group_size != 8 must NOT silently overwrite rl.group_size=8!
    bad = deepcopy(base)
    bad.rollout_group_size = 4
    with pytest.raises(ValueError, match="must both be 8"):
        bad.validate()
    # Arm E with nonzero preserve_weight must be rejected.
    bad_e = deepcopy(base)
    bad_e.face_hand.arm = "E"
    bad_e.face_hand.preserve_weight = 1e-4
    with pytest.raises(ValueError, match="Arm E"):
        bad_e.validate()
    # Old spatial-rl runner must still reject face_hand=True.
    with pytest.raises(ValueError, match="five-arm"):
        run_spatial_rl(base, manifests=[], group_ids=[], output=tmp_path / "out", device="cpu",
                       sdpose_python=Path("python"), updates=1)
    # Zero-arg run.py prints help and exits 0 cleanly.
    cli = _load_script("run")
    assert cli.main([]) == 0


# ---------------- P3: Rollout Bank integrity, derived rewards, crash index rebuild, tamper checks ----------------

def _write_fake_bank_group(root: Path, *, condition_sha="cond_sha", policy="policy_v0", seed=100,
                           sde=(5,), advantages=None, include_metrics_ok=True, hw=(64, 64)):
    root.mkdir(parents=True, exist_ok=True)
    if advantages is None:
        advantages = [[1.0, -0.5], [-1.0, 0.5]] * 4
    grid = torch.linspace(1.0, 0.0, 41)
    sched = {"sigmas": grid.tolist(), "timesteps": (grid[:-1] * 1000).tolist(), "sde_steps": list(sde)}
    mapping = {}
    for i in range(8):
        cdir = root / f"{i:04d}"
        cdir.mkdir()
        (cdir / "image.png").write_bytes(f"img-{i}".encode())
        torch.save({"token_masks": torch.eye(4)[:2]}, cdir / "masks.pt")
        replay_list = [
            {
                "state": torch.zeros(1, 4, 2),
                "action": torch.zeros(1, 4, 2),
                "old_log_prob_tokens": torch.zeros(1, 4),
                "step_index": s,
                "timestep": float(grid[s] * 1000.0),
                "sigma": float(grid[s]),
                "next_sigma": float(grid[s + 1]),
                "condition_sha256": condition_sha,
                "policy_version": policy,
                "noise_level": 0.7,
            }
            for s in sde
        ]
        torch.save({"final_latent": torch.randn(1, 4, 2), "replay": replay_list}, cdir / "trajectory.pt")
        tr_sha = file_digest(cdir / "trajectory.pt")
        (cdir / "rollout.json").write_text(json.dumps({
            "seed": seed + i, "initial_noise_sha256": f"noise_{i}", "policy_version": policy,
            "noise_level": 0.7, "schedule": sched,
            "condition": {"condition_sha256": condition_sha},
            "trajectory": {"sha256": tr_sha},
        }), encoding="utf-8")
        mapping[f"C{i+1:02d}"] = {"candidate_id": f"C{i+1:02d}", "true_index": i, "candidate_dir": f"{i:04d}"}
    (root / "private").mkdir()
    (root / "private/candidate_mapping.json").write_text(json.dumps({"mapping": mapping}), encoding="utf-8")
    (root / "judge_results").mkdir()
    (root / "judge_results/response_validated.json").write_text("{}", encoding="utf-8")
    (root / "judge_results/metrics.json").write_text(json.dumps({
        "status": "ok" if include_metrics_ok else "invalid",
        "required_files_read_count": 20 if include_metrics_ok else 19,
        "required_files_expected_count": 20,
    }), encoding="utf-8")
    (root / "judge_workspace").mkdir()
    (root / "judge_workspace/face_roi_board.png").write_bytes(b"faceboard")
    (root / "judge_workspace/hand_roi_board.png").write_bytes(b"handboard")
    masks = torch.eye(4)[:2][None].repeat(8, 1, 1)
    torch.save({
        "masks": masks,
        "severe_regions": torch.zeros(8, 2, dtype=torch.bool),
        "severe_tokens": torch.zeros(8, 4, dtype=torch.bool),
    }, root / "credit.pt")
    torch.save({"advantage": torch.tensor(advantages)}, root / "advantage.pt")
    (root / "credit.json").write_text(json.dumps({
        "condition_sha256": condition_sha, "policy_version": policy, "steps": 40, "hw": list(hw),
        "region_ids": ["p1:face", "p1:left_hand"], "advantage": advantages,
        "anatomy": {"ordered_ids": [f"C{i+1:02d}" for i in range(8)], "failures": {}},
        "group_reward": {"protocol": "group-face-hand-v1"},
    }), encoding="utf-8")


def test_p3_bank_roundtrip_derived_reward_crash_index_and_tamper(tmp_path):
    bank_root = tmp_path / "bank"
    gdir = bank_root / "shared" / "g1"
    _write_fake_bank_group(gdir)
    binding = {"policy": "policy_v0", "seed": 100, "sde": [5], "protocol": "group-face-hand-v1", "hw": [64, 64]}
    rec = seal_bank(gdir, binding, status="eligible")
    cond = SimpleNamespace(
        prompt_embeds=torch.zeros(1), reference_latents=torch.zeros(1),
        condition_sha256="cond_sha", verify_identity=lambda: None, verify_frozen=lambda: None,
    )
    batch = restore_batch(gdir, rec["sha256"], cond, binding)
    assert len(batch.rollouts) == 8 and batch.region_ids == ("p1:face", "p1:left_hand")

    # Derived reward stored OUTSIDE sealed raw dir does not break verify_bank!
    derived = save_derived_reward(bank_root / "derived" / "d1", bank_sha=rec["sha256"],
                                  reward_signature="rsig1", payload={"ok": True})
    verify_derived_reward(bank_root / "derived" / "d1", derived["sha256"],
                          bank_sha=rec["sha256"], reward_signature="rsig1")
    assert verify_bank(gdir, rec["sha256"])["status"] == "eligible"

    # Simulate uncommitted partial dir after crash + rebuild_index ignores partial dir!
    partial = bank_root / "shared" / "g2_crashed"
    partial.mkdir(parents=True)
    (partial / "partial.tmp").write_bytes(b"incomplete")
    idx_rows = rebuild_index(bank_root, bank_root / "index.jsonl")
    assert len(idx_rows) == 1 and idx_rows[0]["sha256"] == rec["sha256"]

    # Wrong policy / wrong canvas binding must fail restore!
    with pytest.raises(ValueError, match="signature changed"):
        restore_batch(gdir, rec["sha256"], cond, {**binding, "policy": "stale_policy"})
    # Tampering one candidate image must fail verification!
    (gdir / "0003/image.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA mismatch"):
        verify_bank(gdir, rec["sha256"])


# ---------------- P4: Cosine units, padding-before-validity, interaction-only, GRPO, NFT, PolicyState ----------------

def test_p4_cosine_std_floor_unit_padding_and_interaction_policy():
    # Raw cosine std=0.06 -> mapped std=0.03 > 0.025 (active when Gemini active)
    # Raw cosine std=0.04 -> mapped std=0.02 <= 0.025 (gated out!)
    gem = torch.tensor([0.2, 0.8] * 4)
    cos_pass = torch.tensor([0.50, 0.56] * 4)  # std = 0.03 > 0.025
    cos_fail = torch.tensor([0.50, 0.54] * 4)  # std = 0.02 <= 0.025
    _, st_pass = fuse({"identity": gem, "structure": gem, "detail": gem, "cosine": cos_pass}, "face", cosine_raw_floor=0.05)
    _, st_fail = fuse({"identity": gem, "structure": gem, "detail": gem, "cosine": cos_fail}, "face", cosine_raw_floor=0.05)
    assert st_pass["per_channel"]["cosine"]["active"] is True
    assert st_fail["per_channel"]["cosine"]["active"] is False
    assert st_pass["cosine_unit"] == "mapped_0_1" and st_pass["cosine_mapped_std_floor"] == pytest.approx(0.025)

    # Padding tokens stripped BEFORE validity: slot whose mask only sits on padding gets 0 weight!
    ids = ["p1:face", "p1:left_hand", "p1_p2:interaction"]
    masks = torch.tensor([[[1., 0., 0., 0.], [0., 0., 0., 1.], [0., 1., 0., 0.]]])
    adv = torch.tensor([[1.0, 1.0, 1.0]])
    valid = torch.tensor([[1., 1., 1., 0.]])  # token 3 is padding -> p1:left_hand has 0 valid mass!
    sup, w = allocate(ids, masks, adv, "D", valid=valid, allow_interaction_only=False)
    assert w[0, 1] == 0.0 and w[0, 2] == 0.0 and w[0, 0] == pytest.approx(1.0)
    assert not sup[0, 1].any() and not sup[0, 2].any()
    # With allow_interaction_only=True, interaction takes the hand budget cleanly.
    _, w_allow = allocate(ids, masks, adv, "D", valid=valid, allow_interaction_only=True)
    assert w_allow[0, 0] == pytest.approx(0.5) and w_allow[0, 2] == pytest.approx(0.5)


def test_p4_nft_edge_cases_and_policy_state_named_binding():
    # All-padding valid mask rejected.
    z = torch.zeros(1, 4, 2)
    with pytest.raises(ValueError, match="all padding"):
        spatial_nft_loss(z, z, z, z, z, 0.5, torch.ones(1, 1, 4), torch.ones(1, 1),
                         torch.ones(1, 1), torch.zeros(1, 4))
    # Named PolicyState rejects swapped names on load.
    p1, p2 = torch.nn.Parameter(torch.tensor([1.0])), torch.nn.Parameter(torch.tensor([2.0]))
    ps = PolicyState([p1, p2], names=["a", "b"])
    sd = ps.state_dict()
    assert sd["names"] == ["a", "b"]
    ps2 = PolicyState([p1, p2], names=["b", "a"])
    with pytest.raises(ValueError, match="names or order"):
        ps2.load_state_dict(sd)
    # Exception during audit must still restore weights and AdamW state!
    opt = torch.optim.AdamW([p1, p2], lr=0.1)
    (p1 + p2).sum().backward()
    with pytest.raises(RuntimeError, match="boom"):
        ps.propose(opt, lambda: (_ for _ in ()).throw(RuntimeError("boom")), decay=0.1)
    assert p1.item() == 1.0 and p2.item() == 2.0 and not opt.state and ps.updates == 0


def test_p4_arm_d_vs_e_preservation_gradient_and_arm_a_grpo_update(monkeypatch):
    from src.pose_control.qwen21_semantic_rl.sampler import Rollout
    from src.pose_control.qwen21_semantic_rl.spatial_rl import SpatialBatch

    torch.manual_seed(7)
    cond = SimpleNamespace(prompt_embeds=torch.zeros(1), reference_latents=torch.zeros(1),
                           condition_sha256="c", verify_frozen=lambda: None)
    grid = torch.linspace(1.0, 0.0, 41)
    sched = {"sigmas": grid.tolist(), "timesteps": (grid[:-1] * 1000).tolist(), "sde_steps": [5]}

    # Arm D vs Arm E preservation gradient on step 2
    for arm, expect_ref in (("D", True), ("E", False)):
        torch.manual_seed(123)
        model = torch.nn.Linear(2, 2, bias=False)
        state = PolicyState(model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        monkeypatch.setattr(fh_train, "predict_velocity", lambda m, c, x, t: m(x))
        rows = [Rollout(i, "n", torch.randn(1, 4, 2), (), (), "c", "p", 0.7, sched) for i in range(8)]
        batch = SpatialBatch(cond, rows, torch.eye(4)[:2][None].repeat(8, 1, 1),
                             torch.tensor([[1.0, -0.5], [-1.0, 0.5]] * 4), region_ids=("p1:face", "p1:left_hand"))
        r1 = fh_train.update(model, opt, state, batch, valid=torch.ones(4), arm=arm, seed=10,
                             rl=RLConfigSpec(), limits={"velocity_mse": 1.0}, preserve=1e-2)
        r2 = fh_train.update(model, opt, state, batch, valid=torch.ones(4), arm=arm, seed=20,
                             rl=RLConfigSpec(), limits={"velocity_mse": 1.0}, preserve=1e-2)
        assert r1["accepted"] and r2["accepted"]
        ref_norm = r2["gradients"]["norms"].get("reference", 0.0)
        assert (ref_norm > 0) == expect_ref

    # Arm A Spatial GRPO update + rollback check
    torch.manual_seed(99)
    model_a = torch.nn.Linear(2, 2, bias=False)
    state_a = PolicyState(model_a.parameters())
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-2)

    def fake_replay(m, c, row, pv, noise_level=0.7):
        mean = m(row.state)
        var = 0.25
        logp = -0.5 * ((row.action - mean).square().mean(-1)) / var
        return logp, mean, var

    monkeypatch.setattr(fh_train, "replay_transition", fake_replay)
    rows_a = []
    for i in range(8):
        lat = torch.randn(1, 4, 2)
        nxt = lat + 0.1 * torch.randn(1, 4, 2)
        with torch.no_grad():
            old_lp, _, _ = fake_replay(model_a, cond, SimpleNamespace(state=lat, action=nxt), "p")
        tr = TokenReplay(state=lat, action=nxt, old_log_prob_tokens=old_lp, step_index=5,
                         timestep=875.0, sigma=0.875, next_sigma=0.85, condition_sha256="c",
                         policy_version="p", noise_level=0.7)
        rows_a.append(Rollout(i, "n", lat, (tr,), (), "c", "p", 0.7, sched))
    batch_a = SpatialBatch(cond, rows_a, torch.eye(4)[:2][None].repeat(8, 1, 1),
                           torch.tensor([[1.0, -0.5], [-1.0, 0.5]] * 4), region_ids=("p1:face", "p1:left_hand"))
    res_a = fh_train.update(model_a, opt_a, state_a, batch_a, valid=torch.ones(4), arm="A", seed=5,
                            rl=RLConfigSpec(), limits={"kl_by_step": {"5": 1.0}})
    assert res_a["accepted"] and state_a.updates == 1
    assert torch.allclose(state_a.old.weights[0], model_a.weight.detach().cpu())  # GRPO decay=0 -> Old==Current!


# ---------------- P5: Full offline 5-arm integration, U01 shared barrier, 5+5 exact resume ----------------

def _make_offline_pool(tmp_path: Path) -> Path:
    pool = {
        "ready": True, "missing": {}, "regression": ["reg_01"],
        "validation": [{"id": f"val_{i}", "note": f"vn_{i}", "shot": "near", "stratum": "face"} for i in range(2)],
        "test": [{"id": f"test_{i}", "note": f"tn_{i}", "shot": "near", "stratum": "face"} for i in range(2)],
        "train": (
            [{"id": f"near_{i:02d}", "note": f"nn_{i}", "shot": "near", "near_purpose": "both",
              "manifest": f"/fake/near_{i:02d}/manifest.json", "manifest_sha": "a" * 64} for i in range(20)]
            + [{"id": f"full_{i:02d}", "note": f"fn_{i}", "shot": "full", "near_purpose": "full",
                "manifest": f"/fake/full_{i:02d}/manifest.json", "manifest_sha": "b" * 64} for i in range(10)]
        ),
    }
    p = tmp_path / "pool.json"
    p.write_text(json.dumps(pool), encoding="utf-8")
    return p


def test_p5_five_arm_shared_u01_and_5plus5_exact_resume(tmp_path, monkeypatch):
    base = load_config(ROOT / "configs" / "semantic_feedback_rl_face_hand.yaml")
    pool_path = _make_offline_pool(tmp_path)
    limits_by_arm = {
        "A": {"kl_by_step": {"5": 10.0, "9": 10.0, "14": 10.0}},
        "B": {"velocity_mse": 10.0}, "C": {"velocity_mse": 10.0},
        "D": {"velocity_mse": 10.0}, "E": {"velocity_mse": 10.0},
    }
    monkeypatch.setattr(fh_train, "predict_velocity", lambda m, c, x, t: m(x))

    def fake_replay(m, c, row, pv, noise_level=0.7):
        mean = m(row.state)
        var = 0.25
        logp = -0.5 * ((row.action - mean).square().mean(-1)) / var
        return logp, mean, var

    monkeypatch.setattr(fh_train, "replay_transition", fake_replay)

    def make_callbacks(init_w: torch.Tensor):
        collect_calls = []

        def build_rt(arm, cfg):
            model = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                model.weight.copy_(init_w)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
            pstate = PolicyState(model.parameters(), names=["weight"])
            return model, opt, pstate, lambda m, step: f"pv-{arm}-{step}"

        def encode_fn(model, task):
            cond = SimpleNamespace(
                prompt_embeds=torch.zeros(1), reference_latents=torch.zeros(1),
                condition_sha256=f"c_{task['id']}", verify_identity=lambda: None, verify_frozen=lambda: None,
            )
            return cond, torch.ones(4)

        def collect_fn(*, owner, arm, cfg, model, state, task, seed, sde_step, policy_version, out_dir,
                       effective_update, attempt):
            collect_calls.append((owner, effective_update, attempt, task["id"]))
            gen = torch.Generator(device="cpu").manual_seed(seed)
            out_dir.mkdir(parents=True, exist_ok=True)
            grid = torch.linspace(1.0, 0.0, 41)
            sched = {"sigmas": grid.tolist(), "timesteps": (grid[:-1] * 1000).tolist(), "sde_steps": [sde_step]}
            cond_sha = f"c_{task['id']}"
            mapping = {}
            for i in range(8):
                cdir = out_dir / f"{i:04d}"
                cdir.mkdir()
                (cdir / "image.png").write_bytes(f"img-{seed}-{i}".encode())
                torch.save({"token_masks": torch.eye(4)[:2]}, cdir / "masks.pt")
                lat = torch.randn(1, 4, 2, generator=gen)
                nxt = lat + 0.05 * torch.randn(1, 4, 2, generator=gen)
                with torch.no_grad():
                    old_lp, _, _ = fake_replay(model, None, SimpleNamespace(state=lat, action=nxt), policy_version)
                tr_payload = {
                    "final_latent": lat,
                    "replay": [{
                        "state": lat, "action": nxt, "old_log_prob_tokens": old_lp,
                        "step_index": sde_step, "timestep": float(grid[sde_step] * 1000.0),
                        "sigma": float(grid[sde_step]), "next_sigma": float(grid[sde_step + 1]),
                        "condition_sha256": cond_sha, "policy_version": policy_version, "noise_level": 0.7,
                    }],
                }
                torch.save(tr_payload, cdir / "trajectory.pt")
                (cdir / "rollout.json").write_text(json.dumps({
                    "seed": seed + i, "initial_noise_sha256": f"n_{seed}_{i}",
                    "policy_version": policy_version, "noise_level": 0.7, "schedule": sched,
                    "condition": {"condition_sha256": cond_sha},
                    "trajectory": {"sha256": file_digest(cdir / "trajectory.pt")},
                }), encoding="utf-8")
                mapping[f"C{i+1:02d}"] = {"candidate_id": f"C{i+1:02d}", "true_index": i, "candidate_dir": f"{i:04d}"}
            (out_dir / "private").mkdir()
            (out_dir / "private/candidate_mapping.json").write_text(json.dumps({"mapping": mapping}), encoding="utf-8")
            (out_dir / "judge_results").mkdir()
            (out_dir / "judge_results/response_validated.json").write_text("{}", encoding="utf-8")
            (out_dir / "judge_results/metrics.json").write_text(json.dumps({
                "status": "ok", "required_files_read_count": 20, "required_files_expected_count": 20,
            }), encoding="utf-8")
            (out_dir / "judge_workspace").mkdir()
            (out_dir / "judge_workspace/face_roi_board.png").write_bytes(b"f")
            (out_dir / "judge_workspace/hand_roi_board.png").write_bytes(b"h")
            adv = [[1.0, -0.5], [-1.0, 0.5]] * 4
            torch.save({
                "masks": torch.eye(4)[:2][None].repeat(8, 1, 1),
                "severe_regions": torch.zeros(8, 2, dtype=torch.bool),
                "severe_tokens": torch.zeros(8, 4, dtype=torch.bool),
            }, out_dir / "credit.pt")
            torch.save({"advantage": torch.tensor(adv)}, out_dir / "advantage.pt")
            (out_dir / "credit.json").write_text(json.dumps({
                "condition_sha256": cond_sha, "policy_version": policy_version, "steps": 40, "hw": [64, 64],
                "region_ids": ["p1:face", "p1:left_hand"], "advantage": adv,
                "anatomy": {"ordered_ids": [f"C{i+1:02d}" for i in range(8)], "failures": {}},
                "group_reward": {"protocol": "group-face-hand-v1"},
            }), encoding="utf-8")
            binding = {"policy": policy_version, "seed": seed, "sde": [sde_step],
                       "protocol": "group-face-hand-v1", "hw": [64, 64]}
            return out_dir, binding, {"status": "ok", "tokens": 1000, "cost_cny": 0.1, "cache_hit": False}

        return build_rt, encode_fn, collect_fn, collect_calls

    init_w = torch.tensor([[0.5, -0.2], [0.3, 0.4]])
    # 1. Full 5-arm run to U02 verifying shared U01 is collected ONCE and consumed by all 5 arms!
    run_all = tmp_path / "run_5arms"
    prepare_run(run_all, base, pool_path, limits_by_arm=limits_by_arm, code_sha="0" * 64, allow_small_pool=True)
    arm_cfgs = {a: make_arm_config(base, a, limits=limits_by_arm[a]) for a in ARMS}
    build_rt, encode_fn, collect_fn, calls = make_callbacks(init_w)
    res = run_five_arm_loop(
        run_all, arm_cfgs=arm_cfgs, max_updates=2, build_runtime=build_rt,
        collect_and_judge=collect_fn, encode_condition_fn=encode_fn,
    )
    assert res["status"] == "completed"
    # Shared U01 called ONCE + 5 arms U02 = 6 total collect calls!
    assert len(calls) == 6 and calls[0][0] == "shared"
    shared_shas = {res["arms"][a]["consumed_banks"][0] for a in ARMS}
    assert len(shared_shas) == 1  # Every arm consumed the EXACT same U01 bank SHA!
    status = inspect_run_status(run_all)
    assert status["budget"]["total_calls"] == 6 and status["bank_committed_objects"] == 6

    # 2. Continuous 10-step vs 5+5 crash-resume exact tensor equivalence on Arm D!
    run_cont = tmp_path / "run_cont"
    run_split = tmp_path / "run_split"
    prepare_run(run_cont, base, pool_path, limits_by_arm=limits_by_arm, code_sha="0" * 64, allow_small_pool=True)
    prepare_run(run_split, base, pool_path, limits_by_arm=limits_by_arm, code_sha="0" * 64, allow_small_pool=True)
    eval_calls = []

    def val_gate(arm, u, ckpt):
        eval_calls.append((arm, u))
        return {"passed": True, "failures": []}

    b1, e1, c1, _ = make_callbacks(init_w)
    r_cont = run_five_arm_loop(run_cont, arm_cfgs=arm_cfgs, arms=("D",), max_updates=10,
                               build_runtime=b1, collect_and_judge=c1, encode_condition_fn=e1,
                               run_validation_gate=val_gate)
    b2, e2, c2, _ = make_callbacks(init_w)
    r_p1 = run_five_arm_loop(run_split, arm_cfgs=arm_cfgs, arms=("D",), max_updates=5,
                             build_runtime=b2, collect_and_judge=c2, encode_condition_fn=e2,
                             run_validation_gate=val_gate)
    assert r_p1["arms"]["D"]["effective_update"] == 5 and "U05" in r_p1["arms"]["D"]["eval_done"]
    b3, e3, c3, _ = make_callbacks(init_w)
    r_p2 = run_five_arm_loop(run_split, arm_cfgs=arm_cfgs, arms=("D",), max_updates=10,
                             build_runtime=b3, collect_and_judge=c3, encode_condition_fn=e3,
                             run_validation_gate=val_gate)
    assert r_cont["arms"]["D"]["effective_update"] == 10 and r_p2["arms"]["D"]["effective_update"] == 10
    s_cont = torch.load(Path(r_cont["arms"]["D"]["last_checkpoint"]) / "state.pt", map_location="cpu", weights_only=False)
    s_split = torch.load(Path(r_p2["arms"]["D"]["last_checkpoint"]) / "state.pt", map_location="cpu", weights_only=False)
    torch.testing.assert_close(s_cont["model"]["weight"], s_split["model"]["weight"], rtol=0, atol=0)
    torch.testing.assert_close(s_cont["policy_state"]["old"][0], s_split["policy_state"]["old"][0], rtol=0, atol=0)
    torch.testing.assert_close(s_cont["reference"][0], s_split["reference"][0], rtol=0, atol=0)


# ---------------- P9: Evaluation summary, stop gate, blind packet, HTML viewer ----------------

def test_p9_eval_summary_stop_gate_blind_and_html(tmp_path):
    groups = []
    for i in range(4):
        groups.append({
            "group_id": f"g{i}", "note": f"note_{i % 2}", "stratum": "both",
            "source": {"path": f"g{i}/src.png"}, "pose": {"path": f"g{i}/pose.png"},
            "arms": {
                "parent": {"image": {"path": f"g{i}/parent.png", "sha256": "0" * 64},
                           "metrics": {"identity_cosine": 0.40, "hands_gesture": 0.50, "pose_oks": 0.90,
                                       "background": 0.60, "person_count": 1.0, "identity_eligible": 2, "identity_missing": 0}},
                "A": {"image": {"path": f"g{i}/A.png", "sha256": "1" * 64},
                      "metrics": {"identity_cosine": 0.41, "hands_gesture": 0.51, "pose_oks": 0.90,
                                  "background": 0.60, "person_count": 1.0, "identity_eligible": 2, "identity_missing": 0}},
                "D": {"image": {"path": f"g{i}/D.png", "sha256": "2" * 64},
                      "metrics": {"identity_cosine": 0.46, "hands_gesture": 0.56, "pose_oks": 0.91,
                                  "background": 0.61, "person_count": 1.0, "identity_eligible": 2, "identity_missing": 0}},
                "E": {"image": {"path": f"g{i}/E.png", "sha256": "3" * 64},
                      "metrics": {"identity_cosine": 0.35, "hands_gesture": 0.55, "pose_oks": 0.85,
                                  "background": 0.55, "person_count": 1.0, "identity_eligible": 2, "identity_missing": 0}},
            },
        })
    summary = summarize_five_arm_eval(groups, arms=("parent", "A", "D", "E"), synthetic=True)
    assert summary["paired_comparisons"]["D_minus_parent"]["metrics"]["identity_cosine"]["mean_diff"] == pytest.approx(0.06)
    assert summary["paired_comparisons"]["A_minus_D"]["metrics"]["identity_cosine"]["mean_diff"] == pytest.approx(-0.05)
    assert summary["paired_comparisons"]["D_minus_E"]["metrics"]["background"]["mean_diff"] == pytest.approx(0.06)
    # Stop gate: D passes, E fails (>0.03 drop on identity, pose, background)
    gate_d = evaluate_stop_gate({
        "D": summary["arm_summary"]["D"], "parent": summary["arm_summary"]["parent"],
        "D_minus_parent": {k: {"mean": v["mean_diff"], "measured_groups": v["n_groups"]}
                           for k, v in summary["paired_comparisons"]["D_minus_parent"]["metrics"].items()},
    }, arm="D")
    gate_e = evaluate_stop_gate({
        "E": summary["arm_summary"]["E"], "parent": summary["arm_summary"]["parent"],
        "E_minus_parent": {k: {"mean": v["mean_diff"], "measured_groups": v["n_groups"]}
                           for k, v in summary["paired_comparisons"]["E_minus_parent"]["metrics"].items()},
    }, arm="E")
    assert gate_d["passed"] is True
    assert gate_e["passed"] is False and len(gate_e["failures"]) == 3

    pub, priv = build_blind_review_packet(groups, arms=("parent", "A", "D", "E"))
    assert len(pub["items"]) == 4 and len(priv["mapping"]) == 4
    html_path = render_comparison_html(
        tmp_path / "report.html", title="Synthetic Check",
        milestones={"U05": {"summary": summary, "groups": groups}, "U10": {"summary": {}, "groups": []}},
        synthetic=True,
    )
    txt = html_path.read_text("utf-8")
    assert "SYNTHETIC" in txt and "UNEXECUTED" in txt


def test_gradient_audit_derive_group_matches_direct_autograd():
    from src.pose_control.qwen21_semantic_rl.gradient_audit import GradientAudit

    w = torch.nn.Parameter(torch.tensor([[1.2, -0.5], [0.3, 0.8]]))
    x1 = torch.tensor([[0.4, 0.7]])
    x2 = torch.tensor([[-0.2, 0.9]])
    l1 = (x1 @ w).square().sum()
    l2 = (x2 @ w).square().sum()

    a_derived = GradientAudit([w])
    a_derived.add("p1:face", l1)
    a_derived.add("p2:face", l2)
    a_derived.add_zero("p1:left_hand")
    a_derived.derive_group("group/face", ["p1:face", "p2:face"])
    a_derived.derive_group("group/left_hand", ["p1:left_hand"])
    r_derived = a_derived.report()

    a_direct = GradientAudit([w])
    a_direct.add("p1:face", l1)
    a_direct.add("p2:face", l2)
    a_direct.add("group/face", l1 + l2)
    r_direct = a_direct.report()

    assert r_derived["norms"]["group/face"] == pytest.approx(r_direct["norms"]["group/face"], rel=1e-6)
    assert r_derived["norms"]["p1:left_hand"] == 0.0
    assert r_derived["norms"]["group/left_hand"] == 0.0
    assert r_derived["cosines"]["p1:face vs group/face"] == pytest.approx(
        r_direct["cosines"]["p1:face vs group/face"], rel=1e-6
    )


def test_nft_velocity_mse_by_step_config_and_enforcement(monkeypatch):
    base = load_config(ROOT / "configs" / "semantic_feedback_rl_face_hand.yaml")
    by_step = {str(i): 0.05 for i in range(1, 40)}
    cfg_d = make_arm_config(base, "D", limits={"velocity_mse": 0.1, "velocity_mse_by_step": by_step})
    cfg_d.validate()

    with pytest.raises(ValueError, match="velocity_mse_by_step"):
        make_arm_config(base, "D", limits={"velocity_mse": 0.1, "velocity_mse_by_step": {"1": -1.0}})

    model = torch.nn.Linear(2, 2, bias=False)
    state = PolicyState(model.parameters(), names=["weight"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    monkeypatch.setattr(fh_train, "predict_velocity", lambda m, c, x, t: m(x))
    from tests.test_face_hand_phase1 import example_batch

    batch = example_batch()
    # Tight step-specific limit on every interior step must reject even when global velocity_mse is loose.
    tight = {str(i): 1e-12 for i in range(1, 40)}
    out = fh_train.update(
        model, opt, state, batch, valid=torch.ones(4), arm="D", seed=45, rl=cfg_d.rl,
        limits={"velocity_mse": 10.0, "velocity_mse_by_step": tight}, beta=1.0, clip=1.0, preserve=1e-4,
    )
    assert not out["accepted"] and out["rejected_by"] == ["velocity_mse"]
    assert all("t_index" in c for c in out["checks"])
