"""Offline CPU audit of the five committed groups, without a model or judge client."""
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from src.pose_control.qwen21_semantic_rl.advantage import global_advantages
from src.pose_control.qwen21_semantic_rl.anatomy_gate import count_guard, diagnosis, gate_batch
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.group_reward.reward_adapter import resolve_candidate_mapping
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss


def read(path):
    return json.loads(path.read_bytes())


def gradients(batch, tensors, cfg, step, diagnostics=None):
    # At the rollout policy log(p_new) - log(p_old) = 0. KL is independent.
    x = torch.zeros_like(tensors["masks"][:, 0], dtype=torch.float32, requires_grad=True)
    local, whole = spatial_policy_loss(
        x, x.detach(), tensors["masks"], batch.advantages, batch.global_advantage,
        cfg=cfg.rl, update_index=step - 1, region_ids=batch.region_ids, diagnostics=diagnostics,
        severe_regions=tensors["severe_regions"], severe_tokens=tensors["severe_tokens"])
    grad, = torch.autograd.grad(cfg.rl.lambda_region * local + cfg.rl.lambda_global * whole, x)
    if not torch.isfinite(grad).all():
        raise ValueError("Non-finite policy gradient")
    return grad


def replay(checkpoint, step, expected):
    marker = read(checkpoint / ".commit.json")
    assert marker["step"] == step and marker["commit_sha256"] == expected
    phase = checkpoint.parent
    index = marker["extra"]["next_batch_index"] - 1
    path, = (phase / f"batch-{index:04d}").glob("*/credit.json")
    group = path.parent
    results = group / "judge_results"
    credit = read(path)
    reward = read(results / "reward.json")
    metrics = read(results / "metrics.json")
    mapping = read(group / "private/candidate_mapping.json")
    update = read(phase / f"update-{step:06d}.json")
    assert update["accepted"] and update["step"] == step and metrics["status"] == "ok"
    for item in (credit, reward, metrics, mapping):
        assert item["group_id"] == group.name and item["policy_version"] == update["rollout_policy_version"]
    cfg = load_config(phase / "config.json")
    assert cfg.signature() == credit["config_signature"] == marker["run_signature"]
    assert not cfg.rl.severe_candidate_gate and cfg.rl.group_size == 8
    ids = resolve_candidate_mapping(mapping["mapping"], expected_count=8, expected_asset_shas=[
        sha256_bytes((group / f"{i:04d}/image.canvas.png").read_bytes()) for i in range(8)])
    assert ids == reward["ordered_anonymous_ids"]
    response = read(results / "response_validated.json")
    evidence = diagnosis(response, ids, 8)
    raw = (group / "credit.pt").read_bytes()
    assert sha256_bytes(raw) == credit["credit_sha256"]
    tensors = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    assert reward["advantage"] == credit["advantage"]
    whole, _ = global_advantages([reward["global_rewards"]], cfg.rl.global_weights)
    regional = torch.tensor(credit["advantage"])
    batch = SimpleNamespace(advantages=regional, global_advantage=whole[0], region_ids=tuple(credit["region_ids"]))
    diagnostics = {}
    old = gradients(batch, tensors, cfg, step, diagnostics)
    replay_log = read(phase / f"replay-{step:06d}.json")["transitions"]
    assert len(replay_log) == 8 and {r["candidate"] for r in replay_log} == set(range(8))
    for row in replay_log:
        i = row["candidate"]
        assert row["update_index"] == step - 1
        torch.testing.assert_close(diagnostics["mixed_advantages"][i], torch.tensor(row["mixed_advantages"]))
        torch.testing.assert_close(diagnostics["global_losses"][i], torch.tensor(row["global_loss"]))
        torch.testing.assert_close(diagnostics["region_losses"][i], torch.tensor(row["region_losses"]))
    previous = SimpleNamespace(**vars(batch))
    previous_gate = gate_batch(previous, evidence)
    previous_grad = torch.zeros_like(old) if previous_gate["skip"] else gradients(previous, tensors, cfg, step)
    cfg.rl.severe_candidate_gate = True
    cfg.rl.count_penalty_floor = .03
    assert read(group / "judge_workspace/manifest.json")["person_count"] == 2
    evidence = count_guard(evidence, reward["global_rewards"], cfg.rl.count_penalty_floor)
    cfg.validate()
    assert cfg.signature() != credit["config_signature"]
    gate = gate_batch(batch, evidence)
    new = torch.zeros_like(old) if gate["skip"] else gradients(batch, tensors, cfg, step)
    rows = []
    for i, cid in enumerate(ids):
        bad = cid in evidence["failures"]
        if bad:
            assert not (new[i] < 0).any()
            if not gate["skip"]:
                assert (new[i] > 0).any(), "Frozen severe candidate lost its penalty"
            assert torch.equal(batch.advantages[i], regional[i].clamp_max(0))
            cap = -.03 if not gate["skip"] and cid in gate["count_guard"]["confirmed"] else 0.
            assert batch.global_advantage[i] == whole[0, i].clamp_max(cap)
        else:
            assert torch.equal(old[i], new[i])
        rows.append(dict(cid=cid, index=i, severe=bad, global_before=float(whole[0,i]),
                         global_after=None if gate["skip"] else float(batch.global_advantage[i]),
                         positive_slots_before=int((regional[i] > 0).sum()),
                         promoted_before=int((old[i] < 0).sum()), promoted_after=int((new[i] < 0).sum()),
                         penalized_after=int((new[i] > 0).sum()), unchanged=torch.equal(old[i], new[i])))
    return dict(step=step, group=group.name, batch=index, skip=gate["skip"], candidates=rows,
                failures=evidence["failures"], count_guard=gate["count_guard"],
                changed_vs_previous=int((new != previous_grad).any(dim=1).sum()),
                tokens=metrics["total_usage"].get("total_tokens", 0),
                seconds=metrics["total_latency_s"], old_signature=credit["config_signature"],
                new_signature=cfg.signature()), marker["parent"]


def main(checkpoint):
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    marker = read(checkpoint / ".commit.json")
    assert marker["files"]["pytorch_lora_weights.safetensors"] == (
        "0161684650cf75b97a8d5f7af2a4dbe98305d1beebaa27a730c4f240ca1dc98b")
    expected = marker["commit_sha256"]
    results = []
    for step in range(5, 0, -1):
        item, parent = replay(checkpoint, step, expected)
        results.insert(0, item)
        checkpoint, expected = Path(parent["path"]), parent["commit_sha256"]
    assert read(checkpoint / ".commit.json")["commit_sha256"] == expected
    assert [len(r["failures"]) for r in results] == [8, 2, 0, 2, 3]
    assert [r["skip"] for r in results] == [True, False, False, False, False]
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
