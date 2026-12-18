"""Verify actual on-policy inputs and changed LoRA tensors after each pilot cohort."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from replay_anatomy import gradients, read, region_directions
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_json, sha256_bytes


def checkpoint(path):
    marker = read(path / ".commit.json")
    digest = marker.pop("commit_sha256")
    assert sha256_json(marker) == digest
    marker["commit_sha256"] = digest
    for name, expected in marker["files"].items():
        with (path / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    return marker


def audit(root):
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    phase = root / "to-08"
    plan = read(root / "plan.json")
    cfg = load_config(phase / "config.json")
    path = Path(plan["resume"])
    marker = checkpoint(path)
    name = "pytorch_lora_weights.safetensors"
    assert marker["files"][name] == plan["resume_sha"] and marker["step"] == 5
    rows = []
    for index, key in enumerate(plan["chosen"], start=7):
        folder = phase / f"batch-{index:04d}"
        group = folder / key
        rollouts = [read(group / f"{i:04d}/rollout.json") for i in range(8)]
        policy = marker["policy_version"]
        assert all(r["policy_version"] == policy for r in rollouts)
        metrics = read(group / "judge_results/metrics.json")
        assert metrics["policy_version"] == policy
        row = dict(group=key, index=index, input_step=marker["step"], input_sha=marker["files"][name],
                   policy=policy, tokens=metrics["total_usage"].get("total_tokens", 0),
                   seconds=metrics["total_latency_s"], attempts=metrics["attempts"], status=metrics["status"])
        rows.append(row)
        if (folder / "global_advantages.json").exists():
            gate = read(folder / "global_advantages.json")["severe_candidate_gate"]
            credit = read(group / "credit.json")
            assert credit["policy_version"] == policy
            stats = credit["region_statistics"]
            row.update(failures=gate["failures"], misses=gate["endpoint_misses"],
                       active=[k for k, v in zip(credit["region_ids"], stats["active_regions"], strict=True) if v],
                       faces=stats["face_identity_fallback"], sde=credit["sde_steps"])
            for i, cid in enumerate(gate["ordered_ids"]):
                if cid in gate["failures"] or cid in gate["endpoint_misses"]:
                    assert gate["global_after"][i] <= 0
                if cid in gate["failures"]:
                    assert max(gate["regional_after"][i]) <= 0
        if (folder / "skipped.json").exists():
            row.update(skip=read(folder / "skipped.json")["reason"])
            continue
        if (folder / "rejected.json").exists():
            row.update(rejected=read(folder / "rejected.json")["audit"]["rejected_by"])
            continue
        step = marker["step"] + 1
        new_path = phase / f"checkpoint-{step:06d}"
        child = checkpoint(new_path)
        assert child["parent"]["commit_sha256"] == marker["commit_sha256"]
        assert child["extra"]["next_batch_index"] == index + 1 and child["step"] == step
        log = read(phase / f"update-{step:06d}.json")
        assert log["accepted"] and log["rollout_policy_version"] == policy
        assert credit["config_signature"] == cfg.signature() == child["run_signature"]
        assert sha256_bytes((group / "credit.pt").read_bytes()) == credit["credit_sha256"]
        tensors = torch.load(group / "credit.pt", map_location="cpu", weights_only=True)
        batch = SimpleNamespace(region_ids=credit["region_ids"], advantages=torch.tensor(gate["regional_after"]),
                                global_advantage=torch.tensor(gate["global_after"]))
        diag = {}
        grad = gradients(batch, tensors, cfg, step, diag)
        ids = gate["ordered_ids"]
        for i, cid in enumerate(ids):
            if cid in gate["failures"]:
                assert not (grad[i] < 0).any()
        transitions = read(phase / f"replay-{step:06d}.json")["transitions"]
        for event in transitions:
            i = event["candidate"]
            torch.testing.assert_close(torch.tensor(event["mixed_advantages"]), diag["mixed_advantages"][i])
        directions = region_directions(batch, tensors, ids, grad, diag)
        row.update(regions=len(directions), conflicts=int(diag["local_conflicts"].sum()),
                   reversed_regions=[r for r in directions if r["descent"] * r["local"] < 0],
                   zero_regions=[r for r in directions if not r["descent"]])
        records = log["post_update"]["records"]
        assert len(records) == 8 and {r["candidate"] for r in records} == set(range(8))
        assert all(0 <= r["kl"] <= r["kl_limit"] for r in records)
        before, after = load_file(path / name), load_file(new_path / name)
        assert before.keys() == after.keys()
        delta = [float((after[k].double() - before[k].double()).square().sum()) for k in before]
        assert sum(delta) > 0 and child["files"][name] != marker["files"][name]
        row.update(output_step=step, output_sha=child["files"][name], tensors=len(delta),
                   changed=sum(v > 0 for v in delta), l2=sum(delta)**.5, max_kl=max(r["kl"] for r in records),
                   kl_limit=records[0]["kl_limit"], parity=log["first_replay_parity"],
                   gradient=log["gradient_norm"], norms=log["gradient_audit"]["norms"])
        path, marker = new_path, child
    assert len(rows) == 3 and len(list(phase.glob("batch-*"))) == 3
    return rows


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
