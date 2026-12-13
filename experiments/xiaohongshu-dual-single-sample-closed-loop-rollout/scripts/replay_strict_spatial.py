"""Recompute DeepSeek region credit and optionally verify LoRA gradients. No optimizer."""
import argparse
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import torch

from compare_judges import bind, read, write
from strict_rejudge import jobs, proof
from strict_report import checked, SEEDS
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss
from src.pose_control.qwen21_semantic_rl.strict_spatial import strict_group_credit, local_only


def load_group(folder):
    root = folder.parent
    directory, refs, _, lock, _, policy = bind(root)
    proofs = {f"{n}-{s}": proof(p, s, a) for n, s, p, a in jobs(root)}
    if sha256_bytes((folder / "deepseek/verified.json").read_bytes()) != (
            "c8209022c55eaba6b184262ae8df42bcf5cd8b364e0af261793a0600787579c4"):
        raise ValueError("Unexpected DeepSeek judgments")
    deep = checked(folder / "deepseek", proofs)
    credit = read(directory / "credit.json")
    cfg = load_config(directory.parent / "config.json")
    if cfg.signature() != credit["config_signature"] or cfg.lora.init_sha256 != (
            "fc81eeb118d2124f21290c7e1e89133ea7278b47a4e4f60a365174e9568217f0"):
        raise ValueError("Unexpected rollout configuration")
    if {row["overall"] for row in deep.values()} != {1}:
        raise ValueError("This experiment requires tied whole-image scores")
    local = strict_group_credit(lock.regions, credit["candidates"], [deep[n] for n in SEEDS],
                                hw=tuple(credit["hw"]), cfg=cfg.region, legacy_replay=True)
    return directory, refs, lock, policy, cfg, local, credit


def replay(directory, refs, lock, policy, cfg, local, credit):
    from src.pose_control.qwen21_semantic_rl.runtime import load_pipeline
    from src.pose_control.qwen21_semantic_rl.conditioning import encode_condition
    from src.pose_control.qwen21_semantic_rl.flow_sde import TokenReplay, token_replay_parity_error
    from src.pose_control.qwen21_semantic_rl.sampler import replay_transition
    from src.pose_control.qwen21_semantic_rl.spatial_rl import _policy_version
    from src.pose_control.qwen21_semantic_rl.lora import select_trainable_and_frozen

    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 70 * 2**30:
        raise RuntimeError("Need one visible GPU with at least 70 GiB available")
    torch.cuda.set_per_process_memory_fraction(62 * 2**30 / torch.cuda.mem_get_info()[1])
    weights = directory.parent / "checkpoint-000000/pytorch_lora_weights.safetensors"
    cfg = replace(cfg, lora=replace(cfg.lora, init_from=str(weights)))
    pipe, base, _, _ = load_pipeline(cfg, "cuda:0")
    model = pipe.transformer
    model.enable_gradient_checkpointing()
    active, frozen = select_trainable_and_frozen(model)
    condition = encode_condition(pipe, lock.original_prompt, dict(source=refs[0].path, pose=refs[1].path),
                                 target_hw=tuple(credit["hw"]), base_sha256=base)
    if (_policy_version(model, base, 0), condition.condition_sha256) != policy:
        raise ValueError("Stale policy or condition")
    opts = local_only(cfg.rl)
    total = len(SEEDS) * len(credit["sde_steps"])
    report = []
    model.zero_grad(set_to_none=True)
    for i, seed in enumerate(SEEDS):
        path = directory / f"{i:04d}"
        meta = read(path / "rollout.json")
        data = (path / "trajectory.pt").read_bytes()
        if sha256_bytes(data) != meta["trajectory"]["sha256"]:
            raise ValueError("Trajectory mismatch")
        transitions = torch.load(BytesIO(data), map_location="cpu", weights_only=True)["replay"]
        if [r["step_index"] for r in transitions] != credit["sde_steps"]:
            raise ValueError("Unexpected replay steps")
        for raw in transitions:
            row = TokenReplay(**raw)
            logp, _, _ = replay_transition(model, condition, row, policy[0], noise_level=cfg.rl.noise_level)
            old = row.old_log_prob_tokens.to(logp.device)
            error = token_replay_parity_error(logp, old)
            if not 0 <= error <= cfg.rl.replay_tolerance:
                raise ValueError("Replay parity failed")
            region, _ = spatial_policy_loss(logp, old, local.masks[i:i+1], local.advantages[i:i+1],
                                           torch.zeros(1), cfg=opts)
            (region / total).backward()
            report.append(dict(seed=seed, step=row.step_index, parity=error, loss=region.item()))
        print("Replayed", seed, flush=True)
    gradients = [p.grad.detach().float().norm() for p in active if p.grad is not None]
    norm = torch.stack(gradients).norm()
    if not torch.isfinite(norm) or norm <= 0 or any(p.grad is not None for p in frozen):
        raise RuntimeError("Missing, non-finite or unexpected gradients")
    if _policy_version(model, base, 0) != policy[0]:
        raise RuntimeError("LoRA changed during diagnostic")
    return dict(transitions=report, norm=norm.item(), nonzero_tensors=sum(v.item() > 0 for v in gradients),
                unchanged=True, optimizer_steps=0, policy=policy, parent=cfg.lora.init_sha256,
                score_signature=sha256_json([local.names, local.advantages.tolist(), local.reasons]),
                masks_sha=sha256_bytes(local.masks.contiguous().numpy().tobytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    group = load_group(args.folder.resolve())
    print(group[5].stats, flush=True)
    write(args.out, replay(*group))
