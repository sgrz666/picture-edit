"""Single non-promoting Native V9.1.1 SpatialFlow update from a scored train group."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from paired_forty import SHA, VAL, TRAIN, setup, targets, check, read, cli, file_sha, write_json, verify
from rollout_u100 import SDPoseWorker, ImageRewardBank, evaluator_assets
from compare_forty import compare, group
from src.pose_control.qwen21_full.native_rl.runner import Replay
from src.pose_control.qwen21_full.native_rl.policy_profiles import snapshot_frozen_parameters, audit_frozen_parameters
from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.anatomy_gate import diagnosis, count_guard, gate_batch
from src.pose_control.qwen21_semantic_rl.local_signals import endpoint_misses
from src.pose_control.qwen21_semantic_rl.flow_sde import transition_tokens, token_replay_parity_error
from src.pose_control.qwen21_semantic_rl.spatial_rl import has_policy_signal, _has_hand_signal
from src.pose_control.qwen21_semantic_rl.spatial_loss import gaussian_reference_kl, spatial_policy_loss


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def credit(root, out):
    check(read(root / "comparison.json") == compare(Path.cwd(), root), "paired validation")
    raw, scored = root / "train40", root / "train-gemini"
    _, steps, protocol = group(raw, scored)
    check(steps == 40 and protocol[1]["policy_version"] == SHA, "train parent")
    check(protocol[1:] == group(root / "val40", root / "val-gemini")[2][1:], "reward drift")
    cfg = load_config(scored / "config.json")
    folder = scored / "group"
    report = folder / "judge_results"
    reward = read(report / "reward.json")
    info = read(folder / "credit.json")
    check(info["credit_sha256"] == file_sha(folder / "credit.pt"), "mask hash")
    mask = load(folder / "credit.pt")
    batch = SimpleNamespace(masks=mask["masks"], advantages=torch.tensor(reward["advantage"]),
        region_ids=tuple(reward["region_ids"]), severe_regions=mask["severe_regions"],
        severe_tokens=mask["severe_tokens"], global_advantage=torch.tensor(read(scored / "result.json")["global_advantages"][0]))
    ids = reward["ordered_anonymous_ids"]
    evidence = diagnosis(read(report / "response_validated.json"), ids, 8)
    evidence = count_guard(evidence, reward["global_rewards"], cfg.rl.count_penalty_floor)
    evidence["endpoint_misses"] = endpoint_misses(info["candidates"], ids)
    gate = gate_batch(batch, evidence)
    pending = read(folder / "visibility_review.json")["pending"]
    gate["pending_review"] = len(pending)
    write_json(out / "anatomy.json", gate)
    check(not gate["skip"], "all severe: skip without update")
    check(not cfg.rl.require_visibility_review or not pending, "visibility review")
    check(not cfg.rl.require_hand_signal or _has_hand_signal(batch, cfg.rl, 0), "no hand signal")
    check(has_policy_signal([batch], cfg.rl, 0), "no policy signal")
    return cfg.rl, batch


def density(rollout, row):
    return transition_tokens(row.state, rollout.predict(row), row.sigma, row.next_sigma,
                             noise_level=.7, action=row.action)[1:]


def main(root, out):
    check(__debug__, "assertions required")
    out.mkdir()
    cfg, batch = credit(root, out)
    raw = root / "train40"
    event = read(raw / "rollout.json")
    check(file_sha(raw / "replay.pt") == event["replay_sha256"], "replay digest")
    policy, data, args, route, run = setup(out)
    check(event["groups"][0]["condition"] == data.conditions[TRAIN][0], "train condition")
    check(data.conditions[TRAIN][0] != data.conditions[VAL][0], "split")
    check({str(p): file_sha(p) for p in evaluator_assets(args.models)} == run["evaluator_sha256"], "evaluators")
    rollout = cli._generator(policy, route, TRAIN, args)
    saved, = load(raw / "replay.pt")
    rows = [Replay(**{k: v.to(policy.device) if torch.is_tensor(v) else v for k,v in record.items()}) for record in saved]
    check(len(rows) == 8 and all(r.sde_config == dict(steps=40, sde_step=1, noise_level=.7) for r in rows), "SDE")
    check(all(r.person_binding == rollout.condition.person_binding for r in rows), "binding")
    profile, names, active, frozen, opt = policy.configure_trainable_parameters(
        "joint-heads", scene="dual", training=True)
    check(set(names) == set(run["active_names"]), "trainable heads changed")
    snapshot = snapshot_frozen_parameters(policy.pipe.transformer.named_parameters())
    versions = [p._version for p in frozen]
    before = [p.detach().cpu().clone() for p in active]
    args.spatial_model = None
    with SDPoseWorker(args.pose_python, device="cuda:0") as pose:
        bank = ImageRewardBank(args.models, pose=pose)
        bound, meta = targets(data, bank, VAL, run)
        original = Path("../rl-direct-v1/output/segment-001/ode-sft.json")
        check(file_sha(original) == "8eecf220dd72a2999a3c0b8c50df7228bcda200891162fdfed7726fc904e42f3",
              "original ODE baseline")
        reference = read(original)
        check(reference["sft_reference"] == run["initialization"], "original parent")
        sample, = [r for r in reference["rows"] if r["condition"] == data.conditions[VAL][0]]
        check(sample["seed"] == policy.config.generation_seed and sample["steps"] == args.eval_steps, "ODE plan")
        verify(sample["image"])
        from PIL import Image
        with Image.open(sample["image"]["path"]) as image:
            reward, detail = bank.score(*bound[VAL], image.convert("RGB"))
        original_metrics = cli._summarize([dict(reward=reward, **detail)])
        write_json(out / "lock.json", dict(parent=SHA, train=event["groups"][0]["condition"],
                   original_reference=reference["sft_reference"], original_image=sample["image"],
                   original_metrics=original_metrics,
                   validation=data.conditions[VAL][0], target=meta, seed=policy.config.generation_seed,
                   steps=args.eval_steps, profile=profile.name, names=sorted(names),
                   lr={g["branch"]:g["lr"] for g in opt.param_groups},
                   optimizer="fresh AdamW", replay_sha256=event["replay_sha256"],
                   train_reward_sha256=file_sha(root / "train-gemini/group/judge_results/reward.json"),
                   evaluator_sha256=run["evaluator_sha256"], pose=pose.identity))
        def evaluate(label):
            policy._condition_cache.clear()
            metrics, details = cli._evaluate(policy, data, route, bank, bound, [VAL], args, out / label)
            write_json(out / (label + ".json"), dict(metrics=metrics, details=details))
            return metrics
        baseline = evaluate("before")
        print("ODE baseline", baseline, flush=True)
        policy.pipe.vae.to("cpu")
        torch.cuda.empty_cache()
        # The frozen reference for this one step is the unchanged U100 policy.
        with torch.no_grad():
            old = [density(rollout, r) for r in rows]
            drift = max(float((lp.mean(1)-r.old_log_prob).expm1().abs().max())
                        for r,(lp,_,_) in zip(rows, old))
        check(drift <= cfg.replay_tolerance, "stored log probability differs")
        opt.zero_grad(set_to_none=True)
        logs = []
        for i, row in enumerate(rows):
            previous, ref, variance = old[i]
            lp, mean, _ = density(rollout, row)
            parity = token_replay_parity_error(lp, previous)
            check(parity <= cfg.replay_tolerance, "token replay mismatch")
            sl = slice(i, i+1)
            local, whole = spatial_policy_loss(lp, previous, batch.masks[sl], batch.advantages[sl],
                batch.global_advantage[sl], cfg=cfg, region_ids=batch.region_ids,
                severe_regions=batch.severe_regions[sl], severe_tokens=batch.severe_tokens[sl])
            kl = gaussian_reference_kl(mean, ref, variance)
            loss = cfg.lambda_region * local + cfg.lambda_global * whole + cfg.beta_kl * kl
            check(torch.isfinite(loss), "loss")
            (loss / len(rows)).backward()
            logs.append(dict(parity=parity, local=local.item(), global_loss=whole.item(), kl=kl.item()))
            print("Replay", i, logs[-1], flush=True)
        grad = float(torch.nn.utils.clip_grad_norm_(active, cfg.max_grad, error_if_nonfinite=True))
        check(grad > 0 and all(p.grad is None for p in frozen), "gradient")
        # Refuse accidental duplicate application, including after a post-step evaluation failure.
        with (root / "optimizer-started.txt").open("x") as f:
            f.write(str(out))
        opt.step()
        changed = sum(not torch.equal(a, p.detach().cpu()) for a,p in zip(before,active))
        delta = math.sqrt(sum(float((p.detach().cpu().float()-a.float()).square().sum()) for a,p in zip(before, active)))
        check(changed and math.isfinite(delta) and delta > 0, "empty or invalid update")
        check(versions == [p._version for p in frozen], "frozen state changed")
        frozen_audit = audit_frozen_parameters(policy.pipe.transformer.named_parameters(), snapshot)
        path = out / "last_checkpoint.pt"
        payload = policy.checkpoint_payload(metadata=dict(parent_sha256=SHA, optimizer_updates=1,
                   experiment="Gemini 40-step SpatialFlow probe", approved=False))
        torch.save(payload, path)
        restored = type(policy.runtime).from_checkpoint(load(path))
        state = restored.state_dict()
        check(all(torch.equal(v.cpu(), state[k]) if torch.is_tensor(v) else v == state[k]
                  for k,v in policy.runtime.state_dict().items()), "checkpoint readback")
        del restored, state
        audit = dict(parent=SHA, optimizer_updates=1, gradient_norm=grad, changed=changed, active=len(active),
                     delta_l2=delta, frozen=frozen_audit, stored_parity=drift, transitions=logs,
                     last_checkpoint=dict(path=str(path), sha256=file_sha(path)))
        write_json(out / "update.json", audit)
        print("Saved", audit["last_checkpoint"], flush=True)
        post = []
        with torch.no_grad():
            for row,(lp,ref,var) in zip(rows,old):
                new, mean, _ = density(rollout, row)
                post.append(dict(kl=float(gaussian_reference_kl(mean, ref, var)),
                                 ratio_error=token_replay_parity_error(new, lp),
                                 clipped=float(((new-lp).expm1().abs()>cfg.clip).float().mean())))
        write_json(out / "post-replay.json", post)
        after = evaluate("after")
        failures = cli._regressions(after, baseline, args)
        original_failures = cli._regressions(after, original_metrics, args)
        if max(x["kl"] for x in post) > args.max_replay_kl:
            failures.append("kl")
        if sum(x["clipped"] for x in post)/len(post) > args.max_replay_clip:
            failures.append("clipping")
        write_json(out / "gate.json", dict(before=baseline, after=after, failures=failures,
                   vs_original=original_failures, original=original_metrics,
                   scope="one validation pair only", promoted=False))
        print("Diagnostic gate", failures)


if __name__ == "__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
