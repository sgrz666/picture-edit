#!/usr/bin/env python3
"""Warm-start and train the Native V9.1.1 FaceID adapter on same-source dual pairs."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import runpy
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def face_fm(squared, masks, valid):
    area = masks.sum(-1)
    active = valid & (area > 0)
    per_face = (squared.mean(-1)[:, None] * masks).sum(-1) / area.clamp_min(1e-6)
    return (per_face * active).sum() / active.sum().clamp_min(1)


def validation_failures(metrics, warm, off):
    lower = {
        "identity": max(warm["identity"] - .01, off["identity"] - .01),
        "worst_person_identity": max(warm["worst_person_identity"] + .005, off["worst_person_identity"]),
        **{key: max(warm[key], off[key]) - .02 for key in (
            "binding", "pose", "hands", "hands_gesture", "two_person_detection_rate", "background",
        )},
    }
    upper = {
        key: min(warm[key], off[key]) + .02
        for key in ("id_swap_rate", "identity_collapse_rate", "person_count_error")
    }
    return [key for key, value in lower.items()
            if not math.isfinite(metrics.get(key, math.nan)) or metrics[key] < value] + [
        key for key, value in upper.items()
        if not math.isfinite(metrics.get(key, math.nan)) or metrics[key] > value
    ]


def save_new(path, payload, *, tensor=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.pending")
    with temporary.open("xb") as stream:
        data = payload if tensor else (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        if tensor:
            torch.save(data, stream)
        else:
            stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def verified_load(path, sha):
    from src.pose_control.qwen21_full.native_v62.training.io import verify

    verify({"path": str(path.resolve()), "sha256": sha})
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def same_state(value, expected):
    if torch.is_tensor(value):
        return torch.is_tensor(expected) and value.dtype == expected.dtype and torch.equal(value, expected)
    return value == expected


def graft(args):
    from src.pose_control.qwen21_full.native_v91.contracts import FACEID_PREFIX
    from src.pose_control.qwen21_full.native_v91.runtime import NativeFullRuntimeV91
    from src.pose_edit.common import sha256_file

    base = verified_load(args.base, args.base_sha)
    source = verified_load(args.single_faceid, args.single_sha)
    runtime = NativeFullRuntimeV91.from_checkpoint(base)
    single = NativeFullRuntimeV91.from_checkpoint(source)
    if (runtime.qwen_base_sha != single.qwen_base_sha or runtime.faceid_config != single.faceid_config
            or base["runtime_config"]["faceid_schema"] != source["runtime_config"]["faceid_schema"]):
        raise ValueError("FaceID graft requires the same Qwen base and FaceID schema/configuration")
    if source["metadata"].get("update") != 7000 or source["metadata"].get("init_sha256") is None:
        raise ValueError("Expected the verified single-person FaceID step 7000")
    runtime.faceid_adapter.load_state_dict(single.faceid_adapter.state_dict(), strict=True)
    parents = {
        "dual_native": {"path": str(args.base), "sha256": args.base_sha},
        "single_faceid": {"path": str(args.single_faceid), "sha256": args.single_sha},
    }
    payload = runtime.checkpoint_payload(metadata={
        "phase": "dual-faceid-warm-start", "inheritance": parents, "completed_updates": 0,
    })
    if not args.out.exists():
        save_new(args.out, payload, tensor=True)
    sha = sha256_file(args.out)
    readback = verified_load(args.out, sha)
    if readback["metadata"] != payload["metadata"]:
        raise ValueError("Existing graft metadata differs from the pinned parents")
    checked = NativeFullRuntimeV91.from_checkpoint(readback)
    counts = {"dual_native": 0, "single_faceid": 0}
    for key, value in checked.state_dict().items():
        parent, label = (source, "single_faceid") if key.startswith(FACEID_PREFIX) else (base, "dual_native")
        expected = parent["state_dict"][key]
        if not same_state(value, expected):
            raise ValueError(f"Grafted checkpoint tensor differs from pinned parent: {key}")
        counts[label] += int(torch.is_tensor(value))
    record = {"path": str(args.out), "sha256": sha, "parents": parents, "tensors": counts, "strict_readback": True}
    save_new(args.out.with_suffix(".json"), record)
    print(json.dumps(record), flush=True)


def train(args):
    from src.evaluation.sdpose import SDPOSE_PYTHON
    from src.pose_control.native_faceid.routing import build_faceid_routing_from_native
    from src.pose_control.qwen21_full.native_rl.cli import _evaluate, _targets
    from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
    from src.pose_control.qwen21_full.native_rl.rewards import ImageRewardBank
    from src.pose_control.qwen21_full.native_v5.losses import LocalLossConfig, auxiliary_loss, frozen_evaluators
    from src.pose_control.qwen21_full.native_v62.data import NativeFullDatasetV62
    from src.pose_control.qwen21_full.native_v7.losses import aligned_identity_regularizer
    from src.pose_control.qwen21_full.native_v91.runtime import NativeFullRuntimeV91
    from src.pose_control.qwen21_full.native_v91.training import DataPlanV91, NativeBackendV91, TrainingConfigV91
    from src.pose_control.qwen21_full.native_v91.training.conditioning import prepare_v91_condition
    from src.pose_edit.common import sha256_file

    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError(f"SFT output must be empty: {args.out}")
    initialization = json.loads(args.init.read_text(encoding="utf8"))
    saved = verified_load(Path(initialization["path"]), initialization["sha256"])
    if not initialization["strict_readback"] or saved["metadata"]["completed_updates"] != 0:
        raise ValueError("SFT requires the strictly read back dual warm-start graft")
    configuration = json.loads(args.config.read_text(encoding="utf8"))
    config = TrainingConfigV91.from_dict({
        **configuration, "initialization": {k: initialization[k] for k in ("path", "sha256")},
        "output_root": str(args.out), "faceid_cache_dir": str(args.out.parent / "faceid-cache"),
    })
    route, = config.stage.routes
    torch.set_num_threads(4)
    torch.manual_seed(config.seed)
    print("Loading SHA-pinned dual data plan", flush=True)
    scan = nullcontext()
    if args.prefetch_script:
        prefetch = runpy.run_path(str(args.prefetch_script))["prefetch_dataset"]
        scan = prefetch(NativeFullDatasetV62, 8)
    with scan:
        data = DataPlanV91(config)
    print("Loading V9.1.1 and frozen Qwen base", flush=True)
    backend = NativeBackendV91(config, data, saved=saved)
    face = backend.runtime.faceid_adapter
    backend.runtime.requires_grad_(False).eval()
    face.requires_grad_(True)
    optimizer = torch.optim.AdamW(face.parameters(), lr=args.lr, weight_decay=.01)
    warm = {k: v.detach().cpu().clone() for k, v in face.state_dict().items()}
    training = [row for row in data.records if row["eligible"] and row["role"] == "train"]
    validation = [row for row in data.records if row["eligible"] and row["role"] == "validation"]
    group_files = {s.source_id: json.loads(Path(s.groups["path"]).read_text(encoding="utf8"))
                   for s in config.sources}
    balanced = {}
    for row in training:
        src, idx = row["source_id"], row["index"]
        group = group_files[src][row["pair_id"]]
        balanced.setdefault(group, []).append((src, idx))
    if not balanced or not validation:
        raise ValueError("Need eligible training and fixed validation groups")
    rng = random.Random(config.seed)
    note_order = sorted(balanced)
    cursor = 0
    routing_loss_config = replace(backend.runtime.faceid_config, mask_feather_kernel=1)
    evaluator = config.evaluators["identity"]
    models = frozen_evaluators(evaluator["path"], None, device=backend.device, sha=(evaluator["sha256"], None))
    auxiliary = LocalLossConfig(profile="local_aux", weights=(0., 0., .10, 0.))
    contrastive = aligned_identity_regularizer(.07)
    save_new(args.out / "run.json", {
        "config": config.record(), "initialization": initialization, "updates": args.updates,
        "train_pairs": len(training), "train_groups": len(balanced),
        "trainable_parameters": sum(p.numel() for p in face.parameters()), "backend_identity": backend.identity,
        "sft_script_sha256": sha256_file(Path(__file__)),
    })
    baseline = None
    accepted = []
    milestones = set() if args.preflight else {u for u in (200, 600, 1000, args.updates) if u <= args.updates}

    def evaluate(update):
        nonlocal baseline
        directory = args.out / "validation"
        directory.mkdir(exist_ok=True)
        with SDPoseWorker(Path(SDPOSE_PYTHON), device=args.reward_device) as worker:
            bank = ImageRewardBank(args.models, pose=worker)
            targets, _, _ = _targets(bank, data, validation, {})
            ranked = sorted(validation, key=lambda row: hashlib.sha256(
                f"{config.seed}:{row['pair_id']}".encode()).digest())
            chosen = {}
            for row in ranked:
                src = row["source_id"]
                key = (src, row["index"])
                if key in targets:
                    chosen.setdefault(group_files[src][row["pair_id"]], key)
            if len(chosen) != 25:
                raise ValueError(f"Expected 25 fixed validation groups with SDPose coverage, found {len(chosen)}")
            keys = list(chosen.values())
            eval_args = argparse.Namespace(eval_steps=20, sde_step=3, noise_level=.7)

            def render(label):
                try:
                    values, rows = _evaluate(backend, data, route, bank, targets, keys, eval_args, directory / label)
                    save_new(directory / f"{label}.json", {"metrics": values, "samples": rows, "pose_worker": worker.identity})
                    return values
                finally:
                    backend._condition_cache.clear()

            if baseline is None:
                current = {k: v.detach().cpu().clone() for k, v in face.state_dict().items()}
                face.load_state_dict(warm)
                try:
                    warm_metrics = render("warm")
                    backend.config = replace(config, faceid_strength=0.)
                    off_metrics = render("faceid-off")
                    baseline = warm_metrics, off_metrics
                finally:
                    backend.config = config
                    face.load_state_dict(current)
            return render(f"update-{update:05d}")

    for update in range(1, args.updates + 1):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = args.lr * min(update / 50, 1.) * (
            .2 + .8 * .5 * (1 + math.cos(math.pi * update / args.updates)))
        losses = []
        for micro in range(args.accumulation):
            for _ in training:
                if cursor % len(note_order) == 0:
                    rng.shuffle(note_order)
                key = rng.choice(balanced[note_order[cursor % len(note_order)]])
                cursor += 1
                sample, batch, pair = backend.pair(*key)
                _, spec = data.conditions[key]
                condition = prepare_v91_condition(
                    key=key, pair_id=sample["pair_metadata"]["pair_id"], sample=sample, batch=batch,
                    pair=pair, spec=spec, route=route, faceid_config=backend.runtime.faceid_config,
                    control_config=backend.runtime.control_config, faceid_encoder=backend.faceid_encoder,
                    faceid_cache=backend.faceid_cache, qwen_base_sha=backend.runtime.qwen_base_sha,
                    hand_strength=config.contact_hand_strength, faceid_strength=config.faceid_strength,
                )
                target = pair["target_latent"].float()
                valid = condition.faceid_condition.features.valid.to(backend.device)
                coverage = F.avg_pool2d(batch["valid_image_mask"].float(), 16).flatten(1)
                roi = build_faceid_routing_from_native(
                    batch["local_condition_v4"], token_hw=tuple(pair["target_token_hw"]),
                    valid_mask=coverage, config=routing_loss_config,
                ).person_weights.to(backend.device)
                if (valid & (roi.sum(-1) > 0)).any():
                    break
            else:
                raise ValueError("No valid source-matched face support in training")
            use_identity = update % 4 == 0 and micro == 0
            sigma = (target.new_tensor([.30]) if use_identity else
                     torch.randn(1, device=target.device).sigmoid().clamp(.02, .98))
            noise = torch.randn_like(target)
            mixed = (1 - sigma[:, None, None]) * target + sigma[:, None, None] * noise
            prediction = backend.predict_velocity(condition, mixed.to(pair["source_latent"].dtype), float(sigma) * 1000)
            squared = (prediction.float() - (noise - target)).square()
            coverage = coverage.to(backend.device)
            global_loss = (squared.mean(-1) * coverage).sum() / coverage.sum().clamp_min(1)
            local_loss = face_fm(squared, roi, valid)
            aux_loss, info = target.new_zeros(()), {}
            if use_identity:
                supervision = batch["training_supervision_v5"].to(backend.device)
                supervision = replace(supervision, auxiliary_valid=supervision.auxiliary_valid & valid)
                backend.pipe.vae.to(backend.device)
                aux_loss, info = auxiliary_loss(
                    backend.pipe, mixed, prediction, sigma, (batch["tgt_image"].to(backend.device).float() + 1) * .5,
                    supervision, auxiliary, step=update, evaluators=models, identity_regularizer=contrastive,
                )
                aux_loss = aux_loss + .05 * info.get("identity_contrastive", 0.)
            loss = .45 * global_loss + .55 * local_loss + aux_loss
            (loss / args.accumulation).backward()
            losses.append({"loss": float(loss.detach()), "face_fm": float(local_loss.detach()),
                           "identity_eligible": info.get("eligible", 0), "face_slots": valid.sum().item()})
            if use_identity:
                backend.pipe.vae.to("cpu")
        grad = torch.nn.utils.clip_grad_norm_(face.parameters(), 1., error_if_nonfinite=True)
        if not grad.isfinite() or grad.item() <= 0:
            raise RuntimeError(f"No finite FaceID gradient at update {update}")
        optimizer.step()
        log = {"update": update, "grad_norm": float(grad), "micro_batches": losses}
        with (args.out / "metrics.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(log) + "\n")
        if update <= 5 or update % 20 == 0:
            print(json.dumps(log), flush=True)
        if update in milestones:
            metrics = evaluate(update)
            failures = validation_failures(metrics, *baseline)
            print(json.dumps({"update": update, "validation": metrics, "gate_failures": failures}), flush=True)
            path = args.out / "checkpoints" / f"update-{update:05d}.pt"
            payload = backend.runtime.checkpoint_payload(metadata={
                "phase": "v911_xiaohongshu_dual_faceid_sft", "scene_kind": "dual",
                "completed_updates": update, "parent": config.initialization,
                "init_sha256": initialization["sha256"], "validation_failures": failures,
            })
            for name, value in payload["state_dict"].items():
                if not name.startswith("faceid_adapter.") and not same_state(value, saved["state_dict"][name]):
                    raise RuntimeError(f"Unexpected frozen parameter change: {name}")
            save_new(path, payload, tensor=True)
            if not failures:
                accepted.append((metrics["worst_person_identity"], metrics["identity"], path, update))

    if args.preflight:
        save_new(args.out / "preflight.json", {"completed_updates": args.updates, "initialization": initialization})
        return
    if not accepted:
        save_new(args.out / "blocked.json", {"reason": "no checkpoint passed dual FaceID validation", "updates": args.updates})
        raise RuntimeError("SFT ended without a gate-approved dual checkpoint")
    _, _, path, update = max(accepted)
    sha = sha256_file(path)
    NativeFullRuntimeV91.from_checkpoint(verified_load(path, sha))
    save_new(args.out / "approved.json", {
        "path": str(path), "sha256": sha, "completed_updates": update, "scene_kind": "dual",
        "validation": str(args.out / "validation" / f"update-{update:05d}.json"), "strict_readback": True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    migration = commands.add_parser("graft")
    for name in ("base", "single-faceid", "out"):
        migration.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-sha", "single-sha"):
        migration.add_argument(f"--{name}", required=True)
    training = commands.add_parser("train")
    for name in ("init", "config", "out", "models"):
        training.add_argument(f"--{name}", type=Path, required=True)
    training.add_argument("--reward-device", default="cuda:1")
    training.add_argument("--updates", type=int, default=1600)
    training.add_argument("--accumulation", type=int, default=4)
    training.add_argument("--lr", type=float, default=2e-5)
    training.add_argument("--prefetch-script", type=Path)
    training.add_argument("--preflight", action="store_true", help="Run gradient checks without issuing an RL approval")
    args = parser.parse_args()
    if args.action == "train" and (args.updates < 1 or args.accumulation < 1 or args.lr <= 0):
        parser.error("Updates, accumulation, and learning rate must be positive")
    (graft if args.action == "graft" else train)(args)


if __name__ == "__main__":
    main()
