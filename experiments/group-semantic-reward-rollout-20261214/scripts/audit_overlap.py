"""Three-way paired CPU replay on committed groups. No sampling or judge calls."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from audit_three import audit
from replay_anatomy import gradients, read, region_directions, replay
from src.pose_control.qwen21_semantic_rl.advantage import global_advantages
from src.pose_control.qwen21_semantic_rl.anatomy_gate import gate_batch
from src.pose_control.qwen21_semantic_rl.config import load_config, sha256_bytes
from src.pose_control.qwen21_semantic_rl.local_signals import (
    adjust_pose, endpoint_misses, face_fallback, hand_fallback,
)
from src.pose_control.qwen21_semantic_rl.spatial_rl import _check_pilot_transition, _has_hand_signal
from src.pose_control.qwen21_semantic_rl.study_pose import _target_poses


def evaluate(phase, folder, step, metadata, baseline):
    cfg = load_config(phase / "config.json")
    meta = read(folder / "credit.json")
    assert cfg.signature() == meta["config_signature"]
    assert sha256_bytes((folder / "credit.pt").read_bytes()) == meta["credit_sha256"]
    tensors = torch.load(folder / "credit.pt", map_location="cpu", weights_only=True)
    raw = [torch.load(folder / f"{i:04d}/masks.pt", weights_only=True, map_location="cpu") for i in range(8)]
    names = meta["region_ids"]
    assert all(m["region_ids"] == names for m in raw)
    masks = torch.stack([m["token_masks"] for m in raw])
    details, stats = meta["candidates"], meta["region_statistics"]
    hw = tuple(meta["hw"])
    manifest = read(phase.parent / "conditions" / folder.name / "manifest.json")
    assert manifest["pose_backend"] == "sdpose" and manifest["groups"][0]["group_id"] == folder.name
    targets = _target_poses(manifest["groups"][0]["target_people"], hw)
    ids = read(folder / "judge_results/reward.json")["ordered_anonymous_ids"]
    evidence = dict(ordered_ids=ids, failures=metadata["failures"], count_guard=metadata["count_guard"])
    adv = torch.tensor(meta["advantage"])
    if not baseline:
        cfg.rl.severe_candidate_gate = cfg.rl.preserve_local_direction = cfg.rl.face_identity_fallback = True
        cfg.rl.count_penalty_floor, cfg.rl.endpoint_weight = .03, .5
        for item in details:
            adjust_pose(item["global_rewards"], item["global_details"], targets,
                        item["pose_detections"]["people"], hw, cfg.rl.endpoint_weight)
        face_fallback(names, details, masks, tensors["scores"], adv, stats, evidence, cfg.region)
    else:
        for j, name in enumerate(names):
            if stats["active_regions"][j]:
                masks[:, j] = tensors["masks"][:, j]
    evidence["endpoint_misses"] = endpoint_misses(details, ids)
    whole, _ = global_advantages([[item["global_rewards"] for item in details]], cfg.rl.global_weights)
    result = dict(step=step, group=folder.name, severe=list(evidence["failures"]))
    for mode in ("before", "overlap_only", "both"):
        cfg.rl.neutralize_overlap = mode != "before"
        cfg.rl.hand_gesture_fallback = mode == "both"
        cfg.validate()
        if cfg.rl.hand_gesture_fallback:
            hand_fallback(names, details, masks, tensors["scores"], adv, stats, evidence,
                          cfg.region, targets, hw)
            result["fallback"] = stats["hand_gesture_fallback"]
        tensors["masks"] = masks * torch.tensor(stats["active_regions"])[None, :, None]
        batch = SimpleNamespace(region_ids=names, advantages=adv, global_advantage=whole[0])
        gate = gate_batch(batch, evidence)
        if baseline and mode == "before":
            assert gate["global_after"] == metadata["global_after"]
            assert gate["regional_after"] == metadata["regional_after"]
        diag = {}
        rows = []
        if not gate["skip"]:
            grad = gradients(batch, tensors, cfg, step, diag)
            batch.masks = tensors["masks"]
            batch.severe_tokens = tensors["severe_tokens"]
            batch.severe_regions = tensors["severe_regions"]
            assert _has_hand_signal(batch, cfg.rl, step - 1)
            rows = region_directions(batch, tensors, ids, grad, diag)
            for row in rows:
                i, j = ids.index(row["cid"]), names.index(row["region"])
                mask = tensors["masks"][i, j]
                protected = tensors["severe_tokens"][i]
                row["outside_protection"] = float((-grad[i] * mask).masked_fill(protected, 0.).sum())
                row["outside_reversed_tokens"] = int(((grad[i] * mask * row["local"] > 0) & ~protected).sum())
                row["effective_area"] = float(diag["effective_areas"][i, j])
                if mode != "before":
                    assert row["outside_reversed_tokens"] == 0, row
                    if row["descent"] == 0:
                        assert row["effective_area"] == 0, row
            for i, cid in enumerate(ids):
                if cid in evidence["failures"]:
                    assert not (grad[i] < 0).any()
            if mode == "before":
                old_grad = grad
            else:
                for i, cid in enumerate(ids):
                    if cid in evidence["failures"]:
                        assert torch.equal(old_grad[i], grad[i])
        result[mode] = dict(signature=cfg.signature(), skip=gate["skip"], regions=len(rows),
                            opposed=sum(r["opposite_tokens"] for r in rows),
                            outside_opposed=sum(r["outside_reversed_tokens"] for r in rows),
                            reversed=[r for r in rows if r["local"] * r["descent"] < 0],
                            neutral=[r for r in rows if r["descent"] == 0],
                            disputed=diag["disputed_tokens"].tolist() if diag else [],
                            directions=rows)
    if baseline:
        _check_pilot_transition(load_config(phase / "config.json"), cfg, hand_rewards=True)
    return result


def main(root):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    chain = audit(root)
    assert chain[-1]["output_sha"] == "fba0b2338a84a499808b1a85b49858cc25e2a204693f65ebce4f426a2f6110ac"
    checkpoint = Path(read(root / "plan.json")["resume"])
    expected = read(checkpoint / ".commit.json")["commit_sha256"]
    results = []
    for step in range(5, 0, -1):
        row, parent = replay(checkpoint, step, expected)
        phase = checkpoint.parent
        folder = phase / f"batch-{row['batch']:04d}" / row["group"]
        results.insert(0, evaluate(phase, folder, step, row, False))
        checkpoint, expected = Path(parent["path"]), parent["commit_sha256"]
    phase = root / "to-08"
    for row in chain:
        folder = phase / f"batch-{row['index']:04d}"
        gate = read(folder / "global_advantages.json")["severe_candidate_gate"]
        results.append(evaluate(phase, folder / row["group"], row["output_step"], gate, True))
    assert len(results) == 8 and sum(len(r["before"]["reversed"]) for r in results) == 3
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
