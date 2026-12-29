"""Audit historical hand NFT signals. CPU fixtures by default, read-only archives with --sg.

No image uploads, inference, model loading, training or result files. The V2
comparison replays saved statistics. It is not an on-policy update.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys
import tarfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.audit import audit_hand_quality_judges as old
from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec, sha256_json
from src.pose_control.qwen21_semantic_rl.nft_regions import RegionScores, prepare_regions
from src.pose_control.qwen21_semantic_rl.spatial_nft import spatial_nft_loss
from src.pose_control.qwen21_semantic_rl import study_pose

ROOT = "人脸手部空间强化学习五组消融-20261220"
RUN = f"{ROOT}/phase1-run-20261221T0825Z"
POOL = f"{ROOT}/phase1-data-20261221T0350Z"
ARM = f"{RUN}/output/C_仅手部NFT有保护"
FIRST = f"{RUN}/Rollout数据池/首轮共享/attempt-0000/author4_pair_164_6829aee9"
PARENT = "010651a26fc60bd0e6dcd4b95dbf883b45a5177800273f8816b8d595344ff388"
CHILD = "acf188325a7a544cd303a44d02372aef444ed1846c91415bc14882d73e14d9da"
PINS = {
    f"{POOL}/pool.json": "2073635bb6d33e8155e4e7dc89708d0493cc7416c2c9eea44b174f3e4ff79ea2",
    f"{RUN}/configs/C.json": "80823f6106e15399d39bfa53e9f5429d84d8e291dd7336fb0d6de874ab0a1293",
    f"{RUN}/Rollout数据池/index.jsonl": "c3e84b9680df97e6766238893a4234f1d64372c22647ebbc1589eb0a9afa6fcb",
    f"{RUN}/output/A_空间GRPO脸手联合基线/updates.jsonl": "1254e2febbaf965e50917608ab015f57b5752cf7b19ae6c0b64769a37d2bc77a",
    f"{RUN}/output/B_仅人脸NFT有保护/updates.jsonl": "5417649b8a859c422cf759d32ae039d2798aa23f1b91453f51ac05d8ceefb532",
    f"{RUN}/output/D_脸手联合NFT有保护/updates.jsonl": "f4570136cfaa6f138d00c161695fec359f72cf7159eaaad12409dda60bffd2b1",
    f"{RUN}/output/E_脸手联合NFT无保护/updates.jsonl": "ea26730a0b256440bbe42f09ed40b450426bf835a8d01143ea2cb9bd0bcbf532",
    f"{ARM}/arm_state.json": "f44fcccb54ef7e92219e4469fe1419391abf3efdda31aea8d4b46f5a52d0bbf3",
    f"{ARM}/updates.jsonl": "56fead473bbc5ce82af601f495431b774315d4b2fe2f0f099c97b6e5caba4307",
    f"{RUN}/evaluation/U05_validation/eval.json": "0c30441f17dba57ffbad09696d4371735f12d88865dd64970c8c459d6ee1f5a0",
    f"{RUN}/evaluation/U05_regression/eval.json": "db533e2f1fdba56ec1eb70eeb2d1ce3af7418f820b843528e16fdc5e483bf271",
    f"{FIRST}/bank.commit.json": "abaf109f44752e3a7b0072170fff47804d3dd79e179a2c47f28ca26ff7ab2bb3",
    old.ARM_DATA: "cc16c8d70ad8026d06daadc8b295f4a5cf22ff4a9c898ff31f5366b9e3cd8b98",
    old.V2_REF: "29619c3c00785741acbf871eca1065f50cb05a1bae3104b58889192a9fbc3bd5",
    old.MAPPING: "1f789cce8818395085a81a53c1253dc433f13a593cf8c5b0ea2a638cc1366cea",
}
for task, pin in zip(old.TASKS, (
    "86bc23e5bd20ba6dfbae7f74558944d28c02c90f1ae6031d87824b77b47d113e",
    "b2694cbd6e5a7c5a424f0bf0e93a0f168f385107476b57c74e5ae302d7917776",
    "1f8c23fcd4b4d7dc664fdb7c474fc193e238919981b4a28eafa44f779bba4c19",
    "300226ab3aecaab3b039a6e23f620d15b510c16229f484acaf4aaa2abbba0c76",
    "f3df11f0eeb1e0155b5dedd757ca1741492d6f78c412ebf3c65d32a909a205d2",
), strict=True):
    PINS[f"{old.V2}/dataset/{task}/specialist_signals.json"] = pin


def fixtures():
    """Test the real routing/loss and a linear rank-one branch, without touching Qwen."""
    seeds = (1, 2)
    ids = ("p1:face", "p1:right_hand", "p1_p2:interaction")
    mask = torch.tensor([[[1., 0., 0., 0.], [0., 1., 1., 0.], [0., 0., 1., 1.]]]).repeat(2, 1, 1)
    scores = RegionScores(seeds, ids, mask, torch.tensor([[1., 1., -1.], [1., 0., 1.]]))
    local = prepare_regions(scores, seeds, torch.ones(4), "C")
    default = prepare_regions(scores, seeds, torch.ones(4), "D")
    torch.testing.assert_close(local.weights, torch.tensor([[0., .8, .2], [0., 0., 0.]]))
    old.require(not local.masks[0, :, 2].any(), "Opposite advantages must not share the same token")

    # One active hand token and one unrelated token. The shared linear map sees both.
    x = torch.tensor([[[1.], [2.]]])
    b = torch.zeros((), requires_grad=True)
    v = x * b
    zero = torch.zeros_like(v)
    one = torch.ones((1, 1))
    loss = spatial_nft_loss(v, zero, zero, x, zero, .5, torch.tensor([[[1., 0.]]]), one, one,
                            torch.ones((1, 2)), preserve=1e-4)["loss"]
    dv, db = torch.autograd.grad(loss, (v, b))
    old.require(dv[0, 1] == 0 and db != 0, "Unexpected local gradient")
    # Directional derivative, not an optimizer update.
    direction = -db * x

    # For ordinary additive LoRA, concatenate scaled B factors and stack A
    # factors. This representation is relative to the parent, not the base.
    generator = torch.Generator().manual_seed(42)
    a0, a1 = torch.randn(2, 32, 96, generator=generator, dtype=torch.float64)
    b0, b1 = torch.randn(2, 80, 32, generator=generator, dtype=torch.float64)
    delta = torch.cat((b1, -b0), 1) @ torch.cat((a1, a0), 0)
    torch.testing.assert_close(b0 @ a0 + delta, b1 @ a1)
    return dict(hand_scope=local.weights.tolist(), joint_local_scope=default.weights.tolist(),
                output_gradient=dv.flatten().tolist(), shared_direction=direction.flatten().tolist(),
                rank64_delta_max_error=(b0 @ a0 + delta - b1 @ a1).abs().max().item())


def archived(pins):
    """Read fixed JSON files only, in memory. Dynamic names come from a pinned pool."""
    for path in pins:
        old.require(re.fullmatch(r"[\w./-]+", path) and ".." not in path and not path.startswith("/"), path)
    data = old.ssh_read("tar -czf - -- " + " ".join(pins))
    result = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as stream:
        for key, digest in pins.items():
            item = stream.getmember(key)
            old.require(item.isfile(), key)
            raw = stream.extractfile(item).read()
            if digest.startswith("commit:"):
                record = json.loads(raw)
                old.require(record.pop("sha256") == sha256_json(record) == digest[7:]
                            and record["status"] == "eligible" and record["schema"] == "face_hand_bank_v1",
                            "Rollout record mismatch")
            else:
                old.pinned(raw, digest)
            result[key] = [json.loads(line) for line in raw.splitlines()] if key.endswith(".jsonl") else json.loads(raw)
    return result


def coverage(rows, region):
    pins = {f"{POOL}/conditions/{row['id']}/manifest.json": row["manifest_sha"] for row in rows}
    old.require(len(pins) == len(rows) == 100, "Training pool changed")
    manifests = archived(pins)
    counts = Counter()
    for r in rows:
        item = manifests[f"{POOL}/conditions/{r['id']}/manifest.json"]
        ev, hw = item["evaluator"], tuple(item["hw"])
        old.require((item["pose_backend"], ev["estimator"], ev["detector"], ev["slot_layout"],
                     ev["score_threshold"], ev["person_order"]) ==
                    ("sdpose", "SDPose-Wholebody", "YOLO11x", "geometry", .30, "target_left_to_right"),
                    "Unexpected evaluator")
        group, = item["groups"]
        old.require(group["group_id"] == r["id"], "Training ID mismatch")
        poses = study_pose._target_poses(group["target_people"], hw)
        hands = [study_pose._bind_hands(pose, region) for pose in poses]
        slots = {f"p{i}:{side}" for i, hand in enumerate(hands, 1) for side in hand}
        kept = {slot for slot, h in r["hand_details"].items() if h["continuous"]}
        old.require(slots == r["hand_details"].keys() and len(kept) == r["measurable_hands"], "Slot mismatch")
        pairs = study_pose._interaction_pairs(poses, hands, distance_limit=region.interaction_proximity_ratio * math.hypot(*hw))
        old.require(bool(pairs) == r["has_interaction_anchor"], "Wrist anchor mismatch")
        both = [(a, b) for a, b in pairs if f"p1:{a}" in kept and f"p2:{b}" in kept]
        counts.update(dict(tasks=1, any_hand=int(bool(slots)), slots=len(slots), continuous_slots=len(kept),
                           any_continuous=int(bool(kept)), near_wrist=int(bool(pairs)), multiple=int(len(pairs) > 1),
                           interaction_eligible=int("interaction" in r["eligible"]), both_ok=int(bool(both)),
                           pairs_ok=len(both), full=int(r["shot"] == "full"),
                           full_with_continuous=int(r["shot"] == "full" and bool(kept))))
    return counts

def paired_eval(ev, commit):
    old.require(ev["steps"] == 40 and not ev["judge_applied"] and ev["evaluator"]["pose_backend"] == "sdpose",
                "Evaluation changed")
    parent, child = (ev["policies"][name]["lora"] for name in ("parent", "C"))
    old.require(parent["sha256"] == child["checkpoint"]["initialization"]["sha256"] == PARENT
                and child["sha256"] == CHILD and child["checkpoint"]["commit_sha256"] == commit, "Policy mismatch")
    measurements = []
    for row in ev["groups"]:
        a, b = (row["arms"][code] for code in ("parent", "C"))
        for code, arm in (("parent", a), ("C", b)):
            trace = arm["sampler"]
            old.require(trace["policy_version"] == ev["policies"][code]["policy_version"]
                        and trace["steps"] == 40 and trace["sampler"] == "custom_euler", "Trace mismatch")
        for key in ("condition_sha256", "initial_noise_sha256", "schedule", "seed", "canvas_id"):
            source = (a, b) if key == "canvas_id" else (a["sampler"], b["sampler"])
            old.require(source[0][key] == source[1][key], f"Unpaired {key}")
        measurements.append((a["metrics"], b["metrics"]))
    result = {}
    for m in ("hands_gesture", "hands_placement", "target_hand_structure", "identity_cosine", "pose_oks", "background"):
        pairs = [(a[m], b[m]) for a, b in measurements if a[m] is not None and b[m] is not None]
        if pairs:
            result[m] = dict(paired=len(pairs), parent=mean(a for a, b in pairs), hand=mean(b for a, b in pairs),
                             win=sum(b > a for a, b in pairs), loss=sum(b < a for a, b in pairs))
    return result


def all_updates(data):
    index = data[f"{RUN}/Rollout数据池/index.jsonl"]
    prefix = old.REMOTE + "/"
    by_id = {item["sha256"]: item["path"].removeprefix(prefix) for item in index if item["status"] == "eligible"}
    old.require(len(by_id) == 31 and all(p.startswith(f"{RUN}/Rollout数据池/") for p in by_id.values()),
                "Unexpected rollout index")
    commits = archived({f"{path}/bank.commit.json": "commit:" + k for k, path in by_id.items()})
    credits = archived({f"{p}/credit.json": commits[f"{p}/bank.commit.json"]["files"]["credit.json"]
                        for p in by_id.values()})
    updates = [row for k, batch in data.items() if k.endswith("/updates.jsonl") for row in batch]
    old.require(all(row["accepted"] and row["bank_dir"] == prefix + by_id[row["bank_sha256"]] for row in updates)
                and {r["bank_sha256"] for r in updates} == by_id.keys(), "Bank usage mismatch")
    result = {"attempts": Counter(item["status"] for item in index),
              "accepted_by_arm": Counter(r["arm"] for r in updates), "distinct_groups": len(by_id),
              "distinct_conditions": len({r["condition_sha256"] for r in credits.values()})}
    for scope in ("ACDE", "CDE"):
        # The five arms shared the first bank. Count that group once, and do
        # not combine magnitudes from distinct algorithms or local budgets.
        unique = {r["bank_sha256"]: r for r in updates if r["arm"] in scope}
        summary = Counter(banks=len(unique))
        for k, row in unique.items():
            credit = credits[by_id[k] + "/credit.json"]
            ids = row["regions"]
            old.require(credit["region_ids"] == ids and credit["group_id"] == row["group_id"]
                        and len(row["transitions"]) == len(credit["advantage"]) == 8, "Region binding mismatch")
            for i, name in enumerate(ids):
                if not name.endswith(("_hand", ":interaction")):
                    continue
                counts = credit["region_statistics"]["face_hand"][name]
                active = sum(abs(v[i]) > 1e-6 for v in credit["advantage"])
                used = sum(t["weights"][i] > 0 for t in row["transitions"])
                if name.endswith("_hand"):
                    summary.update(slots=1, active_slots=int(active > 0), hand_adv=active, hand_used=used,
                                   active_without_topology=int(active > 0 and not counts["per_channel"]["topology"]["active"]))
                    continue
                reasons = Counter(r["region_eligibility"][name] for r in credit["candidates"])
                summary.update(interaction_banks=1, missing_evidence=reasons["no_contact_evidence"],
                               judged=counts["valid_counts"][0], interaction_adv=active, interaction_used=used,
                               nonzero_interaction_gradient=int(row["gradients"]["norms"].get(name, 0) > 0))
        result[scope] = summary
    return result


def ablate_c1(data, labels):
    """Reconstruct the historical C1 absolute terms before the final region gate."""
    archive = data[old.ARM_DATA]
    weights = dict(topology=.30, wrist=.20, shape=.20, texture=.10, gesture=.20)
    result = {k: Counter() for k in (*weights, "visual", "R0", "R2")}
    examples = {}
    positive_checks = {key: Counter() for key in ("all", "fusion", "below_two")}
    for i, task in enumerate(old.TASKS, 1):
        per_image = archive["arms"]["C1"][task]["per_cand"]
        gap = labels[f"Task_{i:03}"]["finger_separation"]
        signals = data[f"{old.V2}/dataset/{task}/specialist_signals.json"]["by_cid"]
        for slot, channel in archive["fusion"]["C1"][task].items():
            if not slot.endswith("_hand"):
                continue
            stats = channel["channel_stats"]
            scores = {}
            for cid, record in per_image.items():
                h = record[slot]
                if not h["evaluable"] or (h["confidence"] or 0) < .5 or h["expected_score"] is None:
                    continue
                terms = {**h["attributes_01"], "gesture": signals[cid]["hand_gesture_01"].get(slot)}
                parts = {k: weights[k] * (terms[k] - v["mean"]) / v["std"]
                         if v["active"] and terms.get(k) is not None else 0. for k, v in stats.items()}
                total = sum(parts.values()) if any(v["active"] for k, v in stats.items() if k != "gesture") else 0.
                old.require(abs(total - channel["a_absolute"][cid]) < 1e-6, "Unexpected C1 absolute score")
                schemes = channel["schemes"]
                r0 = schemes["R0_100_0"]["after_gate"][cid]
                r2 = schemes["R2_70_30"]["after_gate"][cid]
                scores[cid] = dict(**terms, visual=total - parts["gesture"], R0=r0, R2=r2)
                if r0 > 1e-6:
                    label = gap[f"{cid}_{slot}"]
                    kind = "gap" if label in old.POS else "ordinary" if label in old.NEG else "unclear"
                    positive_checks["all"][kind] += 1
                    if h["diagnosis"]["fused_or_merged"] is True:
                        positive_checks["fusion"][kind] += 1
                    if h["expected_score"] < 2:
                        positive_checks["below_two"][kind] += 1
                    if kind == "gap":
                        examples[f"Task_{i:03}/{cid}/{slot}"] = dict(parts=parts, R0=r0)
            for bad in per_image:
                if gap[f"{bad}_{slot}"] not in old.POS:
                    continue
                for good in per_image:
                    if gap[f"{good}_{slot}"] not in old.NEG:
                        continue
                    for name, counts in result.items():
                        x = scores.get(bad, {}).get(name)
                        y = scores.get(good, {}).get(name)
                        if x is None or y is None:
                            counts["missing"] += 1
                        else:
                            counts["right" if x < y - 1e-6 else "wrong" if x > y + 1e-6 else "tie"] += 1
    return dict(pairwise=result, positive_on_gap=examples, positive_checks=positive_checks)


def judge_replay(data):
    # Match archived images and crops to V3; never upload or rescore them.
    old.common_inputs(data[old.MAPPING]["by_anon_id"])
    labels = json.loads(old.pinned((old.EXP / old.V3 / "data/v3_blind_visual_reference.json")
                                  .read_bytes().replace(b"\r\n", b"\n"),
                                  "3679d8fb9e9bc91a0c7ba400577f310067a9c92553268eb708dca6a8e2d286b4"))["tasks"]
    archive = data[old.ARM_DATA]
    result = {}
    hits = {}
    for arm in ("A1", "B1", "C1"):
        stats = Counter()
        hits[arm] = set()
        for i, task in enumerate(old.TASKS, 1):
            groups = archive["arms"][arm][task]["per_cand"]
            gap = labels[f"Task_{i:03}"]["finger_separation"]
            for key, truth in data[old.V2_REF][task]["hands"].items():
                cid, slot = key.split("_", 1)
                row = groups[cid][slot]
                raw = row["expected_score"]
                flag = row["is_severe"] or (raw is not None and raw <= 1.)
                r0 = archive["fusion"][arm][task][slot]["schemes"]["R0_100_0"]["after_gate"][cid]
                stats["slots"] += 1
                if truth["is_severe_deformity"]:
                    if flag:
                        hits[arm].add((task, key))
                    stats["v2_severe"] += 1
                    stats["v2_hit"] += int(flag)
                    stats["v2_positive_adv"] += int(r0 > 1e-6)
                    stats["v2_negative_adv"] += int(r0 < -1e-6)
                else:
                    stats["v2_other_alert"] += int(flag)
                if gap[key] not in old.POS:
                    continue
                stats["v3_gap"] += 1
                stats["v3_gap_positive_adv"] += int(r0 > 1e-6)
                for other, candidate in groups.items():
                    if gap[f"{other}_{slot}"] not in old.NEG:
                        continue
                    control = candidate[slot]
                    if any(not h["evaluable"] or (h["confidence"] or 0) < .5 or h["expected_score"] is None
                           for h in (row, control)):
                        stats["missing"] += 1
                    else:
                        diff = control["expected_score"] - raw
                        stats["right" if diff > 0 else "wrong" if diff < 0 else "tie"] += 1
        result[arm] = stats
    result["c1_terms"] = ablate_c1(data, labels)
    result["c1_hits_missed_if_filtered_by_a1"] = len(hits["C1"] - hits["A1"])
    task = "T2_open_palm_bouquet_164"
    result["c1_bouquet_C01"] = {
        s: dict(expected=archive["arms"]["C1"][task]["per_cand"]["C01"][s]["expected_score"],
                offline_r0=archive["fusion"]["C1"][task][s]["schemes"]["R0_100_0"]["after_gate"]["C01"])
        for s in ("p1:left_hand", "p1:right_hand")
    }
    return result


def historical():
    data = archived(PINS)
    updates, state = data[f"{ARM}/updates.jsonl"], data[f"{ARM}/arm_state.json"]
    config = data[f"{RUN}/configs/C.json"]
    old.require(config["lora"]["init_sha256"] == PARENT and config["face_hand"]["arm"] == "C"
                and config["face_hand"]["algorithm"] == "spatial_nft", "Arm mismatch")
    old.require([r["bank_sha256"] for r in updates] == state["consumed_banks"]
                and all(r["accepted"] and r["arm"] == "C" and len(r["transitions"]) == 8
                        for r in updates), "Update history mismatch")
    interaction = "p1_p2:interaction"
    flow = Counter()
    for row in updates:
        names = row["regions"]
        flow["interaction_present"] += int(interaction in names)
        flow["interaction_gradient"] += int(row["gradients"]["norms"].get(interaction, 0) > 0)
        for t in row["transitions"]:
            w = dict(zip(names, t["weights"], strict=True))
            flow["candidates"] += 1
            flow["hand_slots"] += sum(v > 0 for k, v in w.items() if k.endswith("_hand"))
            flow["interaction_candidates"] += int(w.get(interaction, 0) > 0)
            flow["active"] += int(any(v > 0 for v in w.values()))
            old.require(all(not v for k, v in w.items() if k.endswith(":face")), "Face received direct credit")
    bank = data[f"{FIRST}/bank.commit.json"]
    old.require(bank["sha256"] == updates[0]["bank_sha256"], "First bank changed")
    credit_key = f"{FIRST}/credit.json"
    credit = archived({credit_key: bank["files"]["credit.json"]})[credit_key]
    j = credit["anatomy"]["ordered_ids"].index("C01")
    cid = credit["candidates"][j]["critique"]["data"]["group_candidate_id"]
    image_hash = bank["files"][f"judge_workspace/candidates/{cid}/full.png"]
    old.require(cid == "C01" and credit["region_ids"] == updates[0]["regions"] and
                any(v["input_kind"] == "full" and v["task_id"] == "Task_002" and v["candidate_id"] == cid
                    and v["png_sha256"] == image_hash for v in data[old.MAPPING]["by_anon_id"].values()),
                "Bouquet mismatch")
    trans, = (t for t in updates[0]["transitions"] if t["candidate"] == j)
    detail = {k: dict(advantage=a, weight=w) for k, a, w in
              zip(credit["region_ids"], credit["advantage"][j], trans["weights"], strict=True)
              if k in ("p1:left_hand", "p1:right_hand", interaction)}
    return dict(coverage=coverage(data[f"{POOL}/pool.json"]["train"], RegionConfigSpec(**config["region"])),
                updates=len(updates), halt_reason=state["halt_reason"], credit=flow, bouquet_C01=detail,
                judges=judge_replay(data), five_arms=all_updates(data),
                **{split: paired_eval(data[f"{RUN}/evaluation/U05_{split}/eval.json"], state["last_commit_sha256"])
                   for split in ("validation", "regression")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sg", action="store_true", help="Read locked U05, training-pool and Gemini archives over SSH")
    parser.add_argument("--repairs", action="store_true", help="Also run offline Spatial NFT repair & A1/C1 verification (requires --sg)")
    args = parser.parse_args()
    output = {"cpu": fixtures()}
    if args.sg:
        output["historical"] = historical()
        if args.repairs:
            from scripts.audit.audit_spatial_nft_repairs import run_repair_audit
            output["repairs"] = run_repair_audit()
    print(json.dumps(output, indent=2))
