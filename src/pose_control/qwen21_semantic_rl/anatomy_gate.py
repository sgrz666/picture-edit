"""Whole-candidate guard applied once, after group normalization and before PPO."""
import json

import torch

from .config import sha256_bytes
from .judge.group_reward.response_validator import is_severe_region_row


HARD_REASON = "all_severe_anatomy"


def diagnosis(response, ordered_ids, size):
    rows = response["candidates"]
    by_id = {row["candidate_id"]: row for row in rows}
    if (len(rows) != size or len(by_id) != size or len(ordered_ids) != size
            or set(ordered_ids) != set(by_id)):
        raise ValueError("Invalid anatomy candidate mapping")
    failures = {}
    for cid in ordered_ids:
        row = by_id[cid]
        anatomy = row["anatomy_diagnosis"]["severe_anatomy_defect"]
        count = row["preservation"]["person_count_correct"]
        if type(anatomy) is not bool or type(count) is not bool:
            raise ValueError("Missing validated anatomy or person count")
        reasons = []
        if anatomy:
            reasons.append("severe_anatomy")
        if not count:
            reasons.append("wrong_person_count")
        reasons.extend(r["region_id"] for r in row["regions"]
                       if r["body_part"] == "body" and r["evaluable"] and is_severe_region_row(r))
        if reasons:
            failures[cid] = reasons
    return {"ordered_ids": list(ordered_ids), "failures": failures}


def count_guard(evidence, rewards, floor):
    """Use absolute SDPose and judge decisions even if GDPO guarded a constant count."""
    ids = evidence["ordered_ids"]
    failures = {cid: list(reasons) for cid, reasons in evidence["failures"].items()}
    confirmed, disputed, detector_errors, judge_errors = [], [], [], []
    for cid, row in zip(ids, rewards, strict=True):
        score = row.get("person_count")
        if type(score) not in (float, int) or score not in (0, 1):
            raise ValueError("Dual count guard requires a binary SDPose reward for each candidate")
        wrong = "wrong_person_count" in failures.get(cid, ())
        if wrong:
            judge_errors.append(cid)
        if score == 0:
            detector_errors.append(cid)
            failures.setdefault(cid, []).append("sdpose_wrong_person_count")
        if wrong and score == 0:
            confirmed.append(cid)
        elif wrong != (score == 0):
            disputed.append(cid)
    return dict(ordered_ids=ids, failures=failures, count_guard=dict(
        sdpose_errors=detector_errors, judge_errors=judge_errors, confirmed=confirmed,
        disputed=disputed, floor=floor, all_wrong=len(confirmed) == len(ids)))


def gate_batch(batch, evidence):
    """Keep raw credit artifacts intact. Never recenter after removing positive terms."""
    ids, failed = evidence["ordered_ids"], evidence["failures"]
    regional, whole = batch.advantages, batch.global_advantage
    if regional.shape[0] != len(ids) or whole.shape != (len(ids),):
        raise ValueError("Unaligned anatomy gate inputs")
    bad = torch.tensor([cid in failed for cid in ids], device=regional.device)
    batch.advantages = torch.where(bad[:, None], regional.clamp_max(0), regional)
    batch.global_advantage = torch.where(bad, whole.clamp_max(0), whole)
    if evidence.get("endpoint_misses"):
        miss = torch.tensor([cid in evidence["endpoint_misses"] for cid in ids], device=whole.device)
        batch.global_advantage = torch.where(miss, batch.global_advantage.clamp_max(0), batch.global_advantage)
    skip = bool(bad.all())
    guard = evidence.get("count_guard")
    if guard and not skip:
        # Preserve stronger penalties. Do not manufacture a ranking among all-wrong candidates.
        confirmed = torch.tensor([cid in guard["confirmed"] for cid in ids], device=whole.device)
        batch.global_advantage = torch.where(
            confirmed, whole.clamp_max(-guard["floor"]), batch.global_advantage)
    return dict(**evidence, skip=skip, global_before=whole.tolist(),
                global_after=batch.global_advantage.tolist(), regional_after=batch.advantages.tolist())


def hard_record(directory, *, policy, step, skipped, index, tokens, size, signature, count_floor=None):
    """Bind a completed skip to its validated response, policy and original group order."""
    hashes = {}

    def read(name):
        raw = (directory / name).read_bytes()
        hashes[name] = sha256_bytes(raw)
        return json.loads(raw)

    credit = read("credit.json")
    reward = read("judge_results/reward.json")
    metrics = read("judge_results/metrics.json")
    response = read("judge_results/response_validated.json")
    if (any(d["group_id"] != directory.name or d["policy_version"] != policy
            for d in (credit, reward, metrics)) or credit["config_signature"] != signature
            or metrics["status"] != "ok" or type(tokens) is not int or tokens < 0):
        raise ValueError("Unverified difficult-group evidence")
    evidence = diagnosis(response, reward["ordered_anonymous_ids"], size)
    if count_floor is not None and read("judge_workspace/manifest.json")["person_count"] == 2:
        evidence = count_guard(evidence, reward["global_rewards"], count_floor)
    if len(evidence["failures"]) != size:
        raise ValueError("Expected a fully severe group")
    used = metrics["total_usage"].get("total_tokens", 0)
    if type(used) is not int or not 0 <= used <= tokens:
        raise ValueError("Inconsistent difficult-group token accounting")
    return dict(reason=HARD_REASON, group_id=directory.name, policy=policy, step=step,
                skipped_before=skipped, batch_index=index, config_signature=signature,
                tokens_before=tokens-used, tokens_after=tokens, usage=metrics["total_usage"],
                evidence_sha256=hashes, **evidence)
