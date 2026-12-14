"""Content-bound Prompt Bank and deterministic group scheduling."""

import json
from pathlib import Path
import torch
from ..config import sha256_bytes, sha256_json, assert_no_secrets
from ..conditioning import condition_digest
from .templates import prompts, sentences, VERSION, TEMPLATE_SHA
from ..correspondence import mapping_text
from .grounding import grounded, verify_sources
from .captioner import request

MODES = {
    "original_only": "00000000",
    "single_rewrite": "33333333",
    "mixed_2_2_2_2": "00112233",
    "mixed_2_6": "00123456",
}


def schedule(mode, round_index, seed):
    order = MODES[mode]
    if round_index < 0 or not 0 <= seed <= 2**64 - len(order):
        raise ValueError("Invalid schedule")
    return [("P" + order[(i + round_index) % len(order)], seed + i) for i in range(len(order))]


def compile_bank(group, mode, record, *, root=None):
    req = request(group, mode)
    meta = record["captioner"]
    if (
        set(record) != {"request_sha256", "captioner", "description"}
        or record["request_sha256"] != sha256_json(req)
        or set(meta) != {"model", "revision", "backend", "parameters"}
        or not isinstance(meta["parameters"], dict)
        or not all(isinstance(meta[k], str) and meta[k].strip() for k in ("model", "revision", "backend"))
    ):
        raise ValueError("Invalid captioner binding")
    for row in record["description"]["person_mapping"]:
        if row["relation"] != "unknown" and [row["person"], row["other"]] not in req["mapping"]:
            raise ValueError("Unverified source to target mapping")
    verify_sources(group, root)
    sentences(record["description"], mode, req["action_evidence"])
    description, rejected = grounded(record["description"], req)
    description["person_mapping"] = []
    texts = prompts(
        req["original"],
        description,
        mode,
        constraints=[*req["immutable_constraints"], mapping_text(group)],
        facts=req["action_evidence"],
    )
    data = dict(
        schema="prompt-bank-v3",
        rejected_relations=rejected,
        template=VERSION,
        template_sha256=TEMPLATE_SHA,
        request=req,
        record=record,
        prompts={k: dict(text=v, sha256=sha256_bytes(v.encode())) for k, v in texts.items()},
    )
    assert_no_secrets(data, context="prompt bank")
    return dict(data, sha256=sha256_json(data))


def validate(bank, group, mode, *, root=None):
    if bank["record"]["captioner"]["backend"] == "mock":
        raise ValueError("Mock descriptions are test-only")
    if bank != compile_bank(group, mode, bank["record"], root=root):
        raise ValueError("Stale prompt bank or changed inputs")


def load_banks(selected, settings):
    data = json.loads(Path(settings.prompt_bank_path).read_bytes())
    banks = {}
    for group, root, _ in selected:
        key = group["group_id"]
        bank = data[key]
        validate(bank, group, settings.evidence_mode, root=root)
        banks[key] = bank
    return banks


def encode_group(bank, mode, index, seed, encode, policy):
    cache = {}
    conditions = []
    rows = []
    for i, (pid, s) in enumerate(schedule(mode, index, seed)):
        item = bank["prompts"][pid]
        if pid not in cache:
            cond = encode(item["text"])
            if cond.prompt != item["text"] or any(
                cond.condition_sha256 == other.condition_sha256
                or cond.prompt_embeds.data_ptr() == other.prompt_embeds.data_ptr()
                or not torch.equal(cond.reference_latents, other.reference_latents)
                for other in cache.values()
            ):
                raise ValueError("Invalid prompt or visual condition reuse")
            cache[pid] = cond
        cond = cache[pid]
        conditions.append(cond)
        rows.append(
            dict(
                group_id=bank["request"]["group_id"],
                candidate_id=f"{i:04d}",
                prompt_id=pid,
                prompt_sha256=item["sha256"],
                condition_sha256=cond.condition_sha256,
                policy_version=policy,
                seed=s,
                prompt_bank_sha256=bank["sha256"],
            )
        )
    return conditions, rows


def verify_saved(folder, meta, settings):
    bank = json.loads((folder / "prompt_bank.json").read_bytes())
    rows = json.loads((folder / "prompt_assignments.json").read_bytes())
    if (
        bank["sha256"] != sha256_json({k: v for k, v in bank.items() if k != "sha256"})
        or bank["sha256"] != meta["prompt_bank_sha256"]
        or sha256_json(rows) != meta["assignments_sha256"]
        or bank["request"]["evidence_mode"] != settings.evidence_mode
        or len(rows) != 8
    ):
        raise ValueError("Invalid stored Prompt Bank or assignments")
    expected = schedule(settings.mode, meta["schedule_index"], rows[0]["seed"])
    for i, (row, candidate) in enumerate(zip(rows, meta["candidates"], strict=True)):
        pid = row["prompt_id"]
        key = f"{i:04d}"
        info = json.loads((folder / key / "rollout.json").read_bytes())
        cond = info["condition"]
        digest = condition_digest(
            cond["prompt"],
            cond["base_manifest_sha256"],
            cond["target_hw"],
            [(r["role"], r["sha256"], r["token_hw"]) for r in cond["references"]],
            cond["dtype"],
        )
        if (
            digest != row["condition_sha256"]
            or expected[i] != (pid, row["seed"])
            or candidate["candidate"] != key
            or candidate["binding"] != row
            or row["candidate_id"] != key
            or info["prompt_binding"] != row
            or row["prompt_bank_sha256"] != bank["sha256"]
            or row["group_id"] != meta["group_id"]
            or row["policy_version"] != meta["policy_version"]
            or row["seed"] != info["seed"]
            or row["condition_sha256"] != cond["condition_sha256"]
            or bank["prompts"][pid]["text"] != cond["prompt"]
            or row["prompt_sha256"] != sha256_bytes(cond["prompt"].encode())
            or sha256_bytes((folder / key / "trajectory.pt").read_bytes()) != info["trajectory"]["sha256"]
        ):
            raise ValueError("Invalid candidate prompt provenance")
