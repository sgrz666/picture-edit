#!/usr/bin/env python3
"""Convert a frozen FoundHand export and replace only Native V8's Contact Hand branch."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from src.data.canvas_contract import letterbox
from src.evaluation.sdpose import DEFAULT_SCORE_THRESHOLD
from src.pose_control.contact_hand_adapter.conditions import HandCondition
from src.pose_control.contact_hand_adapter.runtime import base_fingerprint, condition_record, load_adapter
from src.pose_control.qwen21_full.native_v8.runtime import CONTACT_PREFIX, NativeFullRuntimeV8
from src.pose_edit.common import sha256_file


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def write_jsonl(path, records):
    with path.open("x", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def checkpoint(record):
    path = Path(record["path"])
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Checkpoint changed: {path}")
    return path


def target_condition(group, values):
    hands = torch.as_tensor(values, dtype=torch.float32)
    if hands.shape != (2, 21, 3):
        raise ValueError("FoundHand requires SDPose left and right Hand21 slots")
    valid = hands[..., 2] >= DEFAULT_SCORE_THRESHOLD
    if not valid.any():
        raise ValueError("The target SDPose hand condition is empty")
    joints = torch.zeros((4, 21, 3), dtype=torch.float32)
    joints[:2] = torch.where(valid[..., None], hands, 0.)
    return HandCondition(letterbox((512, 512), 512), (group, None), joints, joints[..., 2] > 0).validate()


def image_asset(data, row, role):
    asset = row[role]
    blob = asset["bytes"]
    digest = hashlib.sha256(blob).hexdigest()
    if digest != row[f"{role}_sha256"]:
        raise ValueError(f"FoundHand RGB asset changed for {row['id']} {role}")
    extension = Path(asset["path"]).suffix.lower()
    if extension not in (".jpg", ".jpeg", ".png"):
        raise ValueError(f"Unexpected FoundHand RGB asset format {extension}")
    relative = Path("rgb") / f"{digest}{extension}"
    path = data / relative
    if not path.exists():
        with path.open("xb") as handle:
            handle.write(blob)
    return {"path": relative.as_posix(), "sha256": digest}


def prepare(run, pins):
    from dataset_contract import read_export
    import pyarrow.parquet as pq

    source = Path(pins["foundhand"]["run"])
    selection = source / "data/selected-pairs.jsonl"
    pose_plan = source / "pose-plan.jsonl"
    if (sha256_file(selection) != pins["foundhand"]["selection_sha256"]
            or sha256_file(pose_plan) != pins["foundhand"]["pose_plan_sha256"]):
        raise ValueError("The selected FoundHand data changed")
    entries = {row["pair_id"]: row for row in read_jsonl(selection)}
    pose_rows = {record["row"]["pair_id"]: record for record in read_jsonl(pose_plan)}
    data = run / "data"
    data.mkdir()
    (data / "rgb").mkdir()
    (data / "condition").mkdir()
    records, counts = [], Counter()
    split_names = {"train": "train", "validation": "val", "test": "test"}
    for split, trainer_split in split_names.items():
        export, paths = read_export(source / "data" / split, split)
        if (export["pose_backend"] != "sdpose" or export["slot_order"] != "geometry"
                or export["score_threshold"] != DEFAULT_SCORE_THRESHOLD
                or export["condition_columns"] != ["source", "pose"]
                or export["dataset_sha256"] != pins["foundhand"]["dataset_sha256"][split]):
            raise ValueError(f"Changed SDPose or image contract for {split}")
        for path in paths:
            for row in pq.read_table(path).to_pylist():
                info = entries[row["id"]]
                pose = pose_rows[row["id"]]["pose"]
                if (info["export_split"] != split or info["canonical_group"] != row["group"]
                        or pose["estimation"] != "cached_sdpose"
                        or pose["source_sha256"] != info["pose_source_sha256"]):
                    raise ValueError(f"FoundHand lineage disagrees for {row['id']}")
                condition = target_condition(row["group"], pose["joints"])
                shown = [[joint[:2].tolist() if bool(flag) else None for joint, flag in zip(hand, seen)]
                         for hand, seen in zip(condition.joints[:2], condition.visible[:2])]
                if shown != json.loads(row["pose_joints"]):
                    raise ValueError(f"SDPose coordinates disagree with FoundHand B Pose for {row['id']}")
                condition_path = Path("condition") / f"{len(records):05}.pt"
                with (data / condition_path).open("xb") as handle:
                    torch.save(condition_record(condition), handle)
                caption = row["caption"].split(".", 1)[0]
                prompt = (caption.replace("in image 1", "in the reference image")
                          .replace(" shown in image 2", "").replace(" in image 2", "")
                          + ". Preserve the hand identity, skin appearance, lighting, and background of the reference image.")
                records.append({
                    "id": row["id"], "group": row["group"], "split": trainer_split, "mode": "global",
                    "dataset": info["dataset"], "pose_backend": "sdpose", "slot_order": "geometry",
                    "score_threshold": DEFAULT_SCORE_THRESHOLD, "b_sdpose_sha256": pose["source_sha256"],
                    "prompt": prompt, "source_refs": [image_asset(data, row, "source")],
                    "target": image_asset(data, row, "target"),
                    "condition": {"path": condition_path.as_posix(), "sha256": sha256_file(data / condition_path)},
                })
                counts[trainer_split] += 1
                if len(records) % 500 == 0:
                    print(f"Converted {len(records)} FoundHand pairs", flush=True)
    if len(records) != len(entries):
        raise ValueError("Not all frozen FoundHand pairs were converted")
    write_jsonl(data / "manifest.jsonl", records)
    heldout = defaultdict(dict)
    for row in records:
        if row["split"] != "train":
            heldout[row["dataset"]].setdefault(row["group"], row)
    comparisons = [row for groups in heldout.values() for row in list(groups.values())[:4]]
    write_jsonl(data / "comparison.jsonl", comparisons)
    write_json(data / "summary.json", {
        "rows": dict(counts), "comparisons": len(comparisons), "pose_backend": "sdpose",
        "score_threshold": DEFAULT_SCORE_THRESHOLD, "manifest_sha256": sha256_file(data / "manifest.jsonl"),
        "source_selection_sha256": pins["foundhand"]["selection_sha256"], "source_pose_plan_sha256": pins["foundhand"]["pose_plan_sha256"],
    })
    print(f"FoundHand data {dict(counts)}, comparison pairs {len(comparisons)}", flush=True)


def compare_weights(candidate, native, contact):
    if set(candidate) != set(native):
        raise ValueError("Native V8 tensor names changed")
    counts = Counter()
    for name, value in candidate.items():
        if not torch.is_tensor(value):
            continue
        is_contact = name.startswith(CONTACT_PREFIX)
        expected = contact[name.removeprefix(CONTACT_PREFIX)] if is_contact else native[name]
        if value.dtype != expected.dtype or not torch.equal(value, expected):
            raise ValueError(f"Native V8 tensor differs from its intended source: {name}")
        counts["contact_hand" if is_contact else "other_native"] += 1
    return dict(counts)


def audit(run, pins):
    paths = {name: checkpoint(record) for name, record in pins["checkpoints"].items()}
    native = torch.load(paths["native_v8"], map_location="cpu", mmap=True, weights_only=True)
    inherited = torch.load(paths["native_v7"], map_location="cpu", mmap=True, weights_only=True)
    adapter, info = load_adapter(paths["contact_v3"], base_sha=pins["base"]["sha256"])
    runtime = NativeFullRuntimeV8.from_checkpoint(native)
    if runtime.contact_hand_adapter.config != adapter.config or info["step"] != 100:
        raise ValueError("Native V8 and its approved Contact Hand parent disagree")
    for name, value in runtime.state_dict().items():
        if torch.is_tensor(value) and not name.startswith(CONTACT_PREFIX):
            if value.dtype != inherited["state_dict"][name].dtype or not torch.equal(value, inherited["state_dict"][name]):
                raise ValueError(f"V8 no longer matches its Native V7 parent at {name}")
    native_parent = native["metadata"]["inheritance"]["native_parent"]
    if (native_parent["source_sha256"] != pins["checkpoints"]["bilibili20k"]["sha256"]
            or native_parent["new_modules_source_sha256"] != pins["checkpoints"]["dual_v7_192"]["sha256"]):
        raise ValueError("Native V8 pretraining lineage changed")
    inputs = compare_weights(runtime.state_dict(), native["state_dict"], adapter.state_dict())
    if base_fingerprint(pins["base"]["path"]) != pins["base"]["sha256"]:
        raise ValueError("The frozen Qwen model changed")
    write_json(run / "parents-verified.json", {"tensors": inputs, "strict_readback": True, **pins})
    print(f"Native V8 and all parent checkpoints verified: {inputs}", flush=True)


def package(run, pins):
    original_path = checkpoint(pins["checkpoints"]["native_v8"])
    original = torch.load(original_path, map_location="cpu", mmap=True, weights_only=True)
    hand_path = run / "output/contact-hand-foundhand.pt"
    adapter, info = load_adapter(hand_path, base_sha=pins["base"]["sha256"])
    runtime = NativeFullRuntimeV8.from_checkpoint(original)
    if runtime.contact_hand_adapter.config != adapter.config:
        raise ValueError("Expanded Contact Hand training changed the V8 branch configuration")
    runtime.contact_hand_adapter.load_state_dict(adapter.state_dict(), strict=True)
    hand_sha = sha256_file(hand_path)
    metadata = {
        **original["metadata"], "phase": "FoundHand-2D-contact-hand-SFT",
        "native_v8_parent": pins["checkpoints"]["native_v8"],
        "trained_contact_hand": {"path": str(hand_path), "sha256": hand_sha, "updates": info["step"]},
        "foundhand_data": pins["foundhand"],
    }
    output = run / "output/native-v8-foundhand-hand.pt"
    with output.open("xb") as handle:
        torch.save(runtime.checkpoint_payload(metadata=metadata), handle)
    serialized = torch.load(output, map_location="cpu", mmap=True, weights_only=True)
    rebuilt = NativeFullRuntimeV8.from_checkpoint(serialized)
    counts = compare_weights(rebuilt.state_dict(), original["state_dict"], adapter.state_dict())
    if not any(not torch.equal(value, original["state_dict"][name])
               for name, value in serialized["state_dict"].items() if torch.is_tensor(value) and name.startswith(CONTACT_PREFIX)):
        raise ValueError("Contact Hand tensors did not change during training")
    write_json(run / "output/native-v8-verified.json", {
        "native_v8_checkpoint": str(output), "native_v8_sha256": sha256_file(output),
        "native_v8_parent_sha256": pins["checkpoints"]["native_v8"]["sha256"],
        "hand_checkpoint_sha256": hand_sha, "hand_optimizer_updates": info["step"],
        "verified_tensors": counts, "strict_readback": True,
    })
    print(f"Rebuilt Native V8 from FoundHand-trained Contact Hand: {output} {counts}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("data", "audit", "package"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"data": prepare, "audit": audit, "package": package}[args.phase](
        args.run, read_json(args.run / "source/pins.json"))
