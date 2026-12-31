"""Recheck the saved single-GPU results offline. No PyTorch installation needed."""

import argparse
import hashlib
import json
import math
from pathlib import Path

BRANCHES = {"language_model", "vision_tower", "vision_adapter", "vision_projection"}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def read(path):
    return json.loads(path.read_bytes())


def verify_result(root, run):
    pin = (root / "data/bf16-files.json").read_bytes().replace(b"\r\n", b"\n")
    inventory = read(root / "output/inventory.json")
    out = read(run / "result.json")
    require(
        out["lock_sha256"] == hashlib.sha256(pin).hexdigest(), "wrong BF16 inventory"
    )
    require(
        len([x for x in json.loads(pin)["files"] if x["path"].endswith(".safetensors")])
        == 12,
        "missing shards",
    )
    require(out["device_count"] == 1, "not single GPU")
    require(
        out["trainable"]
        == sum(row["lora"] for row in inventory["linears"].values())
        == 65_941_504,
        "LoRA count",
    )
    # The original INT8-only run predates the explicit precision field.
    precision = out.get("base_precision", "int8")
    require(precision in ("bf16", "int8"), "unknown base precision")
    language = inventory["linears"]["language_model"]
    require(language["count"] == 416, "unexpected language model")
    int8 = precision == "int8"
    require(out["int8_linear"] == (416 if int8 else 0), "INT8 coverage")
    if "base_precision" in out:
        expected = {"torch.bfloat16": inventory["params"]}
        if int8:
            expected["torch.bfloat16"] -= language["params"]
            expected["torch.int8"] = language["params"]
        require(out["frozen_by_dtype"] == expected, "wrong base weight storage")
    require(out["frozen_storage_versions_unchanged"], "base changed")
    require(out["replay_loss_exact"] and out["replay_adapter_exact"], "replay failed")
    require(out["steps"][-1]["loss"] == out["replay_loss"], "replay loss")
    require(
        out["deterministic_algorithms"]
        and not out["cudnn_sdpa"]
        and out["cublas_workspace_config"] == ":4096:8",
        "unexpected determinism settings",
    )
    require(
        out["step5_lora_sha256"] == out["replay_lora_sha256"]
        and out["different_elements"] == dict.fromkeys(BRANCHES, 0)
        and out["max_abs_lora_error"] == 0,
        "adapter replay mismatch",
    )
    long = read(run / "long.json")
    require(
        out["step5_lora_sha256"] == long["after_step5_lora_sha256"],
        "wrong parent for long input",
    )
    for item, seq, images in [(out, 382, 192), (long, 2048, 1850)]:
        require(item["inputs"]["input_ids"]["shape"] == [1, seq], "batch or length")
        require(
            item["inputs"]["answer_tokens"] == 28
            and item["inputs"]["image_tokens"] == images,
            "loss mask",
        )
    rows = out["steps"] + [long["step"]]
    require([x["step"] for x in rows] == list(range(1, 7)), "wrong update sequence")
    for row in rows:
        require(
            math.isfinite(row["loss"])
            and math.isfinite(row["grad_norm"])
            and row["grad_norm"] > 0,
            "loss or gradient",
        )
        for k in ["nonzero_grad_tensors", "updated_tensors"]:
            require(
                set(row[k]) == BRANCHES and min(row[k].values()) > 0,
                f"step {row['step']}, {k}",
            )
    for item, steps in [(out, [1, 2, 3, 4, 5, "5_replay"]), (long, [6])]:
        for i in steps:
            for stage in ["forward", "backward", "update"]:
                mem = item["memory"][f"step{i}_{stage}"]
                require(
                    0 < mem["peak_allocated_gib"] <= mem["peak_reserved_gib"],
                    "bad memory reading",
                )
    # The allocator still holds the long batch's cache when step 5 is replayed.
    # Attribute the short peak only to the original steps 1..5.
    short = [
        m
        for k, m in out["memory"].items()
        if k.startswith("step") and "replay" not in k
    ]
    return {
        "base_precision": precision,
        "single_gpu": out["device"],
        "trainable": out["trainable"],
        "short_loss": [s["loss"] for s in out["steps"]],
        "long_loss": long["step"]["loss"],
        "gib": {
            label: {
                key: max(x[key] for x in group)
                for key in ["peak_allocated_gib", "peak_reserved_gib"]
            }
            for label, group in [
                ("load", [out["memory"]["load"]]),
                ("short_steps_1_to_5", short),
                ("long_step_6", long["memory"].values()),
            ]
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "run", type=Path, help="Directory containing result.json and long.json"
    )
    print(
        json.dumps(
            verify_result(Path(__file__).resolve().parents[1], p.parse_args().run),
            indent=2,
        )
    )
