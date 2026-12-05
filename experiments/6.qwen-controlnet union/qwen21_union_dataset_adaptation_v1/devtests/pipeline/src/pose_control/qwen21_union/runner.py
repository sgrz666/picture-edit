"""方案 B 的独立运行目录、执行状态与 CLI 编排。"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time


def new_run_directory(workspace, name):
    if not name or name in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("run name must be a single safe path component")
    target = Path(workspace).resolve() / "runs" / name
    target.mkdir(parents=True, exist_ok=False)
    return target


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def append_jsonl(path, data):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_progress(workspace):
    work = Path(workspace)
    trained, images = [], 0
    for summary_path in (work / "runs").glob("*/summary.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("kind") == "train" and summary.get("complete") and summary.get("optimizer_step") == 512:
            trained.append(summary["arm"])
        if summary.get("kind") == "infer" and summary.get("split") == "test":
            images += summary.get("produced", 0)
    return dict(completed_training_arms=sorted(set(trained)), test_images=images,
                complete=set(trained) == {"union_lora_joint", "union_lora_target"} and images >= 1024)


def load_records(workspace, split, supervision=False):
    suffix = "supervision" if supervision else "conditions"
    return read_jsonl(Path(workspace) / "data" / f"{split}_{suffix}.jsonl")
