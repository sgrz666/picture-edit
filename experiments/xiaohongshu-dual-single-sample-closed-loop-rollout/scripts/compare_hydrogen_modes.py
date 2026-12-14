"""Compare an existing per-candidate Judge study with the frozen 18-image Hydrogen review."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from agy_review import analyze
from agy_group import IDS
from compare_judges import read, write
from src.pose_control.qwen21_semantic_rl.config import sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.judge.gemini_cli import MODEL, REVISION
from src.pose_control.qwen21_semantic_rl.judge.prompts import ANATOMY_VERSION, HAND_VERSION
from src.pose_control.qwen21_semantic_rl.judge_study_metrics import _weighted_kappa


def agreement(rows):
    paired = [(x, y) for x, y in rows if x is not None and y is not None]
    return dict(
        total=len(rows),
        paired=len(paired),
        single_missing=sum(a is None for a, _ in rows),
        group_missing=sum(b is None for _, b in rows),
        exact=mean(a == b for a, b in paired) if paired else None,
        mae=mean(abs(a - b) for a, b in paired) if paired else None,
        severe_disagreement=sum((a <= 1) != (b <= 1) for a, b in paired),
        kappa=_weighted_kappa(paired),
    )


def compare(study, blind):
    meta = read(study / "study.json")
    if (
        meta["backend"] != "gemini_cli"
        or meta["model"] != MODEL
        or meta["model_revision"] != REVISION
        or meta["mock"] is not False
        or meta["failure"]
        or meta["prompt_version"] not in (ANATOMY_VERSION, HAND_VERSION)
    ):
        raise ValueError("Expected real per-candidate Hydrogen High receipts")

    def verified(name):
        payload = (study / name).read_bytes()
        if sha256_bytes(payload) != meta["evidence_sha256"][name]:
            raise ValueError("Changed evidence")
        return payload

    files = read(blind / "manifest.json")["files"]
    digest_to_seed = {files[name + ".png"]: seed for seed, name in IDS.items()}
    if len(digest_to_seed) != 8:
        raise ValueError("Expected eight unique images")
    locks = {row["group_id"]: row["result"] for row in map(json.loads, verified("rubrics.jsonl").splitlines())}
    bindings = {}
    for item in json.loads(verified("blind_key.json")).values():
        key = item["group_id"], item["candidate_id"]
        lock = locks[key[0]]
        if (
            [item["source_sha256"], item["pose_sha256"]] != [files["source.png"], files["pose.png"]]
            or lock["reference_shas"] != [files["source.png"], files["pose.png"]]
            or key in bindings
            or lock["sha256"] != sha256_json({k: v for k, v in lock.items() if k != "sha256"})
        ):
            raise ValueError("Unbound source, pose or rubric")
        bindings[key] = digest_to_seed[item["candidate_sha256"]]
    if len(bindings) != 8 or set(bindings.values()) != set(IDS) or len(locks) != 1:
        raise ValueError("Expected a single group with exactly the reviewed candidates")
    single = {}
    for row in map(json.loads, verified("judgments.jsonl").splitlines()):
        if row["repeat_index"] != 0:
            continue
        seed = bindings[row["group_id"], row["candidate_id"]]
        result = row["result"]
        if seed in single or result["status"] != "ok" or result["rubric_sha"] != locks[row["group_id"]]["sha256"]:
            raise ValueError("Invalid first judgment")
        single[seed] = result["data"]
    if single.keys() != set(IDS):
        raise ValueError("Incomplete first judgments")
    group = analyze(blind)["results"]["hydrogen"]
    pairs = defaultdict(list)
    details = []
    for seed, data in sorted(single.items()):
        by_name = {
            ("interaction" if r["body_part"] == "interaction" else r["region_id"].replace(":", "_")): r
            for r in data["regions"]
        }
        for name, target in group[seed]["regions"].items():
            if name in ("pose", "identity", "background", "clothing"):
                continue
            category = "hand" if name.endswith("_hand") else name.split("_")[-1]
            a, b = by_name.get(name, {}).get("score"), target["raw_score"] if target["score"] is not None else None
            pairs[category].append((a, b))
            details.append(dict(seed=seed, region=name, single=a, group=b))
    return dict(
        model=MODEL,
        study_protocol=meta["prompt_version"],
        study_sha256=sha256_json(meta),
        group_sha256=sha256_json(read(blind / "hydrogen/response.json")),
        scope="raw integer scores, different prompts and crop presentations",
        summary={name: agreement(rows) for name, rows in pairs.items()},
        pairs=details,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--blind", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.study, args.blind))
