"""Run and aggregate the supplementary five-fold EXP-06 video-group evaluation."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ARCHIVE_SHA = "776458139a07e648b5173da2218a5a66c9bd62afb691d7dacbb83d6817d9b009"
FOLD_COUNT = 5
FOLD_IDS = tuple(range(1, FOLD_COUNT + 1))
SPLITS = ("train", "val", "test")
METHODS = ("flow_matching", "realnvp", "gmm", "gaussian")


def assign_folds(groups):
    counts = Counter(groups.tolist())
    if len(counts) < FOLD_COUNT:
        raise ValueError("Five distinct source-video groups are required")
    ordered = sorted(counts, key=lambda group: (-counts[group], group))
    lower = len(counts) // FOLD_COUNT
    upper = math.ceil(len(counts) / FOLD_COUNT)
    folds = [[] for _ in FOLD_IDS]
    loads = [0] * FOLD_COUNT
    for position, group in enumerate(ordered):
        remaining = len(ordered) - position
        deficit = sum(max(lower - len(fold), 0) for fold in folds)
        cap = lower if remaining == deficit else upper
        candidates = [index for index, fold in enumerate(folds) if len(fold) < cap]
        chosen = min(candidates, key=lambda index: (loads[index], len(folds[index]), index))
        folds[chosen].append(group)
        loads[chosen] += counts[group]
    return tuple(tuple(sorted(fold)) for fold in folds)


def split_fold(rows, groups, folds, index):
    test = np.isin(groups, folds[index])
    val = np.isin(groups, folds[(index + 1) % FOLD_COUNT])
    masks = {"train": ~(test | val), "val": val, "test": test}
    if test.any() and val.any() and not (test & val).any() and masks["train"].any():
        return ({name: rows[mask] for name, mask in masks.items()},
                {name: groups[mask] for name, mask in masks.items()})
    raise ValueError(f"Invalid or overlapping split in fold {index + 1}")


def reduce_method(grouped):
    groups = [row["group"] for row in grouped]
    if len(groups) != len(set(groups)):
        raise ValueError("Duplicate test group in cross-validation")
    if not grouped or any(row["frames"] <= 0 or not math.isfinite(row["mean"]) for row in grouped):
        raise ValueError("Held-out group counts and means must be positive and finite respectively")
    total_frames = sum(row["frames"] for row in grouped)
    return {
        "frame_pooled_nll_nats_per_dim": math.fsum(row["frames"] * row["mean"] for row in grouped) / total_frames,
        "equal_group_nll_nats_per_dim": math.fsum(row["mean"] for row in grouped) / len(grouped),
    }


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run_folds(args):
    import torch
    from threadpoolctl import threadpool_limits
    from run_exp06 import run, sha256, split_arrays, write_json

    if args.threads < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Positive thread count and available device required")
    if len(set(args.folds)) != len(args.folds):
        raise ValueError("Duplicate requested fold")
    source_sha = sha256(args.data)
    data_manifest = args.data.with_name("data_manifest.json")
    if source_sha != ARCHIVE_SHA or read_json(data_manifest)["archive"]["sha256"] != source_sha:
        raise ValueError("Require the original frozen EXP-06 pose archive and its bound manifest")
    original_data, original_groups = split_arrays(args.data, quick=False)
    rows = np.concatenate([original_data[name] for name in SPLITS])
    groups = np.concatenate([original_groups[name] for name in SPLITS])
    counts = Counter(groups.tolist())
    if len(rows) != 6909 or len(counts) != 26:
        raise ValueError("Unexpected frame or group count in the frozen archive")

    folds = assign_folds(groups)
    script = Path(__file__).resolve()
    plan = {
        "archive_sha256": source_sha,
        "original_data_manifest_sha256": sha256(data_manifest),
        "archive_rows": len(rows),
        "source_video_groups": len(counts),
        "algorithm": "Sort groups by decreasing frame count then group ID. Greedily choose the eligible fold with the fewest frames, then fewest groups, then lowest index. Respect the group ceiling and reserve enough groups to reach the floor in every fold.",
        "evaluation": "Test uses the named fold, validation uses the next fold cyclically, train uses the other three. Every test group appears once per seed.",
        "source_sha256": {name: sha256(script.with_name(name)) for name in (script.name, "run_exp06.py")},
        "folds": [{"fold": number, "groups": {group: counts[group] for group in fold}}
                  for number, fold in zip(FOLD_IDS, folds)],
    }
    args.output.mkdir(exist_ok=False, parents=True)
    write_json(args.output / "cv_plan.json", plan)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    runner_args = SimpleNamespace(quick=False, device=args.device, data=args.data, skip_mesh=True)
    for number in sorted(args.folds):
        split, split_groups = split_fold(rows, groups, folds, number - 1)
        output = args.output / f"fold-{number:02d}"
        output.mkdir()
        write_json(output / "holdout.json", {"fold": number, "cv_plan_sha256": sha256(args.output / "cv_plan.json"),
                   "group_frames": {name: dict(sorted(Counter(values.tolist()).items()))
                                    for name, values in split_groups.items()}})
        print("Fold", number, {name: len(values) for name, values in split.items()}, flush=True)
        with threadpool_limits(limits=args.threads):
            run(runner_args, split, split_groups, output, source_sha, mesh_sha=None)


def aggregate(args):
    from run_exp06 import SEEDS, sha256, write_json

    first_plan = args.runs[0] / "cv_plan.json"
    plan = read_json(first_plan)
    plan_sha = sha256(first_plan)
    folds = {}
    fold_paths = {}
    grouped = {name: [] for name in METHODS}
    fold_metrics = {name: [] for name in METHODS}
    for source in args.runs:
        if sha256(source / "cv_plan.json") != plan_sha:
            raise ValueError("Cross-validation run shards have different plans")
        for path in sorted(source.glob("fold-*")):
            holdout = read_json(path / "holdout.json")
            number = holdout["fold"]
            if number in folds or number not in FOLD_IDS or holdout["cv_plan_sha256"] != plan_sha:
                raise ValueError(f"Unexpected or duplicated fold {number}")
            groups_by_fold = [item["groups"] for item in plan["folds"]]
            test_groups = groups_by_fold[number - 1]
            val_groups = groups_by_fold[number % FOLD_COUNT]
            train_groups = {group: count for other in groups_by_fold if other not in (test_groups, val_groups)
                            for group, count in other.items()}
            expected_groups = {"train": train_groups, "val": val_groups, "test": test_groups}
            if holdout["group_frames"] != expected_groups:
                raise ValueError(f"Split membership differs from the plan in fold {number}")
            result = read_json(path / "results.json")
            expected_counts = {name: {"frames": sum(counts.values()), "video_groups": len(counts)}
                               for name, counts in expected_groups.items()}
            if (result["data_sha256"] != ARCHIVE_SHA or result["mode"] != "main"
                    or result["data_manifest_sha256"] != plan["original_data_manifest_sha256"]
                    or result["protocol"]["seeds"] != list(SEEDS) or result["protocol"]["model_updates"] != 2400
                    or result["data_counts"] != expected_counts
                    or [trial["seed"] for trial in result["trials"]] != list(SEEDS)):
                raise ValueError(f"Run protocol differs from the formal plan in fold {number}")
            folds[number] = {"data_counts": result["data_counts"], "environment": result["environment"],
                             "trial_wall_seconds": [row["wall_seconds"] for row in result["trials"]]}
            fold_paths[number] = path
            for name in METHODS:
                summary = result["summary"][name]
                values = summary["test_nll_by_video_group"]
                ids = sorted(test_groups)
                if len(values) != len(ids) or any(row["frames"] != test_groups[group]
                                                 for group, row in zip(ids, values)):
                    raise ValueError(f"Group counts differ in fold {number}, {name}")
                # The shared evaluator emits rows in np.unique(test_groups) order.
                grouped[name].extend({"fold": number, "group": group, **row} for group, row in zip(ids, values))
                fold_metrics[name].append({"fold": number, "nll_nats_per_dim": summary["nll_nats_per_dim"],
                                           "sliced_w1_radians": summary["sliced_w1"]})
    if set(folds) != set(FOLD_IDS):
        raise ValueError(f"All five completed folds are required. Found {sorted(folds)}")

    methods = {}
    for name in METHODS:
        values = sorted(grouped[name], key=lambda row: row["group"])
        if len(values) != plan["source_video_groups"] or sum(row["frames"] for row in values) != plan["archive_rows"]:
            raise ValueError(f"Held-out rows do not cover the archive for {name}")
        methods[name] = {**reduce_method(values), "by_fold": sorted(fold_metrics[name], key=lambda row: row["fold"]),
                         "by_video_group": values}
    summary = {
        "purpose": "Internal robustness check on the same original dataset. Folds share training data.",
        "nll": "Each held-out group mean is first averaged over the five seeds. Frame pooling weights group means by group frame counts. Group pooling weights all 26 groups equally.",
        "sliced_w1": "Computed separately within each test fold, then summarized over its five seeds. Units are radians.",
        "mesh": "Mesh decoding is evaluated in the original official holdout experiment.",
        "cv_plan_sha256": plan_sha,
        "folds": {number: folds[number] for number in FOLD_IDS},
        "methods": methods,
    }
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / first_plan.name).write_bytes(first_plan.read_bytes())
    write_json(args.output / "cv_summary.json", summary)
    retained = [Path("cv_plan.json"), Path("cv_summary.json")]
    for number, source in sorted(fold_paths.items()):
        target = args.output / f"fold-{number:02d}"
        target.mkdir()
        for name in ("holdout.json", "results.json"):
            (target / name).write_bytes((source / name).read_bytes())
            retained.append(Path(target.name) / name)
    checksums = "".join(f"{sha256(args.output / relative)}  {relative.as_posix()}\n" for relative in retained)
    (args.output / "SHA256SUMS").write_text(checksums, encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run_parser = actions.add_parser("run", help="Run a fresh formal evaluation for selected folds")
    run_parser.add_argument("--data", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--folds", nargs="+", choices=FOLD_IDS, type=int, default=FOLD_IDS)
    run_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run_parser.add_argument("--threads", type=int, default=4)
    run_parser.set_defaults(handler=run_folds)
    sum_parser = actions.add_parser("aggregate", help="Verify five fold results and retain compact evidence")
    sum_parser.add_argument("--runs", type=Path, nargs="+", required=True)
    sum_parser.add_argument("--output", type=Path, required=True)
    sum_parser.set_defaults(handler=aggregate)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
