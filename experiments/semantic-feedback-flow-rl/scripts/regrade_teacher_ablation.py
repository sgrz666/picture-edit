#!/usr/bin/env python3
"""Retry invalid Judge receipts for already-saved equal-budget Teacher outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_semantic_rl.config import assert_no_secrets, load_config
from src.pose_control.qwen21_semantic_rl.correction_runner import ARMS, _asset_record, _comparison
from src.pose_control.qwen21_semantic_rl.gates import evaluate_correction_gate, paired_teacher_evidence
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset
from src.pose_control.qwen21_semantic_rl.judge.client import JudgeClient
from src.pose_control.qwen21_semantic_rl.judge.critique import critique_image
from src.pose_control.qwen21_semantic_rl.judge_study import _verified_bytes
from src.pose_control.qwen21_semantic_rl.segmented_review import _original_ablation, _score_summary, _validate_case_rows
from src.pose_control.qwen21_semantic_rl.spatial_rl import _write_json


def regrade(
    original: Path, output: Path, inputs: list[tuple[Path, Path, Path]], exclude_groups: set[str], concurrency: int,
) -> dict:
    cfg = load_config(original / "config.json")
    if cfg.judge.backend != "deepseek":
        raise ValueError("Regrading requires the original DeepSeek backend")
    cfg.judge.concurrency = concurrency
    run, cases, selections, recorded, source_files, _ = _original_ablation(cfg, inputs, original, exclude_groups)
    plans = []
    for case, selection in zip(cases, selections, strict=True):
        rows = [recorded[case.case_id, arm] for arm in ARMS]
        assets = _validate_case_rows(case, selection, rows, run, original)
        plans.extend(zip([case] * len(ARMS), rows, assets, strict=True))

    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "config.json", cfg.to_dict())
    _write_json(output / "selected_cases.json", {"cases": selections})
    client = JudgeClient(cfg.judge)
    budget_before = client.ledger.summary()
    to_score = [i for i, (_, row, _) in enumerate(plans) if row["judge_after"]["status"] != "ok"]
    print(f"Retrying {len(to_score)} invalid receipts from {len(plans)} saved images", flush=True)
    replacements = client.evaluate_many([
        lambda case=plans[index][0], asset=plans[index][2]: critique_image(
            client, case.rubric, asset, source=case.source, pose=case.pose,
        )
        for index in to_score
    ])
    updated = dict(zip(to_score, replacements, strict=True))

    receipts = []
    with (output / "ablation.jsonl").open("x", encoding="utf-8") as stream:
        for index, (case, row, asset) in enumerate(plans):
            rebuilt = dict(row)
            path = output / "cases" / case.case_id / row["arm"] / "corrected.png"
            path.parent.mkdir(parents=True, exist_ok=False)
            with path.open("xb") as target:
                target.write(_verified_bytes(asset))
            rebuilt["generated"] = _asset_record(ImageAsset(asset.label, path, asset.upload_class, asset.sha256))
            if index in updated:
                judged = updated[index]
                if judged.rubric_sha != case.rubric.sha256:
                    raise ValueError("Retry used a different frozen rubric")
                rebuilt["original_judge_error"] = row["judge_after"]["error"]
                rebuilt["judge_after"] = judged.record()
                rebuilt["training_eligible"] = False
                rebuilt["gate"] = (
                    evaluate_correction_gate(
                        case.before, judged.data, region_id=case.region["region_id"],
                        independent_before=row["independent_before"], independent_after=row["independent_after"],
                        cfg=cfg.correction,
                    )
                    if judged.status == "ok" else {"passed": False, "reasons": ["judge_invalid"], "target": {"delta": None}}
                )
            assert_no_secrets(rebuilt, context="retried Teacher receipt")
            stream.write(json.dumps(rebuilt, ensure_ascii=False, allow_nan=False) + "\n")
            receipts.append(rebuilt)

    evidence = paired_teacher_evidence(receipts)
    evidence.update(teacher_checkpoint_sha256=run["teacher_weights_sha256"],
                    teacher_policy_version=run["teacher_policy_version"], paired_ablation=True)
    result = {
        **run, "arms": _score_summary(receipts, run), "teacher_evidence": evidence,
        "original_files": source_files, "regraded_receipts": len(to_score),
        "recovered_valid_receipts": sum(item.status == "ok" for item in replacements),
        "regrade_budget_before": budget_before, "regrade_budget_after": client.ledger.summary(),
    }
    _write_json(output / "teacher_evidence.json", evidence)
    _write_json(output / "run.json", result)
    _comparison(cases, receipts, output / "correction_comparison.png")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", nargs=3, action="append", required=True, type=Path,
                        metavar=("CATALOG", "JUDGMENTS", "RUBRICS"))
    parser.add_argument("--exclude-group", action="append", default=[])
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args()
    result = regrade(args.original.resolve(), args.output.resolve(), [tuple(files) for files in args.input],
                     set(args.exclude_group), args.concurrency)
    print(f"Recovered {result['recovered_valid_receipts']}/{result['regraded_receipts']} invalid receipts", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
