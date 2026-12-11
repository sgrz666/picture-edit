#!/usr/bin/env python3
"""Finalize a locked Stage 1 study from local Judge receipts without sending requests."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_control.qwen21_semantic_rl.config import assert_no_secrets, sha256_bytes, sha256_json
from src.pose_control.qwen21_semantic_rl.judge.rubric import RubricLock
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec, validate_critique, validate_rubric
from src.pose_control.qwen21_semantic_rl.judge_study_metrics import render_study_summary, summarize_study


REPEATS = 3
SHA256 = re.compile(r"[0-9a-f]{64}")


def _unique_fields(pairs: list[tuple]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return fields


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-finite JSON constant")


def _read(path: Path, *, jsonl: bool = False) -> tuple[dict | list[dict], str]:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    records = []
    for index, line in enumerate(text.split("\n") if jsonl else (text,), start=1):
        if jsonl and not line.strip():
            continue
        try:
            value = json.loads(line, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            assert_no_secrets(value, context=path.name)
        except ValueError as exc:
            raise ValueError(f"Invalid evidence in {path.name}, record {index}: {exc}") from None
        records.append(value)
    return (records if jsonl else records[0]), sha256_bytes(raw)


def _is_sha(value) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _catalog(manifest: dict) -> tuple[dict, dict]:
    if (manifest["schema"] != "semantic_judge_stage1_v1" or manifest["pose_backend"] != "sdpose"
            or "parent_manifest_sha256" in manifest or "shard_groups" in manifest):
        raise ValueError("Expected the original Stage 1 SDPose manifest")
    groups, candidates = {}, {}
    for group in manifest["groups"]:
        group_id, scene = group["group_id"], group["scene"]
        if not group_id or group_id in groups or scene not in ("single", "dual") or not group["candidates"]:
            raise ValueError("Invalid or duplicate manifest group")
        groups[group_id] = group
        for candidate in group["candidates"]:
            candidate_id = candidate["candidate_id"]
            if not candidate_id or candidate_id in candidates or not _is_sha(candidate["image"]["sha256"]):
                raise ValueError("Invalid or duplicate manifest candidate")
            candidates[candidate_id] = (group_id, scene, candidate["steps"], candidate["image"]["sha256"])
    if not candidates:
        raise ValueError("Empty Judge study manifest")
    return groups, candidates


def _check_blind_key(key: dict, candidates: dict) -> set[str]:
    bound = set()
    for record in key.values():
        candidate_id = record["candidate_id"]
        if candidate_id not in candidates or candidate_id in bound:
            raise ValueError("Unknown or duplicate candidate in blind key")
        group_id, _, _, sha = candidates[candidate_id]
        if record["group_id"] != group_id or record["candidate_sha256"] != sha:
            raise ValueError(f"Blind key candidate image SHA or group differs for {candidate_id}")
        bound.add(candidate_id)
    return bound


def _check_rubric(row: dict, group: dict) -> RubricLock:
    if row["status"] != "ok":
        raise ValueError(f"Judged group {group['group_id']} requires a successful rubric lock")
    payload = dict(row["result"])
    payload["regions"] = tuple(RegionSpec(**region) for region in payload["regions"])
    payload["reference_shas"] = tuple(payload["reference_shas"])
    lock = RubricLock(**payload)
    lock.check()
    validate_rubric(lock.criteria)
    if not 1 <= len(lock.regions) <= 16 or len({region.region_id for region in lock.regions}) != len(lock.regions):
        raise ValueError("Invalid or duplicate rubric regions")
    references = (group["source"]["sha256"], group["pose"]["sha256"])
    if lock.original_prompt != group["prompt"] or lock.reference_shas != references or not all(map(_is_sha, references)):
        raise ValueError(f"Rubric prompt or reference SHA differs from the original manifest for {group['group_id']}")
    if not all(isinstance(value, str) and value.strip() for value in (lock.model_revision, lock.prompt_version)):
        raise ValueError("Rubric requires a model revision and prompt version")
    return lock


def _check_judgment(row: dict, lock: RubricLock) -> None:
    result = row["result"]
    status = result["status"]
    if status == "not_run":
        raise ValueError("Missing attempted repeat (not_run) in receipts")
    if status not in ("ok", "invalid"):
        raise ValueError("Unknown judgment status")
    if result["rubric_sha"] != lock.sha256:
        raise ValueError("Judgment rubric SHA differs from its group lock")
    if set(row["reference_regions"]) != {region.region_id for region in lock.regions}:
        raise ValueError("Independent references differ from the locked rubric regions")
    attempts, cached = result["attempts"], result["cache_hit"]
    if type(attempts) is not int or attempts < 0 or type(cached) is not bool:
        raise ValueError("Invalid judgment attempt count or cache status")
    if cached and (status != "ok" or attempts or result["usage"] is not None or result["cost_cny_upper_bound"] is not None):
        raise ValueError("Inconsistent cached judgment receipt")
    data = result["data"]
    if status == "ok":
        # The client attaches these two derivations after validating the wire payload.
        regions = [{key: value for key, value in region.items() if key not in ("score_value", "score_source")}
                   for region in data["regions"]]
        validate_critique({**data, "regions": regions}, lock.regions)
    elif data is not None:
        raise ValueError("Invalid judgment contains scored data")


def _check_sidecar(sidecar: dict, manifest: dict, manifest_sha: str, group_ids: list[str],
                   bound: set[str], received: set[str], revision: str, prompt_version: str) -> None:
    shard_groups = [group for group in manifest["groups"] if group["group_id"] in group_ids]
    shard_manifest = {**manifest, "groups": shard_groups, "parent_manifest_sha256": manifest_sha, "shard_groups": group_ids}
    allowed_shas = {sha256_json(shard_manifest)}
    if len(shard_groups) == len(manifest["groups"]):
        allowed_shas.add(manifest_sha)
    if sidecar["manifest_sha256"] not in allowed_shas:
        raise ValueError("Part study manifest SHA does not match its groups in the original manifest")
    shard_candidates = {candidate["candidate_id"] for group in shard_groups for candidate in group["candidates"]}
    if bound != shard_candidates or received != shard_candidates:
        raise ValueError("Completed part candidate coverage differs from its manifest and blind key")
    if sidecar["model_revision"] != revision or sidecar["prompt_version"] != prompt_version:
        raise ValueError("Part study model revision or prompt version differs from its rubric locks")
    if (sidecar["expected_candidates"] != len(shard_candidates) or sidecar["expected_repeats"] != REPEATS
            or sidecar["failure"] is not None or not isinstance(sidecar["model"], str) or not sidecar["model"].strip()
            or type(sidecar["mock"]) is not bool):
        raise ValueError("Part study metadata does not describe a completed run")


def merge_study(manifest_path: Path, parts: list[Path], output: Path) -> dict:
    """Check inputs before writing any of the four finalized evidence files."""
    manifest, manifest_file_sha = _read(manifest_path)
    manifest_sha = manifest.pop("manifest_sha256", None)
    if manifest_sha != sha256_json(manifest):
        raise ValueError("Original manifest SHA256 differs from the locked catalog")
    groups, candidates = _catalog(manifest)
    expected = [(candidate_id, repeat) for candidate_id in candidates for repeat in range(REPEATS)]
    parts = [part.resolve() for part in parts]
    if not parts or len(set(parts)) != len(parts):
        raise ValueError("Provide one or more distinct evidence parts")

    rows, rubrics, sources = {}, {}, []
    protocols, models, mock_modes, cache_keys = set(), set(), set(), set()
    for part in parts:
        judgments, judgments_sha = _read(part / "judgments.jsonl", jsonl=True)
        rubric_rows, rubrics_sha = _read(part / "rubrics.jsonl", jsonl=True)
        blind_key, blind_sha = _read(part / "blind_key.json")
        bound = _check_blind_key(blind_key, candidates)
        study_path = part / "study.json"
        sidecar, sidecar_sha = _read(study_path) if study_path.exists() else (None, None)
        part_groups = {row["group_id"] for row in judgments}
        if not part_groups or part_groups - groups.keys():
            raise ValueError("Evidence part has no judged groups or includes an unknown group")
        group_ids = [group_id for group_id in groups if group_id in part_groups]
        extra_rubrics, locks = [], {}
        for index, rubric_row in enumerate(rubric_rows):
            group_id = rubric_row["group_id"]
            if group_id not in part_groups:
                if sidecar is not None or group_id not in groups or index != len(rubric_rows) - 1:
                    raise ValueError("Unexpected unscored rubric outside an interrupted part's final record")
                extra_rubrics.append(group_id)
                continue
            if group_id in locks:
                raise ValueError("Duplicate rubric in one evidence part")
            lock = _check_rubric(rubric_row, groups[group_id])
            if group_id in rubrics and rubrics[group_id] != rubric_row:
                raise ValueError("Evidence parts used different rubric locks for the same group")
            locks[group_id] = lock
            rubrics[group_id] = rubric_row
            protocols.add((lock.model_revision, lock.prompt_version))
        if locks.keys() != part_groups:
            raise ValueError("A judged group has no rubric lock in its evidence part")
        if len(protocols) != 1:
            raise ValueError("Rubric locks disagree on model revision or prompt version")
        revision, prompt_version = next(iter(protocols))

        received = set()
        for row in judgments:
            candidate_id, repeat = row["candidate_id"], row["repeat_index"]
            if candidate_id not in bound:
                raise ValueError("Judgment candidate is absent from the verified blind key")
            group_id, scene, steps, _ = candidates[candidate_id]
            if (row["group_id"], row["scene"], row["steps"]) != (group_id, scene, steps):
                raise ValueError("Judgment group, scene or steps differs from the original manifest")
            if type(repeat) is not int or not 0 <= repeat < REPEATS:
                raise ValueError("Judgment repeat index is outside the planned range")
            key = (candidate_id, repeat)
            if key in rows:
                raise ValueError(f"Duplicate candidate repeat {key}")
            _check_judgment(row, locks[group_id])
            cache_key = row["result"]["cache_key"]
            if cache_key is not None:
                if not _is_sha(cache_key) or cache_key in cache_keys:
                    raise ValueError("Invalid or duplicated judgment cache key")
                cache_keys.add(cache_key)
            rows[key] = row
            received.add(candidate_id)

        if sidecar is not None:
            _check_sidecar(sidecar, manifest, manifest_sha, group_ids, bound, received, revision, prompt_version)
            models.add(sidecar["model"])
            mock_modes.add(sidecar["mock"])
        sources.append({
            "directory": str(part), "group_ids": group_ids, "judgments": len(judgments),
            "recorded_cache_hits": sum(row["result"]["cache_hit"] for row in judgments),
            "result_status_counts": dict(sorted(Counter(row["result"]["status"] for row in judgments).items())),
            "skipped_unscored_rubrics": extra_rubrics,
            "judgments_sha256": judgments_sha, "rubrics_sha256": rubrics_sha, "blind_key_sha256": blind_sha,
            "study_sha256": sidecar_sha, "part_manifest_sha256": sidecar and sidecar["manifest_sha256"],
            "request_settings": sidecar and sidecar.get("request_settings"),
        })

    missing = [key for key in expected if key not in rows]
    if missing:
        raise ValueError(f"Missing {len(missing)} candidate repeat records, including {missing[0]}")
    if len(models) > 1 or len(mock_modes) > 1:
        raise ValueError("Completed parts disagree on the model or execution mode")

    ordered_rows = [rows[key] for key in expected]
    ordered_rubrics = [rubrics[group_id] for group_id in groups]
    summary = summarize_study(ordered_rows, expected_repeats=REPEATS)
    summary.update(
        schema="semantic_judge_stage1_merge_v1", manifest_sha256=manifest_sha, manifest_file_sha256=manifest_file_sha,
        base_manifest_sha256=manifest["base_manifest_sha256"], pose_backend=manifest["pose_backend"],
        model=next(iter(models), None), model_revision=revision, prompt_version=prompt_version,
        mock=next(iter(mock_modes), None), expected_candidates=len(candidates), missing_rows=0, failure=None,
        budget_scope="critique_receipts", recorded_cache_hits=summary["provider"]["cached_repeats"],
        result_status_counts=dict(sorted(Counter(row["result"]["status"] for row in ordered_rows).items())),
        source_parts=sources,
    )
    _write_evidence(output, ordered_rows, ordered_rubrics, summary)
    return summary


def _write_evidence(output: Path, rows: list[dict], rubrics: list[dict], summary: dict) -> None:
    heading, _, body = render_study_summary(summary).partition("\n\n")
    provenance = [
        f"原始清单 SHA256 为 `{summary['manifest_sha256']}`，共 {summary['expected_candidates']} 张候选图，"
        f"汇总 {len(rows)} 条 Critique 回执。Judge 修订版 `{summary['model_revision']}`，"
        f"提示词版本 `{summary['prompt_version']}`。",
        "用量与成本来自已保存的 Critique 回执。共享账本中的 Rubric 与额外请求单独核算。",
        "",
        "| 来源分片 | 回执数 | 缓存命中 |",
        "| --- | ---: | ---: |",
    ]
    for part in summary["source_parts"]:
        directory = part["directory"].replace("|", r"\|")
        provenance.append(f"| `{directory}` | {part['judgments']} | {part['recorded_cache_hits']} |")
    assert_no_secrets(summary, context="merged study")
    texts = {
        "judgments.jsonl": "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        "rubrics.jsonl": "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rubrics),
        "judge_stage1.md": "\n\n".join((heading, "\n".join(provenance), body)),
        "study.json": json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    }
    for name in texts:
        path = output / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Merged evidence already exists: {path}")
    output.mkdir(parents=True, exist_ok=True)
    for name, content in texts.items():
        with (output / name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--part", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = merge_study(args.manifest, args.part, args.output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Merged {summary['expected_candidates']} candidates from {len(summary['source_parts'])} parts into {args.output}")


if __name__ == "__main__":
    main()
