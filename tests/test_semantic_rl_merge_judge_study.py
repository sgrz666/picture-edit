"""The offline merge preserves Study 1 receipts and checks the original lock."""

import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "experiments/semantic-feedback-flow-rl/scripts/merge_judge_study.py"


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _jsonl(path):
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


@pytest.fixture
def study(tmp_path):
    from dataclasses import asdict

    from src.pose_control.qwen21_semantic_rl.config import sha256_json
    from src.pose_control.qwen21_semantic_rl.judge.client import JudgeResult
    from src.pose_control.qwen21_semantic_rl.judge.rubric import _STATIC_CRITERIA
    from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec

    groups, locks, key, judgments = [], [], {}, []
    revision, model, version = "fixture-revision", "fixture-model", "fixture-v1"
    for i, scene in enumerate(("single", "dual"), start=1):
        group_id, candidate_id = f"g{i}", f"c{i}"
        candidate_sha = str(i + 3) * 64
        group = {
            "group_id": group_id, "scene": scene, "prompt": f"Raise hand {i}",
            "source": {"sha256": "a" * 64}, "pose": {"sha256": "b" * 64},
            "target_people": [{} for _ in range(i)],
            "candidates": [{"candidate_id": candidate_id, "steps": 4 + i, "image": {"sha256": candidate_sha}}],
        }
        groups.append(group)
        key[f"case-{i:04d}"] = {"group_id": group_id, "candidate_id": candidate_id, "candidate_sha256": candidate_sha}
        spec = RegionSpec("p1:body", "p1", "body", True, (0, 0, 1000, 1000))
        fields = {"criteria": {"criteria": _STATIC_CRITERIA, "preserve_constraints": []},
                  "regions": [asdict(spec)], "original_prompt": group["prompt"],
                  "reference_shas": [group["source"]["sha256"], group["pose"]["sha256"]],
                  "model_revision": revision, "prompt_version": version}
        rubric_sha = sha256_json(fields)
        locks.append({"group_id": group_id, "status": "ok", "result": {**fields, "sha256": rubric_sha}})
        critique = {
            "regions": [{"region_id": "p1:body", "person_id": "p1", "body_part": "body", "score": 3,
                         "evaluable": True, "visibility": "visible", "confidence": 0.8, "bbox": spec.bbox,
                         "error_type": "pose", "visual_evidence": "Hand too low", "diagnosis": "Hand too low",
                         "correction_prompt": "Raise the hand", "preserve_constraints": [],
                         "score_value": 3.0, "score_source": "discrete"}],
            "overall": 3, "preservation": dict.fromkeys(("pose", "identity", "clothing", "background"), 4),
            "summary": "Fixture evaluation",
        }
        for repeat in range(3):
            cached = i == 1 and repeat == 1
            invalid = i == 1 and repeat == 2
            result = JudgeResult(
                "invalid" if invalid else "ok", None if invalid else critique,
                "schema_validation" if invalid else None, rubric_sha,
                cache_key=sha256_json([candidate_id, repeat]), cache_hit=cached, latency_s=1.0,
                attempts=0 if cached else 1, usage=None if cached else {"total_tokens": 40},
                cost_cny_upper_bound=None if cached else 0.001,
            )
            judgments.append({"group_id": group_id, "candidate_id": candidate_id, "scene": scene,
                              "steps": 4 + i, "repeat_index": repeat, "result": result.record(),
                              "reference_regions": {spec.region_id: {"bbox_1000": spec.bbox, "pose_oks": 1.0}}})

    original = {"schema": "semantic_judge_stage1_v1", "pose_backend": "sdpose", "base_manifest_sha256": "c" * 64,
                "seed": 9, "hw": [64, 64], "groups": groups}
    digest = sha256_json(original)
    shard_manifest = {**original, "groups": groups[1:], "parent_manifest_sha256": digest, "shard_groups": ["g2"]}
    path = tmp_path / "manifest.json"
    _write_json(path, {**original, "manifest_sha256": digest})
    prefix, shard = tmp_path / "prefix", tmp_path / "shard"
    prefix.mkdir()
    shard.mkdir()
    _write_jsonl(prefix / "judgments.jsonl", judgments[:3])
    _write_jsonl(shard / "judgments.jsonl", judgments[3:])
    _write_jsonl(prefix / "rubrics.jsonl", [locks[0], {"group_id": "g2", "status": "invalid", "result": {}}])
    _write_jsonl(shard / "rubrics.jsonl", [locks[1]])
    _write_json(prefix / "blind_key.json", key)
    _write_json(shard / "blind_key.json", {"case-0001": key["case-0002"]})
    _write_json(shard / "study.json", {"manifest_sha256": sha256_json(shard_manifest), "model": model,
                "model_revision": revision, "prompt_version": version, "expected_repeats": 3,
                "expected_candidates": 1, "mock": False, "failure": None})
    return path, prefix, shard, digest


def test_merge_cli_orders_locked_rows_and_preserves_recorded_receipts(tmp_path, study):
    manifest, prefix, shard, digest = study
    output = tmp_path / "merged"
    (output / "blind").mkdir(parents=True)
    (output / "blind" / "marker").write_text("preserved", encoding="utf-8")

    run = subprocess.run([sys.executable, str(SCRIPT), "--manifest", str(manifest), "--part", str(shard),
                          "--part", str(prefix), "--output", str(output)], capture_output=True, text=True, cwd=tmp_path)

    assert run.returncode == 0, run.stderr
    summary = json.loads((output / "study.json").read_text(encoding="utf-8"))
    assert summary["manifest_sha256"] == digest
    assert summary["model"] == "fixture-model"
    assert summary["result_status_counts"] == {"invalid": 1, "ok": 5}
    assert summary["provider"]["cached_repeats"] == 1
    assert summary["provider"]["metered_attempts"] == 5
    assert summary["provider"]["reported_tokens"]["total_tokens"] == 200
    assert summary["source_parts"][1]["skipped_unscored_rubrics"] == ["g2"]
    rows = _jsonl(output / "judgments.jsonl")
    assert [(row["candidate_id"], row["repeat_index"]) for row in rows] == [(c, r) for c in ("c1", "c2") for r in range(3)]
    assert rows[1]["result"]["cache_hit"] is True and rows[2]["result"]["status"] == "invalid"
    assert _jsonl(output / "rubrics.jsonl") == [_jsonl(prefix / "rubrics.jsonl")[0], _jsonl(shard / "rubrics.jsonl")[0]]
    assert digest in (output / "judge_stage1.md").read_text(encoding="utf-8")
    assert (output / "blind" / "marker").read_text(encoding="utf-8") == "preserved"


@pytest.mark.parametrize(("tamper", "message"), [
    ("duplicate", "Duplicate.*repeat"), ("missing", "Missing.*repeat"), ("not_run", "not_run"),
    ("rubric", "Locked rubric changed"), ("wrong_binding", "rubric SHA"),
    ("image", "candidate image SHA"), ("manifest", "manifest SHA"), ("shard_manifest", "manifest SHA"),
    ("prompt_version", "prompt version"),
])
def test_merge_rejects_incomplete_or_mismatched_evidence_before_output(tmp_path, study, tamper, message):
    merge = runpy.run_path(str(SCRIPT))["merge_study"]
    manifest, prefix, shard, _ = study
    rows_path = shard / "judgments.jsonl"
    rows = _jsonl(rows_path)
    if tamper == "duplicate":
        _write_jsonl(rows_path, [*rows, rows[0]])
    if tamper == "missing":
        _write_jsonl(rows_path, rows[:-1])
    if tamper in ("not_run", "wrong_binding"):
        key = "status" if tamper == "not_run" else "rubric_sha"
        rows[0]["result"][key] = "not_run" if tamper == "not_run" else "f" * 64
        _write_jsonl(rows_path, rows)
    if tamper == "rubric":
        path = shard / "rubrics.jsonl"
        lock = _jsonl(path)[0]
        lock["result"]["original_prompt"] = "Changed"
        _write_jsonl(path, [lock])
    if tamper in ("image", "manifest", "shard_manifest", "prompt_version"):
        path, key = {
            "image": (shard / "blind_key.json", "case-0001"), "manifest": (manifest, "manifest_sha256"),
            "shard_manifest": (shard / "study.json", "manifest_sha256"),
            "prompt_version": (shard / "study.json", "prompt_version"),
        }[tamper]
        record = json.loads(path.read_text(encoding="utf-8"))
        if tamper == "image":
            record[key]["candidate_sha256"] = "f" * 64
        else:
            record[key] = "f" * 64
        _write_json(path, record)

    output = tmp_path / "merged"
    with pytest.raises(ValueError, match=message):
        merge(manifest, [prefix, shard], output)
    assert not output.exists()


def test_merge_refuses_existing_artifacts_without_writing_other_outputs(tmp_path, study):
    merge = runpy.run_path(str(SCRIPT))["merge_study"]
    manifest, prefix, shard, _ = study
    output = tmp_path / "merged"
    output.mkdir()
    (output / "judge_stage1.md").write_text("previous report", encoding="utf-8")

    with pytest.raises(FileExistsError):
        merge(manifest, [prefix, shard], output)
    assert (output / "judge_stage1.md").read_text(encoding="utf-8") == "previous report"
    assert not (output / "judgments.jsonl").exists()


def test_merge_preserves_unicode_line_separator_inside_jsonl_value(tmp_path, study):
    merge = runpy.run_path(str(SCRIPT))["merge_study"]
    manifest, prefix, shard, _ = study
    rows_path = shard / "judgments.jsonl"
    rows = _jsonl(rows_path)
    content = "Two lines\u2028inside one JSON field"
    rows[0]["result"]["data"]["summary"] = content
    _write_jsonl(rows_path, rows)

    output = tmp_path / "merged"
    merge(manifest, [prefix, shard], output)
    assert _jsonl(output / "judgments.jsonl")[3]["result"]["data"]["summary"] == content
