import json

from PIL import Image
import pytest


def _manifest(tmp_path):
    from src.pose_control.qwen21_semantic_rl.config import SemanticRLConfig, sha256_bytes

    cfg = SemanticRLConfig()

    def asset(name, source_class):
        file = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 64), "white").save(file)
        return {"path": file.name, "sha256": sha256_bytes(file.read_bytes()), "upload_class": source_class}

    source = asset("source", "synthetic_qwen_t2i")
    pose = asset("pose", "pose_skeleton_render")
    edited = asset("candidate", "synthetic_qwen_t2i")
    doc = {"schema": "semantic_judge_stage1_v1", "base_manifest_sha256": cfg.base_manifest_sha256,
           "pose_backend": "sdpose", "hw": [64, 64], "seed": 9,
           "groups": [{"group_id": "single-1", "scene": "single", "prompt": "Raise the hand",
                       "source": source, "pose": pose, "target_people": [{}],
                       "candidates": [{"candidate_id": "one", "seed": 11, "steps": 6,
                                       "image": edited, "people": []}]}]}
    return doc, cfg


def _save_manifest(tmp_path, doc):
    from src.pose_control.qwen21_semantic_rl.config import sha256_json
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({**doc, "manifest_sha256": sha256_json(doc)}), encoding="utf-8")
    return path


def test_manifest_checks_every_candidate_before_judge(tmp_path):
    from src.pose_control.qwen21_semantic_rl.judge_study import load_study_manifest

    doc, cfg = _manifest(tmp_path)
    path = _save_manifest(tmp_path, doc)
    assert load_study_manifest(path, cfg)["groups"][0]["group_id"] == "single-1"
    (tmp_path / "candidate.png").write_bytes(b"tampered candidate")
    with pytest.raises(ValueError, match="SHA"):
        load_study_manifest(path, cfg)


def test_manifest_rejects_unapproved_provenance_and_escape(tmp_path):
    from src.pose_control.qwen21_semantic_rl.judge_study import load_study_manifest

    doc, cfg = _manifest(tmp_path)
    source = doc["groups"][0]["source"]
    source["upload_class"] = "hi4d"
    with pytest.raises(ValueError, match="upload class"):
        load_study_manifest(_save_manifest(tmp_path, doc), cfg)
    source["upload_class"] = "synthetic_qwen_t2i"
    source["path"] = "../external.png"
    with pytest.raises(ValueError, match="beneath"):
        load_study_manifest(_save_manifest(tmp_path, doc), cfg)


def _score_fixture(tmp_path):
    doc, cfg = _manifest(tmp_path)
    cfg.judge.cache_root = str(tmp_path / "cache")
    cfg.judge.rpm = 1_000
    person = {"box_xyxy": [5, 6, 60, 61], "points": [[0, 0]] * 134, "scores": [0.0] * 134}
    for i, point in {0: [32, 15], 2: [41, 28], 5: [23, 28], 24: [27, 17], 25: [36, 19], 26: [33, 24]}.items():
        person["points"][i] = point
        person["scores"][i] = 0.9
    doc["groups"][0]["target_people"] = [person]
    doc["groups"][0]["candidates"][0]["people"] = [person]
    return doc, cfg


def test_mock_study_scores_three_repeats_and_writes_blind_pack(tmp_path):
    from src.pose_control.qwen21_semantic_rl.judge_study import run_study

    doc, cfg = _score_fixture(tmp_path)
    output = tmp_path / "study"

    report = run_study(cfg, manifest_path=_save_manifest(tmp_path, doc), output=output, mock=True)
    assert report["mock"] and report["gate"]["passed"] is True
    rows = [json.loads(line) for line in (output / "judgments.jsonl").read_text().splitlines()]
    assert [row["repeat_index"] for row in rows] == [0, 1, 2]
    assert len({row["result"]["rubric_sha"] for row in rows}) == 1
    assert len({row["result"]["cache_key"] for row in rows}) == 3
    assert (output / "blind" / "case-0001" / "candidate.png").is_file()
    assert "single-1" not in (output / "blind" / "ratings.csv").read_text()


def test_budget_stop_preserves_sibling_repeats_and_missing_denominator(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import judge_study
    from src.pose_control.qwen21_semantic_rl.judge.budget import BudgetExceeded

    doc, cfg = _score_fixture(tmp_path)
    original = judge_study.critique_image

    def evaluate(*args, repeat_index, **kwargs):
        if repeat_index == 1:
            raise BudgetExceeded("fixture")
        return original(*args, repeat_index=repeat_index, **kwargs)

    monkeypatch.setattr(judge_study, "critique_image", evaluate)
    summary = judge_study.run_study(
        cfg, manifest_path=_save_manifest(tmp_path, doc), output=tmp_path / "study", mock=True,
    )
    assert summary["failure"] == "budget_exceeded" and summary["gate"]["passed"] is None
    assert summary["repeat_coverage"]["valid_repeats"] == 2
    assert summary["repeat_coverage"]["missing_repeats"] == 1
    assert summary["missing_rows"] == 1
