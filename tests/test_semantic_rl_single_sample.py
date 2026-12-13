from dataclasses import replace
import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import SemanticRLConfig, load_config, sha256_bytes, sha256_json


_PROMPT = "Adjust both people in image 1 to match the upper-body and hand poses in image 2."
_ROLLOUT_SCHEMA = "semantic_rl_single_sample_rollout_v1"


def test_fixed_image_verifies_decoded_pixels_and_records_png_hash(tmp_path):
    from src.pose_control.qwen21_semantic_rl.single_sample import _save_fixed

    image = Image.new("RGB", (17, 13), (80, 90, 100))
    trace = dict(rgb_sha256=sha256_bytes(image.tobytes()), condition_sha256="a" * 64,
                 initial_noise_sha256="b" * 64, sampler="ode", seed=42, steps=20)
    path = tmp_path / "fixed" / "before.png"
    record = _save_fixed(path, image, trace, "start")
    assert record["image"]["sha256"] == sha256_bytes(path.read_bytes())
    assert json.loads((path.parent / record["trace"]).read_text()) == trace
    image.putpixel((0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="sampler trace"):
        _save_fixed(path.parent / "after.png", image, trace, "after")
    assert not (path.parent / "after.trace.json").exists()


def _person(left):
    points = [[0.0, 0.0] for _ in range(134)]
    scores = [0.0] * 134
    for slot, xy in {0: [13, 10], 2: [24, 22], 5: [6, 22], 8: [20, 37], 11: [8, 37]}.items():
        points[slot], scores[slot] = [xy[0] + left, xy[1]], 0.91
    return {"points": points, "scores": scores, "box_xyxy": [left, 7, left + 29, 56]}


def _asset(root, name, color, upload_class, size=(64, 64)):
    path = root / name
    Image.new("RGB", size, color).save(path)
    return {"path": name, "sha256": sha256_bytes(path.read_bytes()), "upload_class": upload_class}


def _result(lock, hand, *, prompt="Show five separate fingers holding the same wrist."):
    def region(region_id, person, part, score, text):
        bad = score <= 2
        return {
            "region_id": region_id, "person_id": person, "body_part": part, "score": score, "visibility": "visible",
            "evaluable": True, "confidence": 0.9, "bbox": [60, 110, 290, 390],
            "error_type": "fused_fingers" if bad else "none", "visual_evidence": "Fixture evidence.",
            "diagnosis": "Fixture diagnosis.", "correction_prompt": text, "preserve_constraints": [],
        }

    return {
        "status": "ok", "data": {"regions": [
            region("p1:left_hand", "p1", "left_hand", hand, prompt),
            region("p2:right_hand", "p2", "right_hand", 4, ""),
        ], "overall": 3, "preservation": {"pose": 4, "identity": 4, "clothing": 4, "background": 4}, "summary": "Fixture."},
        "error": None, "rubric_sha": lock.sha256, "cache_key": None, "cache_hit": False, "latency_s": 0.0,
        "attempts": 1, "usage": None, "cost_cny_upper_bound": None,
    }


def _round(tmp_path, cfg, *, hands=((1, 2), (4,)), policy="policy-start", round_index=1):
    """Build a round directory: the locked catalog plus one judged rollout attempt."""
    from dataclasses import asdict

    from src.pose_control.qwen21_semantic_rl.judge.rubric import RubricLock
    from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec

    catalog = tmp_path / "catalog"
    catalog.mkdir(exist_ok=True)
    people = [_person(2), _person(33)]
    source = _asset(catalog, "source.png", (120, 30, 10), "real_pair_fixture", size=(64, 96))
    pose = _asset(catalog, "pose.png", (0, 0, 0), "pose_skeleton_render")
    target = _asset(catalog, "target.png", (30, 90, 200), "real_pair_fixture")
    doc = {
        "schema": "semantic_judge_stage1_v1", "base_manifest_sha256": cfg.base_manifest_sha256, "pose_backend": "sdpose",
        "hw": [64, 64], "seed": cfg.seed, "provenance": {"sample_id": "fixture-pair"},
        "groups": [{
            "group_id": "fixture-pair", "scene": "dual", "prompt": _PROMPT, "source": source, "pose": pose,
            "target": target, "target_people": people, "source_people": people, "candidates": [],
        }],
    }
    doc["manifest_sha256"] = sha256_json(doc)
    (catalog / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    spec = RegionSpec("p1:left_hand", "p1", "left_hand", True, (100, 150, 450, 500))
    fields = {
        "original_prompt": _PROMPT, "criteria": {"hand_anatomy": "Count the digits of each visible hand."},
        "reference_shas": (source["sha256"], pose["sha256"]), "model_revision": "fixture-revision",
        "prompt_version": "fixture-v1", "regions": [asdict(spec)],
    }
    lock = RubricLock(**{**fields, "regions": (spec,)}, sha256=sha256_json(fields))
    rollout = tmp_path / "rollout.attempt-01"
    directory = rollout / "rollouts"
    candidates = []
    for index, scores in enumerate(hands):
        name = f"{index:04d}"
        (directory / name).mkdir(parents=True)
        image = _asset(directory / name, "image.png", (20 * index + 40, 60, 90), "real_pair_fixture")
        info = {
            "schema": "semantic_rl_rollout_v1", "seed": cfg.seed + index, "policy_version": policy,
            "condition": {"condition_sha256": "c" * 64}, "image": {"path": "image.png", "sha256": image["sha256"]},
        }
        (directory / name / "rollout.json").write_text(json.dumps(info), encoding="utf-8")
        repeats = [_result(lock, score) for score in scores]
        candidates.append({
            "candidate": name, "candidate_id": f"r{round_index:02d}-{name}", "critique": repeats[0],
            "critique_repeats": repeats[1:],
            "defect_stability": {"attempts": len(repeats), "valid_repeats": len(repeats), "regions": {
                "p1:left_hand": {"body_part": "left_hand", "scores": list(scores), "score_std": 0.5,
                                 "persistent": all(score <= 2 for score in scores), "same_error_type": True},
            }},
            "pose_detections": {"people": people, "raw_detections": 2}, "reference_regions": {}, "global_rewards": {},
            "global_details": {}, "region_eligibility": {}, "masks": {},
        })
    meta = {
        "schema": "semantic_rl_credit_v1", "group_id": "fixture-pair", "hw": [64, 64], "region_ids": ["p1:left_hand"],
        "region_statistics": {}, "upload_class": "real_pair_fixture", "sde_steps": [1, 2, 3], "steps": 6,
        "condition_sha256": "c" * 64, "policy_version": policy, "config_signature": cfg.signature(),
        "candidates": candidates, "advantage": [],
    }
    (directory / "credit.json").write_text(json.dumps(meta), encoding="utf-8")
    (directory / "rubric.json").write_text(json.dumps(asdict(lock)), encoding="utf-8")
    report = {
        "schema": _ROLLOUT_SCHEMA, "round_index": round_index, "catalog_sha256": doc["manifest_sha256"],
        "rollout_policy_version": policy, "rollout_seeds": [cfg.seed + index for index in range(len(hands))],
    }
    (rollout / "rollout.json").write_text(json.dumps(report), encoding="utf-8")
    return rollout


def _stability(rollout):
    meta = json.loads((rollout / "rollouts" / "credit.json").read_text(encoding="utf-8"))
    return {row["candidate_id"]: row["defect_stability"] for row in meta["candidates"]}


def test_bridge_binds_rollouts_to_the_teacher_manifest_judgments_and_rubric(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction_runner import enumerate_repair_cases
    from src.pose_control.qwen21_semantic_rl.judge_study import load_study_manifest
    from src.pose_control.qwen21_semantic_rl.single_sample import choose_repair_case, write_bridge

    cfg = SemanticRLConfig()
    rollout = _round(tmp_path, cfg)
    bridge = write_bridge(cfg, round_dir=tmp_path, rollout_dir=rollout, round_index=1)

    manifest = load_study_manifest(tmp_path / "manifest.json", cfg)
    listed = manifest["groups"][0]["candidates"]
    assert manifest["condition_catalog_sha256"] == bridge["condition_catalog_sha256"]
    assert [row["candidate_id"] for row in listed] == ["r01-0000", "r01-0001"] == bridge["candidates"]
    assert listed[0]["image"] == {
        "path": "rollout.attempt-01/rollouts/0000/image.png",
        "sha256": sha256_bytes((tmp_path / listed[0]["image"]["path"]).read_bytes()), "upload_class": "real_pair_fixture",
    }
    assert listed[0]["steps"] == 6 and listed[0]["seed"] == cfg.seed and listed[0]["people"][1]["box_xyxy"][0] == 33
    assert listed[0]["policy_version"] == "policy-start"
    rows = [json.loads(line) for line in (tmp_path / "judgments.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["candidate_id"], row["repeat_index"], row["steps"], row["scene"]) for row in rows] == [
        ("r01-0000", 0, 6, "dual"), ("r01-0000", 1, 6, "dual"), ("r01-0001", 0, 6, "dual"),
    ]
    assert rows[0]["result"]["data"]["regions"][0]["score"] == 1 and rows[1]["result"]["data"]["regions"][0]["score"] == 2
    assert bridge["judgments"] == {
        "path": "judgments.jsonl", "sha256": sha256_bytes((tmp_path / "judgments.jsonl").read_bytes()), "rows": 3,
        "valid": 3, "repeats_per_candidate": [2, 1],
    }
    rubrics = [json.loads(line) for line in (tmp_path / "rubrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["group_id"], row["status"], row["result"]["sha256"]) for row in rubrics] == [
        ("fixture-pair", "ok", bridge["rubric_sha256"]),
    ]
    assert bridge["sample_id"] == "fixture-pair"
    assert all(all(check.values()) for check in bridge["checks"].values())
    assert json.loads((rollout / "bridge.json").read_text(encoding="utf-8")) == bridge

    # The Teacher inputs accept the bridged files and find the candidate whose defect repeated.
    inputs = (tmp_path / "manifest.json", tmp_path / "judgments.jsonl", tmp_path / "rubrics.jsonl")
    found = enumerate_repair_cases(cfg, [inputs], exclude_groups=set())
    assert [case.case_id for case, _ in found] == ["r01-0000"]
    assert found[0][0].region["region_id"] == "p1:left_hand" and found[0][0].region["score"] == 1
    case, ranking = choose_repair_case(found, _stability(rollout))
    assert case.case_id == "r01-0000" and ranking[0]["selected"] and ranking[0]["persistent"]
    assert ranking[0]["repeat_scores"] == [1.0, 2.0] and ranking[0]["median_score"] == 1.5

    # A second bridge call accepts the identical files and refuses a changed rollout byte.
    assert write_bridge(cfg, round_dir=tmp_path, rollout_dir=rollout, round_index=1) == bridge
    (tmp_path / "rollout.attempt-01" / "rollouts" / "0001" / "image.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        write_bridge(cfg, round_dir=tmp_path, rollout_dir=rollout, round_index=1)


def test_bridge_uses_padded_canvas_for_teacher_and_checks_export(tmp_path):
    from src.pose_control.qwen21_semantic_rl.single_sample import write_bridge

    cfg = SemanticRLConfig()
    rollout = _round(tmp_path, cfg)
    folder = rollout / "rollouts" / "0000"
    info = json.loads((folder / "rollout.json").read_bytes())
    native = folder / "image.png"
    padded = folder / "image.canvas.png"
    padded.write_bytes(native.read_bytes())
    with Image.open(padded) as canvas:
        canvas.crop((0, 0, 53, 61)).save(native)
    info["canvas_image"] = {"path": padded.name, "sha256": info["image"]["sha256"]}
    info["image"]["sha256"] = sha256_bytes(native.read_bytes())
    (folder / "rollout.json").write_text(json.dumps(info), encoding="utf8")
    write_bridge(cfg, round_dir=tmp_path, rollout_dir=rollout, round_index=1)
    group = json.loads((tmp_path / "manifest.json").read_bytes())["groups"][0]
    assert group["candidates"][0]["image"]["path"].endswith("/image.canvas.png")
    native.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        write_bridge(cfg, round_dir=tmp_path, rollout_dir=rollout, round_index=1)


def test_bridge_refuses_a_rollout_from_another_policy_round_or_configuration(tmp_path):
    from src.pose_control.qwen21_semantic_rl.single_sample import write_bridge

    cfg = SemanticRLConfig()
    rollout = _round(tmp_path, cfg, policy="policy-start")
    with pytest.raises(ValueError, match="does not describe"):
        write_bridge(cfg, round_dir=tmp_path, rollout_dir=rollout, round_index=2)
    other = SemanticRLConfig(seed=7, eval_seed=505)
    with pytest.raises(ValueError, match="does not describe"):
        write_bridge(other, round_dir=tmp_path, rollout_dir=rollout, round_index=1)
    assert not (tmp_path / "manifest.json").exists()


def test_repair_choice_prefers_the_persistent_then_the_most_severe_defect():
    from src.pose_control.qwen21_semantic_rl.correction_runner import RepairCase
    from src.pose_control.qwen21_semantic_rl.single_sample import _region_scores, choose_repair_case

    def case(name, score, overall):
        return RepairCase(
            name, "dual", "g", None, None, None, None, [], [],
            {"overall": overall, "regions": []},
            {"region_id": "p1:left_hand", "body_part": "left_hand", "error_type": "fused_fingers", "score": score,
             "diagnosis": "Fixture.", "correction_prompt": "Show five fingers."},
            (64, 64),
        )

    def receipts(*scores):
        return [{"result": {"data": {"regions": [{"region_id": "p1:left_hand", "evaluable": True, "score": score}]}}}
                for score in scores]

    def stability(persistent, same=True):
        return {"regions": {"p1:left_hand": {"persistent": persistent, "same_error_type": same, "score_std": 0.4}}}

    mild = (case("r01-0000", 2, 3), receipts(2, 2, 2))
    severe = (case("r01-0001", 1, 2), receipts(1, 2, 1))
    unstable = (case("r01-0002", 0, 1), receipts(0, 4, 2))
    chosen, ranking = choose_repair_case(
        [unstable, mild, severe],
        {"r01-0000": stability(True), "r01-0001": stability(False), "r01-0002": stability(False, same=False)},
    )
    # A defect that repeats in every call outranks a more severe one that does not.
    assert chosen.case_id == "r01-0000"
    assert [row["candidate_id"] for row in ranking] == ["r01-0000", "r01-0001", "r01-0002"]
    assert [row["median_score"] for row in ranking] == [2.0, 1.0, 2.0]
    assert _region_scores(unstable[1], "p1:left_hand") == [0.0, 4.0, 2.0]

    chosen, ranking = choose_repair_case([mild, severe], {"r01-0000": stability(True), "r01-0001": stability(True)})
    assert chosen.case_id == "r01-0001" and [row["selected"] for row in ranking] == [True, False]
    with pytest.raises(ValueError, match="No rollout candidate"):
        choose_repair_case([], {})


def test_weight_change_separates_unchanged_and_rounded_lora_tensors():
    from src.pose_control.qwen21_semantic_rl.single_sample import _weight_change

    attn = "blocks.0.attn.to_q.lora_A.semantic_rl.weight"
    mlp = "blocks.0.img_mlp.proj.lora_B.semantic_rl.weight"
    before = {attn: torch.tensor([0.0, 1.0, 0.5], dtype=torch.bfloat16), mlp: torch.zeros(2, dtype=torch.bfloat16)}
    after = {attn: torch.tensor([0.0, 1.0, 0.75], dtype=torch.bfloat16), mlp: torch.full((2,), 3e-6, dtype=torch.bfloat16)}
    moved = float(after[mlp][0])
    report = _weight_change(before, after)
    assert report["tensors"] == 2 and report["unchanged_tensors"] == 0
    assert report["elements"] == 5 and report["changed_elements"] == 3 and report["changed_fraction"] == pytest.approx(0.6)
    assert report["max_abs_delta"] == pytest.approx(0.25)
    assert report["l2_delta"] == pytest.approx((0.25 ** 2 + 2 * moved ** 2) ** 0.5)
    assert report["l2_delta_by_module"]["img_mlp"] == pytest.approx(2 ** 0.5 * moved)
    assert report["l2_delta_by_module"]["attention"] == pytest.approx(0.25)
    assert report["l2_delta_by_module"]["other"] == 0
    assert report["weight_l2"] == pytest.approx(1.25 ** 0.5)
    assert report["relative_l2_delta"] == pytest.approx(report["l2_delta"] / report["weight_l2"])
    # A step below the storage resolution leaves every element where it was.
    assert _weight_change(before, before)["changed_elements"] == 0
    assert _weight_change(before, before)["relative_l2_delta"] == 0


def test_fixed_evaluation_seed_stays_outside_every_rollout_and_correction_seed():
    from src.pose_control.qwen21_semantic_rl.single_sample import _check_seeds

    cfg = SemanticRLConfig(seed=42, eval_seed=20261212)
    assert _check_seeds(cfg, 3) == {"rollout_seeds": [42, 65], "correction_seeds": [10042, 10042], "eval_seed": 20261212}
    for seed in (42, 65, 10042, None, -1):
        with pytest.raises(ValueError, match="evaluation seed"):
            _check_seeds(replace(cfg, eval_seed=seed), 3)
    with pytest.raises(ValueError, match="evaluation seed"):
        _check_seeds(cfg, 0)


def test_stage_runs_once_and_opens_a_new_attempt_after_a_failure(tmp_path):
    from src.pose_control.qwen21_semantic_rl.single_sample import _stage

    calls = []

    def run(directory):
        calls.append(directory.name)
        if len(calls) == 1:
            raise RuntimeError("fixture failure")
        return {"value": len(calls)}

    with pytest.raises(RuntimeError, match="fixture"):
        _stage(tmp_path, "sft", run)
    first = _stage(tmp_path, "sft", run)
    second = _stage(tmp_path, "sft", run)
    assert calls == ["sft.attempt-01", "sft.attempt-02"]
    assert first == second and first["attempt"] == "sft.attempt-02" and first["result"] == {"value": 2}
    assert not (tmp_path / "sft.attempt-03").exists()


def test_round_catalog_copies_every_bound_asset_and_refuses_a_changed_byte(tmp_path):
    from src.pose_control.qwen21_semantic_rl.judge_study import load_study_manifest
    from src.pose_control.qwen21_semantic_rl.single_sample import _copy_catalog

    cfg = SemanticRLConfig()
    _round(tmp_path, cfg)
    doc = json.loads((tmp_path / "catalog" / "manifest.json").read_bytes())
    doc.pop("manifest_sha256")
    doc["groups"][0]["foreground"] = {
        "source": _asset(tmp_path / "catalog", "foreground_source.png", (255, 255, 255), "real_pair_fixture"),
        "evidence": {"status": "ok"},
    }
    doc["manifest_sha256"] = sha256_json(doc)
    (tmp_path / "catalog" / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")

    _copy_catalog(tmp_path / "catalog", tmp_path / "round-09" / "catalog")
    copied = tmp_path / "round-09" / "catalog"
    assert sorted(path.name for path in copied.iterdir()) == ["foreground_source.png", "manifest.json", "pose.png",
                                                               "source.png", "target.png"]
    assert load_study_manifest(copied / "manifest.json", cfg, require_candidates=False)["manifest_sha256"] \
        == doc["manifest_sha256"]
    _copy_catalog(tmp_path / "catalog", copied)
    (copied / "target.png").write_bytes(b"changed")
    with pytest.raises(FileExistsError, match="target.png"):
        _copy_catalog(tmp_path / "catalog", copied)
    (tmp_path / "catalog" / "pose.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="pose.png"):
        _copy_catalog(tmp_path / "catalog", tmp_path / "round-10" / "catalog")


class _Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(3, 2, bias=False).requires_grad_(False)
        self.projection = torch.nn.Module()
        self.projection.lora_A = torch.nn.ModuleDict({"semantic_rl": torch.nn.Linear(3, 2, bias=False)})
        self.projection.lora_B = torch.nn.ModuleDict({"semantic_rl": torch.nn.Linear(2, 2, bias=False)})

    def forward(self, value):
        low = self.projection.lora_A["semantic_rl"](value)
        return self.base(value) + self.projection.lora_B["semantic_rl"](low)

    def adapter(self):
        return [self.projection.lora_A["semantic_rl"].weight, self.projection.lora_B["semantic_rl"].weight]


def test_in_place_load_restores_the_saved_adapter_and_rejects_a_wrong_pin(tmp_path):
    from src.pose_control.qwen21_semantic_rl.checkpoint import save_checkpoint
    from src.pose_control.qwen21_semantic_rl.lora import load_lora_weights, lora_parameters_digest

    cfg = load_config()
    trained = _Policy()
    optimizer = torch.optim.AdamW(trained.adapter(), lr=0.1)
    trained(torch.ones(4, 3)).square().mean().backward()
    optimizer.step()
    marker = save_checkpoint(tmp_path / "trained", trained, optimizer, cfg=cfg, step=1,
                             base_sha256=cfg.base_manifest_sha256, policy_version="policy-trained")
    digest = lora_parameters_digest(trained)
    pin = marker["files"]["pytorch_lora_weights.safetensors"]

    fresh = _Policy()
    report = load_lora_weights(fresh, tmp_path / "trained", sha256=pin, adapter_name="semantic_rl")
    assert report["lora_digest"] == digest == lora_parameters_digest(fresh) == marker["lora_digest"]
    assert report["tensor_count"] == 2 and report["path"].endswith("pytorch_lora_weights.safetensors")
    for left, right in zip(trained.adapter(), fresh.adapter(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert not any(parameter.requires_grad for parameter in fresh.base.parameters())
    with pytest.raises(ValueError, match="SHA256"):
        load_lora_weights(fresh, tmp_path / "trained", sha256="0" * 64, adapter_name="semantic_rl")
    with pytest.raises(ValueError, match="LoRA parameters"):
        load_lora_weights(torch.nn.Linear(2, 2).requires_grad_(False), tmp_path / "trained", sha256=pin,
                          adapter_name="semantic_rl")


def test_loop_chains_three_rounds_through_the_gates_and_resumes_without_rerunning(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import single_sample

    cfg = SemanticRLConfig(seed=42, eval_seed=20261212, enable_velocity_distillation=True)
    calls = []

    def file(directory, name, tag):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([tag]) * 32)
        return {"path": str(path), "sha256": sha256_bytes(path.read_bytes())}

    def weights(directory, tag):
        record = file(directory, "pytorch_lora_weights.safetensors", tag)
        return {"weights": record["path"], "weights_sha256": record["sha256"]}

    # Round 1 distills under stable evidence; round 2 only passes the gate for SFT; round 3 approves nothing.
    plan = {1: (True, 1, True), 2: (True, 1, False), 3: (False, 0, False)}

    def rollout(cfg, *, catalog, output, device, sdpose_python, round_index, init_weights, init_sha, update_index):
        assert update_index == (round_index - 1) * cfg.rl.replay_epochs
        update, _, _ = plan[round_index]
        start = weights(output / "checkpoint-000000", 10 * round_index)
        calls.append(("rollout", round_index, None if init_weights is None else Path(init_weights).parent.parent.name,
                      Path(start["weights"]).parent.parent.parent.name))
        return {
            "round_start_checkpoint": start, "rollout_policy_version": f"start-{round_index}",
            "active_regions": ["p1:left_hand"] if update else [],
            "no_update_reason": None if update else "no_active_region", "judge": {"valid_critiques": 8, "errors": {}},
            "update": None if not update else {"checkpoint": weights(output / "checkpoint-000001", 10 * round_index + 1)},
        }

    def bridge(cfg, *, round_dir, rollout_dir, round_index):
        calls.append(("bridge", round_index, rollout_dir.name))
        return {"ok": True}

    def correction(cfg, *, round_dir, rollout_dir, output, device, sdpose_python, teacher_weights, teacher_sha, steps):
        _, rows, stable = plan[int(round_dir.name[-2:])]
        calls.append(("correction", Path(teacher_weights).parent.name, steps))
        if not rows:
            return {"status": "no_repair_case"}
        file(output, "teacher_evidence.json", 99)
        return {"status": "completed", "y0": "r01-0000", "target_region_id": "p1:left_hand",
                "approved_dataset": file(output, "corrections.jsonl", 200 + len(calls)) | {"rows": rows},
                "teacher_evidence": {"stable": stable}}

    def sft(cfg, *, dataset, parent_weights, parent_sha, output, device, steps):
        calls.append(("sft", Path(parent_weights).parent.name, steps))
        return {"checkpoint": weights(output / "checkpoint-000005", 10 * len(calls) + 2)}

    def distill(cfg, *, dataset, evidence, teacher_weights, teacher_sha, student_weights, student_sha, output, device,
                steps, stable):
        calls.append(("distill", Path(teacher_weights).parent.name, Path(student_weights).parent.name, stable, steps))
        return {"valid": stable, "checkpoint": weights(output / "checkpoint-000003", 10 * len(calls) + 3)}

    def evaluate(cfg, *, catalog, arms, output, device, sdpose_python, seed, steps):
        calls.append(("eval", [arm[0] for arm in arms], seed, steps, catalog.parent.name))

    monkeypatch.setattr(single_sample, "run_rollout", rollout)
    monkeypatch.setattr(single_sample, "write_bridge", bridge)
    monkeypatch.setattr(single_sample, "run_round_correction", correction)
    monkeypatch.setattr(single_sample, "run_round_sft", sft)
    monkeypatch.setattr(single_sample, "run_round_distill", distill)
    monkeypatch.setattr(single_sample, "run_round_eval", evaluate)
    _round(tmp_path, cfg)

    result = single_sample.run_loop(cfg, catalog=tmp_path / "catalog", output=tmp_path / "loop", rounds=3,
                                    device="cpu", sdpose_python=Path("fixture"))

    assert result["stopped"] is False
    assert [(row["next_policy"]["source"], row["sft"], row["distill"], row["approved_rows"]) for row in result["rounds"]] == [
        ("rl_sft_distill", True, True, 1), ("rl_sft", True, None, 1), ("round_start_no_approved_correction", False, None, 0),
    ]
    assert calls == [
        ("rollout", 1, None, "round-01"), ("bridge", 1, "rollout.attempt-01"), ("correction", "checkpoint-000001", 20),
        ("sft", "checkpoint-000001", 5), ("distill", "checkpoint-000001", "checkpoint-000005", True, 3),
        ("eval", ["initial", "rl", "rl_sft", "rl_sft_distill"], 20261212, cfg.rl.eval_steps, "round-01"),
        # Round 2 starts from the distilled policy; unstable evidence must skip distillation entirely.
        ("rollout", 2, "distill.attempt-01", "round-02"), ("bridge", 2, "rollout.attempt-01"),
        ("correction", "checkpoint-000001", 20), ("sft", "checkpoint-000001", 5),
        ("eval", ["initial", "round_start", "rl", "rl_sft"], 20261212, cfg.rl.eval_steps,
         "round-02"),
        # Round 3 starts from the SFT policy; with no active region the round-start policy stays the Teacher.
        ("rollout", 3, "sft.attempt-01", "round-03"), ("bridge", 3, "rollout.attempt-01"),
        ("correction", "checkpoint-000000", 20),
        ("eval", ["initial", "round_start"], 20261212, cfg.rl.eval_steps, "round-03"),
    ]
    assert (tmp_path / "loop" / "loop.json").is_file()
    assert json.loads((tmp_path / "loop" / "round-02" / "summary.json").read_text(encoding="utf-8")) == result["rounds"][1]
    before = list(calls)
    resumed = single_sample.run_loop(cfg, catalog=tmp_path / "catalog", output=tmp_path / "loop", rounds=3,
                                     device="cpu", sdpose_python=Path("fixture"))
    assert calls == before and resumed["rounds"] == result["rounds"]


def test_loop_stops_when_the_judge_returns_no_valid_critique(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import single_sample

    cfg = SemanticRLConfig(seed=42, eval_seed=20261212)
    calls = []

    def rollout(cfg, *, catalog, output, device, sdpose_python, round_index, init_weights, init_sha, update_index):
        calls.append(round_index)
        path = output / "checkpoint-000000" / "pytorch_lora_weights.safetensors"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture")
        return {"round_start_checkpoint": {"weights": str(path), "weights_sha256": sha256_bytes(path.read_bytes())},
                "judge": {"valid_critiques": 0, "errors": {"http_402": 8}}}

    monkeypatch.setattr(single_sample, "run_rollout", rollout)
    monkeypatch.setattr(single_sample, "run_round_correction", lambda *args, **kwargs: pytest.fail("no correction"))
    _round(tmp_path, cfg)
    result = single_sample.run_loop(cfg, catalog=tmp_path / "catalog", output=tmp_path / "loop", rounds=3,
                                    device="cpu", sdpose_python=Path("fixture"))
    assert calls == [1] and result["stopped"] is True
    assert result["rounds"][0]["reason"] == "judge_unusable" and result["rounds"][0]["errors"] == {"http_402": 8}
    assert (tmp_path / "loop" / "round-01" / "failure-rollout.attempt-01.json").is_file()
    # A stopped loop leaves its record, so a rerun sees the failure instead of an unfinished run.
    assert json.loads((tmp_path / "loop" / "loop.json").read_text(encoding="utf-8"))["stopped"] is True


def _frame(path, height, width, color):
    Image.new("RGB", (width, height), color).save(path, format="PNG")
    from src.pose_control.qwen21_semantic_rl.catalog import load_frame

    return load_frame(path, sha256_bytes(path.read_bytes()), path.stem)


def _fake_people(width, height):
    people = []
    for index in range(2):
        left, top = width * (0.1 + 0.45 * index), height * 0.3
        person = {"points": [[0.0, 0.0] for _ in range(134)], "scores": [0.0] * 134,
                  "box_xyxy": [left, top, left + width * 0.3, height * 0.98]}
        for slot, (dx, dy) in {0: (0.15, 0.05), 2: (0.25, 0.25), 5: (0.05, 0.25), 8: (0.22, 0.55), 11: (0.08, 0.55)}.items():
            person["points"][slot], person["scores"][slot] = [left + width * dx, top + height * dy], 0.9
        people.append(person)
    return people


def test_real_pair_catalog_maps_source_a_onto_a_padded_portrait_target(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from src.pose_control.qwen21_semantic_rl.catalog import (
        build_catalog, load_background, load_foreground, load_source_canvas, load_target_canvas,
    )
    from src.pose_control.qwen21_semantic_rl.rewards import build_reward_target

    cfg = SemanticRLConfig()
    source = _frame(tmp_path / "source.png", 960, 720, (120, 130, 140))
    target = _frame(tmp_path / "target.png", 960, 720, (200, 90, 60))

    def detect(image):
        return {"people": _fake_people(*image.size), "raw_detections": 2}

    def segment(image, people):
        mask = np.zeros((image.height, image.width), dtype=bool)
        for person in people:
            x1, y1, x2, y2 = (int(value) for value in person["box_xyxy"])
            mask[y1:y2, x1:x2] = True
        return mask, {"status": "ok"}

    worker = SimpleNamespace(detect=detect, identity={"python": "fixture"})
    segmenter = SimpleNamespace(segment=segment)
    manifest = build_catalog(
        tmp_path / "catalog", cfg=cfg, base_sha=cfg.base_manifest_sha256, group_id="fixture-pair", prompt=_PROMPT,
        upload_class="real_pair_fixture", source=source, target=target, worker=worker, segmenter=segmenter,
        max_tokens=1600,
    )

    # The portrait frame keeps its aspect on a 544x736 canvas with 1564 latent tokens.
    assert manifest["hw"] == [736, 544] and manifest["canvas"]["target_tokens"] == 1564
    assert manifest["canvas"]["target"]["resized_hw"] == [726, 544]
    assert manifest["background"]["status"] == "aligned" and manifest["background"]["mapping"] == "content_resize"
    assert 0.1 <= manifest["background"]["support_pixels"] / manifest["background"]["valid_pixels"] < 1
    spec = load_target_canvas(manifest)
    assert spec.canvas_hw == (736, 544) and spec.resized_hw == (726, 544)
    assert spec.fingerprint() == manifest["canvas"]["target_fingerprint"]
    manifest["hw"] = [544, 736]
    with pytest.raises(ValueError, match="target canvas"):
        load_target_canvas(manifest)
    manifest["hw"] = [736, 544]

    # Source A is resized onto the target content; the ten padded rows stay outside the scored support.
    background = load_background(tmp_path / "catalog", manifest)
    assert background.pixels.shape == (736, 544, 3) and background.support.shape == (736, 544)
    assert not background.support[726:].any() and background.support[10, 10]
    bank = SimpleNamespace(pose=SimpleNamespace(detect=detect), _faces=lambda image, boxes: (None,) * len(boxes))
    bound = build_reward_target(
        source.image, manifest["groups"][0]["target_people"], bank, hw=(736, 544),
        foreground=load_foreground(tmp_path / "catalog", manifest), target_canvas=spec,
    )
    assert bound.background_status == "aligned"
    assert bound.background.score(Image.fromarray(background.pixels))["background_reward"] == 1
    # The actual loop reads a padded 736-wide PNG, not the 720-wide input frame.
    with Image.open(tmp_path / "catalog/source.png") as saved:
        assert saved.size == (736, 960)
        replay = build_reward_target(
            saved.convert("RGB"), manifest["groups"][0]["target_people"], bank, hw=(736, 544),
            foreground=load_foreground(tmp_path / "catalog", manifest), target_canvas=spec,
            source_canvas=load_source_canvas(manifest),
        )
    assert replay.background_status == "aligned"
    np.testing.assert_array_equal(replay.background.support, background.support)
    np.testing.assert_array_equal(replay.background.pixels, background.pixels)
    with pytest.raises(ValueError, match="Source canvas"):
        build_reward_target(source.image, manifest["groups"][0]["target_people"], bank, hw=(736, 544),
                            source_canvas=load_source_canvas(manifest), target_canvas=spec)
    with pytest.raises(ValueError, match="Target canvas"):
        build_reward_target(source.image, manifest["groups"][0]["target_people"], bank, hw=(544, 736), target_canvas=spec)
    # Without the canvas the padded size is taken as content, which this aspect cannot match.
    square = build_reward_target(source.image, manifest["groups"][0]["target_people"], bank, hw=(736, 544),
                                 foreground=load_foreground(tmp_path / "catalog", manifest))
    assert square.background is None and square.background_status == "content_aspect_mismatch"
