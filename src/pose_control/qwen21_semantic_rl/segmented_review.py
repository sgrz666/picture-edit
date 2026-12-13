"""Recheck a locked Teacher ablation with qualified Source A background support."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import statistics

import numpy as np

from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_full.frozen_bfs_lora import _file_sha256
from src.pose_control.qwen21_full.native_rl import background as background_protocol
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker

from .config import SemanticRLConfig, assert_no_secrets, sha256_bytes, sha256_json
from .correction_data import write_correction_data
from .correction_runner import ARMS, RepairCase, _asset_record, _dataset_row, select_repair_cases
from .gates import evaluate_correction_gate, paired_teacher_evidence
from .judge.auth import ImageAsset
from .judge_study import _asset, content_class, load_study_manifest
from .spatial_rl import _read_image, _write_json
from .study_pose import match_candidate


def _file_record(path: Path) -> dict:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": _file_sha256(path)}


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _locked_json(path: Path, provenance: dict) -> dict:
    raw = path.read_bytes()
    provenance[path.name] = {"path": str(path.resolve()), "sha256": sha256_bytes(raw)}
    data = json.loads(raw)
    assert_no_secrets(data, context="original correction ablation")
    return data


def _original_ablation(cfg, inputs, original: Path, exclude_groups: set[str]):
    files = {}
    run = _locked_json(original / "run.json", files)
    config = _locked_json(original / "config.json", files)
    selection = _locked_json(original / "selected_cases.json", files)["cases"]
    if (run["schema"] != "semantic_correction_ablation_v1" or set(run["arms"]) != set(ARMS)
            or not selection or run["base_manifest_sha256"] != cfg.base_manifest_sha256
            or config["seed"] != cfg.seed or config["region"] != asdict(cfg.region)
            or config["correction"] != asdict(cfg.correction)):
        raise ValueError("Expected a completed A0–A6 ablation with unchanged evaluator gates and selection seed")
    teacher = _file_record(Path(config["lora"]["init_from"]))
    if (teacher["sha256"] != run["teacher_weights_sha256"]
            or teacher["sha256"] != config["lora"]["init_sha256"]
            or not _is_sha256(run["teacher_policy_version"])):
        raise ValueError("Original Teacher weights or policy binding differs")

    cases = select_repair_cases(cfg, inputs, count=len(selection), seed=cfg.seed, exclude_groups=exclude_groups)
    if run["case_ids"] != [case.case_id for case in cases]:
        raise ValueError("Original repair case order could not be reconstructed")
    for index, (case, selected) in enumerate(zip(cases, selection, strict=True)):
        expected = {
            "case_id": case.case_id, "group_id": case.group_id, "scene": case.scene,
            "region_id": case.region["region_id"], "score": case.region["score"],
            "rubric_sha256": case.rubric.sha256, "failed": _asset_record(case.failed),
            "seed_by_case": cfg.seed + 10000 + index,
        }
        if expected != selected:
            raise ValueError("A reconstructed case differs from its locked selection")

    path = original / "ablation.jsonl"
    raw = path.read_bytes()
    files[path.name] = {"path": str(path.resolve()), "sha256": sha256_bytes(raw)}
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert_no_secrets(records, context="original correction receipts")
    by_key = {(row["case_id"], row["arm"]): row for row in records}
    expected_keys = {(case.case_id, arm) for case in cases for arm in ARMS}
    if len(by_key) != len(records) or by_key.keys() != expected_keys:
        raise ValueError("Original ablation must have exactly one row for every selected case and A0–A6 arm")
    for arm in ARMS:
        arm_rows = [by_key[case.case_id, arm] for case in cases]
        if (run["arms"][arm]["attempted"] != len(arm_rows)
                or run["arms"][arm]["quality_passes"] != sum(row["gate"]["passed"] is True for row in arm_rows)
                or run["arms"][arm]["valid_judgments"] != sum(row["judge_after"]["status"] == "ok" for row in arm_rows)):
            raise ValueError("Original run summary differs from the raw ablation receipts")
    return run, cases, selection, by_key, files, teacher


def _validate_case_rows(case: RepairCase, selected: dict, rows: list[dict], run: dict, original: Path) -> list[ImageAsset]:
    baseline, images = None, []
    steps = run["steps_per_arm"]
    if type(steps) is not int or steps < 1:
        raise ValueError("Original ablation needs a positive locked step budget")
    for arm, row in zip(ARMS, rows, strict=True):
        expected_mode = "image_conditioned" if arm == "A5" else "prompt_only"
        if (row["scene"] != case.scene or row["group_id"] != case.group_id
                or row["target_region_id"] != case.region["region_id"] or row["arm"] != arm
                or row["source"] != _asset_record(case.source) or row["pose"] != _asset_record(case.pose)
                or row["failed"] != _asset_record(case.failed) or row["critique_before"] != case.before
                or row["judge_after"]["rubric_sha"] != case.rubric.sha256):
            raise ValueError("Original arm condition or frozen Judge rubric differs")
        trace, mode = row["sampler"], row["mode"]
        schedule = trace["schedule"]
        roles = ("source", "pose", "failed") if mode == "image_conditioned" else ("source", "pose")
        condition = trace["condition"]
        expected_refs = [(role, row[role]["path"], row[role]["sha256"]) for role in roles]
        refs = [(ref["role"], ref["path"], ref["sha256"]) for ref in condition["references"]]
        if (mode != expected_mode or trace["mode"] != mode or trace["seed"] != selected["seed_by_case"]
                or trace["steps"] != steps or trace["policy_version"] != run["teacher_policy_version"]
                or trace["base_manifest_sha256"] != run["base_manifest_sha256"]
                or trace["condition_sha256"] != condition["condition_sha256"]
                or condition["base_manifest_sha256"] != run["base_manifest_sha256"]
                or condition["prompt"] != row["prompt"] or condition["target_hw"] != list(case.hw)
                or trace["reference_roles"] != list(roles) or refs != expected_refs
                or not _is_sha256(trace["initial_noise_sha256"])
                or len(schedule["timesteps"]) != steps or len(schedule["sigmas"]) != steps + 1):
            raise ValueError("Original correction sampler trace is unbound or violates the equal-step budget")
        fairness = (trace["initial_noise_sha256"], schedule["sigmas"], schedule["timesteps"], row["independent_before"])
        if baseline is None:
            baseline = fairness
        elif fairness != baseline:
            raise ValueError("Original ablation arms have different noise, schedules or Y0 metrics")

        asset = row["generated"]
        path = Path(asset["path"])
        filename = "corrected.canvas.png" if "canvas_image" in row.get("export", {}) else "corrected.png"
        expected_path = (original / "cases" / case.case_id / arm / filename).resolve(strict=True)
        if (not path.is_absolute() or path.resolve(strict=True) != expected_path
                or asset["upload_class"] != case.source.upload_class or not _is_sha256(asset["sha256"])):
            raise ValueError("Original corrected image does not belong to the requested case and arm")
        image = ImageAsset("generated", path, asset["upload_class"], asset["sha256"])
        decoded = _read_image(image)
        if decoded.size != case.hw[::-1] or sha256_bytes(decoded.tobytes()) != trace["rgb_sha256"]:
            raise ValueError("Original corrected RGB differs from the locked sampler trace")
        images.append(image)
    return images


def _catalog_geometry(cfg, inputs, cases: list[RepairCase]) -> dict:
    groups = {case.group_id for case in cases}
    selected = {}
    for manifest, _, _ in inputs:
        catalog = load_study_manifest(manifest, cfg)
        root = manifest.resolve().parent
        for group in catalog["groups"]:
            group_id = group["group_id"]
            if group_id not in groups:
                continue
            if group_id in selected:
                raise ValueError("Selected repair group is ambiguous across Stage 1 catalogs")
            source_sha, driver_sha = group["source"]["sha256"], group["driver_source_sha256"]
            peers = [peer for peer in catalog["groups"] if peer["group_id"] != group_id and peer["scene"] == group["scene"]]
            source_targets = [peer for peer in peers if peer["driver_source_sha256"] == source_sha]
            driver_sources = [peer for peer in peers if peer["source"]["sha256"] == driver_sha]
            if source_sha == driver_sha or len(source_targets) != 1 or len(driver_sources) != 1:
                raise ValueError("Stage 1 catalog must bind distinct Source A geometry and an unambiguous target driver")
            want = driver_sources[0]
            driver = _asset(root, want["source"], "target foreground only", content_class(want))
            selected[group_id] = {
                "source_sha": source_sha, "pose_sha": group["pose"]["sha256"],
                "source_people": source_targets[0]["target_people"], "target_people": group["target_people"],
                "hw": tuple(catalog["hw"]), "driver": driver, "manifest": str(manifest.resolve()),
                "source_geometry_group_id": source_targets[0]["group_id"], "driver_group_id": want["group_id"],
            }
    if selected.keys() != groups:
        raise ValueError("Stage 1 catalogs do not contain every originally selected repair group")
    for case in cases:
        geometry = selected[case.group_id]
        if (case.source.sha256 != geometry["source_sha"] or case.pose.sha256 != geometry["pose_sha"]
                or case.hw != geometry["hw"] or case.target_people != geometry["target_people"]):
            raise ValueError("Stage 1 catalog geometry differs from the selected repair case")
    return selected


def _segment_background(case, source_people: list[dict], driver: ImageAsset, segmenter):
    source_image = _read_image(case.source)
    driver_image = _read_image(driver)
    if driver_image.size != case.hw[::-1]:
        raise ValueError("Target driver RGB must align with the locked target geometry canvas")
    source_mask, source_evidence = segmenter.segment(source_image.copy(), source_people)
    target_mask, target_evidence = segmenter.segment(driver_image, case.target_people)
    source_canvas = native_pad((source_image.height, source_image.width))
    output_canvas = native_pad(case.hw)
    background, reason = background_protocol.prepare_source_background(
        source_image, source_canvas, output_canvas, source_mask, target_mask,
    )
    evidence = {
        "source": _asset_record(case.source), "driver_foreground_only": _asset_record(driver),
        "source_segmentation": source_evidence, "target_segmentation": target_evidence,
        "source_canvas_id": source_canvas.fingerprint(), "output_canvas_id": output_canvas.fingerprint(),
        "background_status": reason if background is None else "aligned",
        "background_support_sha256": sha256_bytes(background.support.tobytes()) if background else None,
        "support_pixels": int(background.support.sum()) if background else None,
        "valid_pixels": int(output_canvas.valid_mask().sum().item()),
    }
    return background, evidence


def _remeasure_background(previous: dict, image, background, evidence: dict) -> dict:
    updated = {key: value for key, value in previous.items() if key != "background" and not key.startswith("background_")}
    metrics = background.score(image) if background is not None else None
    return {
        **updated, "background": metrics["background_reward"] if metrics else None,
        "background_reference": "source_a", "background_source_index": 0,
        "background_support_sha256": evidence["background_support_sha256"],
        "background_status": evidence["background_status"],
        "background_l1": metrics["background_l1"] if metrics else None,
        "background_mse": metrics["background_mse"] if metrics else None,
        "background_mapping": background.mapping if background is not None else None,
    }


def _score_summary(rows: list[dict], original_run: dict) -> dict:
    result = {}
    for arm in ARMS:
        matching = [row for row in rows if row["arm"] == arm]
        gains = [row["gate"]["target"]["delta"] for row in matching if row["gate"]["target"]["delta"] is not None]
        result[arm] = {
            "attempted": len(matching), "valid_judgments": sum(row["judge_after"]["status"] == "ok" for row in matching),
            "original_quality_passes": original_run["arms"][arm]["quality_passes"],
            "quality_passes": sum(row["gate"]["passed"] for row in matching),
            "training_eligible": sum(row["training_eligible"] for row in matching),
            "median_target_gain": statistics.median(gains) if gains else None,
            "failure_reasons": dict(Counter(reason for row in matching for reason in row["gate"]["reasons"])),
        }
    return result


def run_segmented_review(
    cfg: SemanticRLConfig, *, inputs: list[tuple[Path, Path, Path]], original: Path, output: Path,
    segment_model: Path, segment_sha: str, sdpose_python: Path, device: str, exclude_groups: set[str],
) -> dict:
    """Recompute Source A background only and rerun the locked gates on the same Teacher images."""
    from .source_foreground import PersonForegroundSegmenter

    original = original.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(original):
        raise ValueError("Segmented review output must be separate from the original run directory")
    input_files = [{role: _file_record(path) for role, path in zip(("manifest", "judgments", "rubrics"), triple, strict=True)}
                   for triple in inputs]
    original_run, cases, selected, raw, original_files, teacher = _original_ablation(cfg, inputs, original, exclude_groups)
    geometry = _catalog_geometry(cfg, inputs, cases)
    plans = []
    for case, selection in zip(cases, selected, strict=True):
        rows = [raw[case.case_id, arm] for arm in ARMS]
        plans.append((case, rows, _validate_case_rows(case, selection, rows, original_run, original)))
    if any(_file_sha256(Path(entry["path"])) != entry["sha256"] for record in input_files for entry in record.values()):
        raise ValueError("Stage 1 input files changed during recheck validation")

    model = _file_record(segment_model)
    if model["sha256"] != segment_sha:
        raise ValueError("Person segmentation model SHA256 differs")
    segmenter = PersonForegroundSegmenter(segment_model, segment_sha, device=device)
    output.mkdir(parents=True, exist_ok=False)
    policy = original_run["teacher_policy_version"]
    teacher_sha = original_run["teacher_weights_sha256"]
    reviewed, dataset, case_evidence = [], [], []
    with ExitStack() as resources, (output / "ablation.jsonl").open("x", encoding="utf-8") as stream:
        worker = None
        for case, rows, assets in plans:
            binding = geometry[case.group_id]
            support, details = _segment_background(case, binding["source_people"], binding["driver"], segmenter)
            details.update(case_id=case.case_id, group_id=case.group_id,
                           manifest=binding["manifest"], driver_group_id=binding["driver_group_id"],
                           source_geometry_group_id=binding["source_geometry_group_id"])
            if support is not None:
                destination = output / "cases" / case.case_id / "background_support.npy"
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as handle:
                    np.save(handle, support.support, allow_pickle=False)
                details["support_artifact"] = _file_record(destination)
            case_evidence.append(details)
            before = _remeasure_background(rows[0]["independent_before"], _read_image(case.failed), support, details)
            for row, asset in zip(rows, assets, strict=True):
                image = _read_image(asset)
                after = _remeasure_background(row["independent_after"], image, support, details)
                judged = row["judge_after"]
                approved = None
                if judged["status"] == "ok":
                    gate = evaluate_correction_gate(
                        case.before, judged["data"], region_id=case.region["region_id"],
                        independent_before=before, independent_after=after, cfg=cfg.correction,
                    )
                    if row["arm"] in ("A4", "A5") and gate["passed"]:
                        if worker is None:
                            worker = resources.enter_context(SDPoseWorker(sdpose_python, device=device))
                        people = worker.detect(image)["people"]
                        references = match_candidate(case.target_people, people, case.rubric.regions,
                                                     hw=case.hw, cfg=cfg.region)
                        approved = _dataset_row(
                            case, {"arm": row["arm"], "image": asset, "sampler": row["sampler"]}, gate,
                            judged["data"], references, support.support, cfg, teacher_sha, policy,
                            mask_file=output / "cases" / case.case_id / row["arm"] / "error_mask.pt",
                        )
                        if approved is not None:
                            dataset.append(approved)
                else:
                    gate = {**row["gate"], "passed": False}
                verdict = {**row, "independent_before": before, "independent_after": after, "gate": gate,
                           "original_gate": row["gate"], "original_training_eligible": row["training_eligible"],
                           "training_eligible": approved is not None}
                assert_no_secrets(verdict, context="segmented background review")
                stream.write(json.dumps(verdict, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                reviewed.append(verdict)
            print(f"Segmented review {case.case_id}: {details['background_status']}", flush=True)
        worker_identity = None if worker is None else worker.identity

    committed = write_correction_data(output / "corrections.jsonl", dataset)
    provenance = {
        "original_files": original_files, "stage1_inputs": input_files, "excluded_groups": sorted(exclude_groups),
        "teacher_weights": teacher, "segmentation_model": model,
        "correction_gate_sha256": sha256_json(asdict(cfg.correction)), "case_evidence": case_evidence,
        "source_a_background": {"metric": background_protocol.BACKGROUND_METRIC,
                                "dilation_kernel_px": 33, "min_valid_support_fraction": 0.10,
                                "source_index": 0, "code": _file_record(Path(background_protocol.__file__))},
        "mask_geometry_worker": worker_identity,
    }
    _write_json(output / "provenance.json", provenance)
    teacher_evidence = paired_teacher_evidence(reviewed)
    teacher_evidence.update(teacher_checkpoint_sha256=teacher_sha, teacher_policy_version=policy,
                            cases=len(cases), paired_ablation=True)
    _write_json(output / "teacher_evidence.json", teacher_evidence)
    result = {
        "schema": "semantic_correction_segmented_review_v1", "original_run": str(original),
        "base_manifest_sha256": original_run["base_manifest_sha256"], "teacher_weights": teacher["path"],
        "teacher_weights_sha256": teacher_sha, "teacher_policy_version": policy,
        "case_ids": original_run["case_ids"], "steps_per_arm": original_run["steps_per_arm"],
        "arms": _score_summary(reviewed, original_run), "approved_dataset": committed,
        "teacher_evidence": teacher_evidence, "provenance": _file_record(output / "provenance.json"),
        "ablation": _file_record(output / "ablation.jsonl"),
        "background_coverage": {
            "cases": len(cases),
            "original_cases_with_background": sum(raw[case.case_id, "A0"]["independent_before"]["background"] is not None
                                                  for case in cases),
            "rechecked_cases_with_background": sum(row["support_pixels"] is not None for row in case_evidence),
            "unavailable_reasons": dict(Counter(row["background_status"] for row in case_evidence
                                                if row["support_pixels"] is None)),
        },
    }
    _write_json(output / "run.json", result)
    return result
