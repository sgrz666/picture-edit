"""Run budget-matched Teacher corrections using locked Judge receipts."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
import statistics

from PIL import Image, ImageDraw, ImageFont
import torch

from src.data.canvas_contract import CanvasSpec
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker

from .catalog import load_source_canvas, load_target_canvas
from .config import SemanticRLConfig, assert_no_secrets, claim_directory, sha256_bytes
from .correction import CORRECTION_NAMES, MASK_GUIDED_ARM, TEACHER_ARMS, ablation_prompt, generate_correction, mask_guided_prompt
from .judge.auth import ImageAsset
from .judge.client import JudgeClient
from .judge.critique import critique_image, matched_crops
from .correspondence import task_prompt, correspondence
from .judge.rubric import RubricLock
from .judge.schema import ANATOMY_ERRORS, RegionSpec
from .judge_study import POSE_UPLOAD_CLASS, _asset, content_class, load_study_manifest
from .output_image import save_generated
from .regions import build_spatial_credit
from .rewards import build_reward_target, load_reward_bank, score_global_rewards
from .runtime import load_pipeline
from .spatial_rl import _read_image, _write_json
from .study_pose import match_candidate


ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "A6")
_REPAIR_PARTS = ("left_hand", "right_hand", "face", "interaction")


@dataclass(frozen=True)
class RepairCase:
    case_id: str
    scene: str
    group_id: str
    source: ImageAsset
    pose: ImageAsset
    failed: ImageAsset
    rubric: RubricLock
    target_people: list[dict]
    before_people: list[dict]
    before: dict
    region: dict
    hw: tuple[int, int]
    target_canvas: CanvasSpec | None = None
    source_canvas: CanvasSpec | None = None
    person_mapping: list | None = None


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _rubrics(path: Path) -> dict[str, RubricLock]:
    locks = {}
    for row in _jsonl(path):
        if row["status"] != "ok":
            continue
        payload = dict(row["result"])
        payload["regions"] = tuple(RegionSpec(**region) for region in payload["regions"])
        payload["reference_shas"] = tuple(payload["reference_shas"])
        lock = RubricLock(**payload)
        lock.check()
        if row["group_id"] in locks:
            raise ValueError("Duplicate group rubric")
        locks[row["group_id"]] = lock
    return locks


def _bad_region(critiques: list[dict], min_confidence: float):
    by_region = defaultdict(list)
    for critique in critiques:
        for region in critique["regions"]:
            if ((region["body_part"] in _REPAIR_PARTS or region.get("error_type") in ANATOMY_ERRORS)
                    and region["evaluable"] and region["confidence"] >= min_confidence):
                by_region[region["region_id"]].append((region, critique))
    options = []
    for entries in by_region.values():
        median = statistics.median(region["score"] for region, _ in entries)
        if len(entries) < 2 or median > 2:
            continue
        actionable = [(region, critique) for region, critique in entries
                      if region["correction_prompt"].strip() and abs(region["score"] - median) <= 0.5]
        if actionable:
            candidate = min(actionable, key=lambda pair: (abs(pair[0]["score"] - median), -pair[0]["confidence"]))
            options.append(candidate)
    if not options:
        return None
    return min(options, key=lambda pair: (pair[0].get("error_type") not in ANATOMY_ERRORS,
                                         pair[0]["body_part"] in ("left_hand", "right_hand"), pair[0]["score"]))


def enumerate_repair_cases(
    cfg: SemanticRLConfig, inputs: list[tuple[Path, Path, Path]], *,
    exclude_groups: set[str], case_id: str | None = None,
) -> list[tuple[RepairCase, list[dict]]]:
    """Every candidate with a repeated, confidently localized defect, paired with its receipts."""
    found, seen = [], set()
    for manifest, judgments, rubric_file in inputs:
        catalog = load_study_manifest(manifest, cfg)
        locks = _rubrics(rubric_file)
        root, hw = manifest.resolve().parent, tuple(catalog["hw"])
        receipts = defaultdict(list)
        for row in _jsonl(judgments):
            if row["result"]["status"] == "ok":
                receipts[row["candidate_id"]].append(row)
        for group in catalog["groups"]:
            group_id = group["group_id"]
            if group_id in exclude_groups or group_id not in locks:
                continue
            source = _asset(root, group["source"], "source", content_class(group))
            pose = _asset(root, group["pose"], "pose guide", POSE_UPLOAD_CLASS)
            lock = locks[group_id]
            if (source.sha256, pose.sha256) != lock.reference_shas or task_prompt(group) != lock.original_prompt:
                raise ValueError("Judge lock differs from the loaded repair condition")
            for candidate in group["candidates"]:
                cid = candidate["candidate_id"]
                if cid in seen or Path(cid).name != cid or cid in (".", "..") or "\\" in cid:
                    raise ValueError("Duplicate or unsafe repair case ID")
                seen.add(cid)
                if case_id is not None and cid != case_id:
                    continue
                judged = receipts[cid]
                if any(r["result"]["rubric_sha"] != lock.sha256 or r["group_id"] != group_id
                       or r["steps"] != candidate["steps"] for r in judged):
                    raise ValueError("Repair candidate used a different rubric or sampling identity")
                bad = _bad_region([r["result"]["data"] for r in judged], cfg.correction.min_confidence)
                if bad is None:
                    continue
                region, prior = bad
                failed = _asset(root, candidate["image"], "failed image", source.upload_class)
                case = RepairCase(cid, group["scene"], group_id, source, pose, failed, lock,
                                  group["target_people"], candidate["people"], prior, region, hw,
                                  load_target_canvas(catalog), load_source_canvas(catalog), correspondence(group))
                found.append((case, judged))
    return found


def select_repair_cases(
    cfg: SemanticRLConfig, inputs: list[tuple[Path, Path, Path]], *,
    count: int, seed: int, exclude_groups: set[str], case_id: str | None = None,
) -> list[RepairCase]:
    """Select candidates with a repeated, confidently localized defect."""
    buckets = defaultdict(list)
    for case, _ in enumerate_repair_cases(cfg, inputs, exclude_groups=exclude_groups, case_id=case_id):
        part = case.region["body_part"] if case.region["body_part"] in ("face", "interaction", "body") else "hand"
        buckets[case.scene, part].append(case)

    rng = random.Random(seed)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    matches, used_groups = [], defaultdict(int)
    order = (("single", "hand"), ("dual", "hand"), ("dual", "interaction"), ("single", "face"), ("dual", "face"),
             ("single", "body"), ("dual", "body"))
    while len(matches) < count:
        before = len(matches)
        for key in order:
            eligible = [c for c in buckets[key] if used_groups[c.group_id] < 2]
            if eligible and len(matches) < count:
                case = eligible[0]
                buckets[key].remove(case)
                matches.append(case)
                used_groups[case.group_id] += 1
        if len(matches) == before:
            raise ValueError(f"Found {len(matches)} of {count} requested independently scored repair cases")
    return matches


def _independent(image, people, case, target, bank, cfg):
    refs = match_candidate(case.target_people, people, case.rubric.regions, hw=case.hw, cfg=cfg.region)
    scores, details = score_global_rewards(image, people, target, bank, judge_data=None)
    hand_refs = [refs[region.region_id] for region in case.rubric.regions
                 if region.expected_visible and region.body_part in ("left_hand", "right_hand")]
    if case.region["body_part"] in ("left_hand", "right_hand"):
        hand_refs = [refs[case.region["region_id"]]]
    measurable = [row["hand_plausibility"] for row in hand_refs if row["hand_plausibility"] is not None]
    complete_hands = bool(hand_refs) and len(measurable) == len(hand_refs)
    return {
        "pose_oks": scores["pose"],
        "identity_cosine": (2 * scores["identity"] - 1
                            if scores["identity"] is not None and details["id_missing"] == 0 else None),
        "background": scores["background"],
        "background_reference": "source_a",
        "background_source_index": 0,
        "hand_plausibility": statistics.mean(measurable) if complete_hands else None,
        "hand_plausibility_status": ("candidate_miss" if any(not row["detectable"] for row in hand_refs)
                                     else "measured" if complete_hands else "unmeasurable"),
    }, refs


def _shuffled(case, cases, rng):
    options = [other for other in cases if other.group_id != case.group_id
               and other.region["correction_prompt"] != case.region["correction_prompt"]]
    if not options:
        return None
    matched = [other for other in options if other.scene == case.scene
               and other.region["body_part"] == case.region["body_part"]]
    return rng.choice(matched or options)


def _asset_record(asset: ImageAsset) -> dict:
    return {"path": str(asset.path.resolve()), "sha256": asset.sha256, "upload_class": asset.upload_class}


def _dataset_row(case, candidate, gate, after, references, support, cfg, teacher_sha, policy, *,
                 mask_file: Path | None = None) -> dict | None:
    # SFT needs a localized, observable corrected ROI. Never train on a penalty-only fallback mask.
    credit = build_spatial_credit(case.rubric.regions, references, after, hw=case.hw,
                                 cfg=replace(cfg.region, credit_protocol="legacy"),
                                 background_support=support)
    error = credit.masks[credit.region_ids.index(case.region["region_id"])]
    if not bool(error.any()):
        return None
    groups = {
        "hands": ("left_hand", "right_hand", "interaction"), "face": ("face",),
        "body": ("body",), "background": ("background",),
    }
    region_masks = {}
    for name, parts in groups.items():
        indices = [i for i, region in enumerate(case.rubric.regions) if region.body_part in parts]
        region_masks[name] = credit.masks[indices].sum(dim=0).clamp(0, 1)
    mask_file = mask_file or candidate["image"].path.parent / "error_mask.pt"
    mask_file.parent.mkdir(parents=True, exist_ok=True)
    with mask_file.open("xb") as stream:
        torch.save({"error_mask": error, "region_masks": region_masks}, stream)
    return {
        "schema": "semantic_correction_v1", "case_id": case.case_id, "arm": candidate["arm"],
        "original_prompt": case.rubric.original_prompt, "correction_prompt": case.region["correction_prompt"],
        "target_region_id": case.region["region_id"], "target_hw": list(case.hw),
        "source": _asset_record(case.source), "pose": _asset_record(case.pose), "failed": _asset_record(case.failed),
        "corrected": _asset_record(candidate["image"]),
        "error_mask": {"path": str(mask_file.resolve()), "sha256": sha256_bytes(mask_file.read_bytes())},
        "rubric_sha256": case.rubric.sha256, "teacher_policy_version": policy,
        "teacher_checkpoint_sha256": teacher_sha, "sampler": candidate["sampler"],
        "critique_before": case.before, "critique_after": after, "gate": gate,
    }


def _caption_font():
    for name in ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc", "msyh.ttc", "simhei.ttf",
                 "PingFang.ttc", "DroidSansFallbackFull.ttf"):
        try:
            return ImageFont.truetype(name, 14)
        except OSError:
            continue
    return None


def _comparison(cases, records, path):
    by_case = {(row["case_id"], row["arm"]): row for row in records}
    # Present the failed sample next to every generated arm.
    arms = list(dict.fromkeys(row["arm"] for row in records))
    font = _caption_font()
    fallback = dict(zip(ARMS + (MASK_GUIDED_ARM,), (
        "Regenerate with original prompt", "Add quality instructions", "Specify region only",
        "Specify region and defect", "Add detailed repair prompt", "Repair prompt + failed image",
        "Feedback from another case", "Repair prompt + failed image + mask",
    ), strict=True))
    edge, row_height = 256, 304
    board = Image.new("RGB", ((len(arms) + 1) * edge, row_height * len(cases)), "#eceff1")
    draw = ImageDraw.Draw(board)
    for index, case in enumerate(cases):
        y = row_height * index
        rows = [("修复前原图" if font else "Original", case.case_id, _read_image(case.failed))]
        for arm in arms:
            row = by_case[case.case_id, arm]
            with Image.open(row["generated"]["path"]) as generated:
                caption = CORRECTION_NAMES[arm] if font else fallback[arm]
                status = ("质量门通过" if row["gate"]["passed"] else "质量门未通过") if font else (
                    "Gate passed" if row["gate"]["passed"] else "Gate failed")
                rows.append((caption, status, generated.convert("RGB")))
        for column, (caption, status, image) in enumerate(rows):
            x = column * edge
            draw.text((x + 5, y + 2), caption, fill="#162332", font=font)
            draw.text((x + 5, y + 23), status, fill="#486068", font=font)
            image.thumbnail((edge - 6, edge - 6))
            board.paste(image, (x + (edge - image.width) // 2, y + 48))
    with path.open("xb") as stream:
        board.save(stream, format="PNG")


def run_corrections(
    cfg: SemanticRLConfig,
    *,
    inputs: list[tuple[Path, Path, Path]],
    output: Path,
    device: str,
    sdpose_python: Path,
    teacher_weights: Path,
    teacher_sha: str,
    count: int = 16,
    steps: int = 20,
    exclude_groups: set[str] | None = None,
    single_mode: str | None = None,
    case_id: str | None = None,
    arms: tuple[str, ...] | None = None,
    cases: list[RepairCase] | None = None,
    comparators: tuple[str, ...] = ("A0", "A1", "A6"),
    foreground: dict | None = None,
    target_canvas: CanvasSpec | None = None,
    source_canvas: CanvasSpec | None = None,
) -> dict:
    """Generate Teacher corrections.

    ``arms`` defaults to the A0–A6 ablation; ``cases`` supplies preselected repair cases instead
    of the bucketed selection; ``foreground`` supplies segmented Source A support and
    ``target_canvas`` the content placement of a padded output canvas.
    """
    cfg.require_single_prompt()
    from .correction_data import write_correction_data
    from .gates import evaluate_correction_gate, paired_teacher_evidence

    selected = ARMS if single_mode is None else ("A4" if single_mode == "prompt_only" else "A5",)
    arms = tuple(selected if arms is None else arms)
    if (not cfg.enable_semantic_correction or cfg.correction.max_rounds != 1 or count < 1 or steps < 1
            or not arms or len(set(arms)) != len(arms) or any(arm not in (*ARMS, MASK_GUIDED_ARM) for arm in arms)
            or (single_mode is not None and len(arms) != 1)):
        raise ValueError("Correction requires one round and known, distinct arms with positive case and step counts")
    cfg.lora.init_from, cfg.lora.init_sha256 = str(teacher_weights.resolve(strict=True)), teacher_sha
    if cases is None:
        cases = select_repair_cases(cfg, inputs, count=count, seed=cfg.seed,
                                    exclude_groups=exclude_groups or set(), case_id=case_id)
    claim_directory(output)
    _write_json(output / "config.json", cfg.to_dict())
    _write_json(output / "selected_cases.json", {"cases": [
        {"case_id": case.case_id, "group_id": case.group_id, "scene": case.scene, "region_id": case.region["region_id"],
         "score": case.region["score"], "rubric_sha256": case.rubric.sha256, "failed": _asset_record(case.failed),
         "seed_by_case": cfg.seed + 10000 + index}
        for index, case in enumerate(cases)
    ]})
    pipe, base_sha, policy, loading = load_pipeline(cfg, device, train_lora=True)
    pipe.transformer.requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    client = JudgeClient(cfg.judge)
    budget_before = client.ledger.summary() if client.ledger is not None else None
    records, dataset = [], []
    pending: dict[Future, dict] = {}
    shuffle_rng = random.Random(cfg.seed ^ 0xA6)

    with SDPoseWorker(sdpose_python, device=device) as worker, (
        output / "ablation.jsonl"
    ).open("x", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=cfg.judge.concurrency) as executor:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)

        def collect(future):
            candidate = pending.pop(future)
            case, arm = candidate["case"], candidate["arm"]
            judged = future.result()
            if judged.rubric_sha != case.rubric.sha256:
                raise ValueError("Teacher output was judged using a different rubric")
            approved_row = None
            if judged.status == "ok":
                gate = evaluate_correction_gate(
                    case.before, judged.data, region_id=case.region["region_id"],
                    independent_before=candidate["before"], independent_after=candidate["after"], cfg=cfg.correction,
                )
                if arm in TEACHER_ARMS and gate["passed"]:
                    approved_row = _dataset_row(
                        case, candidate, gate, judged.data, candidate["references"], candidate["support"],
                        cfg, teacher_sha, policy,
                    )
                    if approved_row is not None:
                        dataset.append(approved_row)
            else:
                gate = {"passed": False, "reasons": ["judge_invalid"], "target": {"delta": None}}
            row = {
                "case_id": case.case_id, "scene": case.scene, "group_id": case.group_id,
                "target_region_id": case.region["region_id"], "arm": arm, "method": CORRECTION_NAMES[arm],
                "mode": candidate["mode"],
                "prompt": candidate["prompt"], "shuffled_case": candidate["shuffled_case"],
                "source": _asset_record(case.source), "pose": _asset_record(case.pose),
                "failed": _asset_record(case.failed), "generated": _asset_record(candidate["image"]),
                "export": candidate["export"],
                "sampler": candidate["sampler"], "critique_before": case.before, "judge_after": judged.record(),
                "independent_before": candidate["before"], "independent_after": candidate["after"],
                "gate": gate, "training_eligible": approved_row is not None,
            }
            assert_no_secrets(row, context="correction ablation")
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            records.append(row)

        for index, case in enumerate(cases):
            directory = output / "cases" / case.case_id
            directory.mkdir(parents=True, exist_ok=False)
            target = build_reward_target(_read_image(case.source), case.target_people, bank, hw=case.hw,
                                         foreground=foreground, target_canvas=case.target_canvas or target_canvas,
                                         source_canvas=case.source_canvas or source_canvas, person_mapping=case.person_mapping)
            before, refs_before = _independent(_read_image(case.failed), case.before_people, case, target, bank, cfg)
            support = None if target.background is None else target.background.support
            shuffled = _shuffled(case, cases, shuffle_rng)
            seed = cfg.seed + 10000 + index
            for arm in arms:
                if arm == MASK_GUIDED_ARM:
                    mode, prompt = "mask_guided", mask_guided_prompt(case.rubric.original_prompt, case.region)
                else:
                    mode, prompt = ablation_prompt(arm, case.rubric.original_prompt, case.region,
                                                   None if shuffled is None else shuffled.region)
                mode = single_mode or mode
                mask = None
                if mode == "mask_guided":
                    if case.region["error_type"] in ANATOMY_ERRORS:
                        # Fail closed instead of painting the entire person on a localization error.
                        from .regions import body_defect_region
                        import numpy as np
                        pixels = np.zeros(case.hw, dtype=np.float32)
                        _, reason = body_defect_region(refs_before[case.region["region_id"]], case.region["bbox"],
                                                       [case.region["error_type"]], pixels=pixels, cfg=cfg.region)
                        if reason != "localized_body_defect":
                            raise ValueError("Mask-guided body repair needs a validated defect box")
                        mask = torch.from_numpy(pixels)
                    else:
                        credit = build_spatial_credit(case.rubric.regions, refs_before, case.before, hw=case.hw,
                                                      cfg=cfg.region, background_support=support)
                        mask = credit.masks[credit.region_ids.index(case.region["region_id"])]
                    if not bool(mask.any()):
                        raise ValueError("Mask-guided correction requires a verified original error region")
                frame, sampler = generate_correction(
                    pipe, source=case.source.path, pose=case.pose.path,
                    failed=None if mode == "prompt_only" else case.failed.path, prompt=prompt,
                    mode=mode, seed=seed, steps=steps, hw=case.hw, base_sha256=base_sha,
                    policy_version=policy, error_mask=mask,
                )
                arm_dir = directory / arm
                arm_dir.mkdir()
                saved = save_generated(arm_dir / "corrected.png", frame, case.target_canvas or target_canvas,
                                       root=output, upload_class=case.source.upload_class)
                aligned = saved.get("canvas_image", saved["image"])
                generated = ImageAsset("generated", output / aligned["path"], case.source.upload_class, aligned["sha256"])
                after, references = _independent(frame, worker.detect(frame)["people"], case, target, bank, cfg)
                future = executor.submit(critique_image, client, case.rubric, generated, source=case.source,
                                         pose=case.pose, crop_boxes=matched_crops(case.rubric, references))
                pending[future] = {
                    "case": case, "arm": arm, "mode": mode, "prompt": prompt, "image": generated,
                    "export": saved,
                    "before": before, "after": after, "references": references, "support": support, "sampler": sampler,
                    "shuffled_case": shuffled.case_id if arm == "A6" and shuffled is not None else None,
                }
                for finished in tuple(pending):
                    if finished.done():
                        collect(finished)
            print(f"Generated correction case {index + 1}/{len(cases)}", flush=True)
        for future in as_completed(tuple(pending)):
            collect(future)

    data = write_correction_data(output / "corrections.jsonl", dataset)
    evidence = paired_teacher_evidence(records, comparators=comparators) if single_mode is None else {
        "stable": False, "reason": "paired_controls_absent",
    }
    evidence.update(
        teacher_checkpoint_sha256=teacher_sha, teacher_policy_version=policy,
        cases=len(cases), paired_ablation=single_mode is None,
    )
    _write_json(output / "teacher_evidence.json", evidence)
    _comparison(cases, records, output / "correction_comparison.png")
    arms_summary = {}
    for arm in arms:
        matching = [row for row in records if row["arm"] == arm]
        gains = [row["gate"]["target"]["delta"] for row in matching if row["gate"]["target"]["delta"] is not None]
        arms_summary[arm] = {
            "method": CORRECTION_NAMES[arm],
            "attempted": len(matching), "valid_judgments": sum(row["judge_after"]["status"] == "ok" for row in matching),
            "quality_passes": sum(row["gate"]["passed"] for row in matching),
            "median_target_gain": statistics.median(gains) if gains else None,
        }
    result = {
        "schema": "semantic_correction_ablation_v1", "base_manifest_sha256": base_sha,
        "teacher_weights": str(teacher_weights), "teacher_weights_sha256": teacher_sha,
        "teacher_loading": loading, "teacher_policy_version": policy,
        "case_ids": [case.case_id for case in cases], "steps_per_arm": steps,
        "arms": arms_summary, "approved_dataset": data, "evaluator": evaluator,
        "teacher_evidence": evidence, "judge_budget_before": budget_before,
        "judge_budget_after": client.ledger.summary() if client.ledger is not None else None,
    }
    _write_json(output / "run.json", result)
    return result
