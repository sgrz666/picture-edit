"""Run the Stage 1 repeatability study against an immutable image catalog."""
from __future__ import annotations

import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import random

from .config import SemanticRLConfig, assert_no_secrets, sha256_bytes, sha256_json
from .judge.auth import ImageAsset
from .judge.budget import BudgetExceeded
from .judge.client import JudgeClient, JudgeResult
from .correspondence import correspondence, task_prompt
from .judge.critique import critique_image, matched_crops
from .judge.prompts import PROMPT_VERSION
from .judge.rubric import RubricLock, generate_rubric


POSE_UPLOAD_CLASS = "pose_skeleton_render"


def content_class(group: dict) -> str:
    """The class a catalog declares for a group's source, inherited by its generated images."""
    value = group["source"]["upload_class"]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A catalog source needs an upload class")
    return value


def _asset(root: Path, record: dict, label: str, upload_class: str) -> ImageAsset:
    if record["upload_class"] != upload_class:
        raise ValueError("Study asset upload class differs from the locked catalog")
    raw = Path(record["path"])
    path = (root / raw).resolve()
    if raw.is_absolute() or not path.is_relative_to(root):
        raise ValueError("Study image must be beneath the catalog directory")
    return ImageAsset(label, path, upload_class, record["sha256"])


def _verified_bytes(asset: ImageAsset) -> bytes:
    data = asset.path.read_bytes()
    if sha256_bytes(data) != asset.sha256:
        raise ValueError("Study image SHA256 differs from the locked catalog")
    return data


def load_study_manifest(path: Path, cfg: SemanticRLConfig, *, require_candidates: bool = True) -> dict:
    """Validate every file before authorizing any paid request in a study.

    On-policy rollout catalogs carry no candidates yet and pass ``require_candidates=False``.
    """
    from io import BytesIO
    from PIL import Image

    root = path.resolve(strict=True).parent
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = manifest.pop("manifest_sha256", None)
    if expected != sha256_json(manifest):
        raise ValueError("Study manifest SHA256 differs")
    if (manifest["schema"] != "semantic_judge_stage1_v1" or manifest["pose_backend"] != "sdpose"
            or manifest["base_manifest_sha256"] != cfg.base_manifest_sha256):
        raise ValueError("Expected a Stage 1 catalog bound to the Qwen base and SDPose")
    h, w = manifest["hw"]
    if h < 32 or w < 32 or h % 32 or w % 32:
        raise ValueError("Expected a 32-pixel-aligned canvas")
    group_ids, candidate_ids, verified_assets, evaluated_images = set(), set(), set(), set()
    if not manifest["groups"]:
        raise ValueError("Empty Judge study")
    for group in manifest["groups"]:
        group_id, scene = group["group_id"], group["scene"]
        if not group_id or group_id in group_ids or scene not in ("single", "dual") or not group["prompt"].strip():
            raise ValueError("Invalid or duplicate study group")
        group_ids.add(group_id)
        correspondence(group)
        if (len(group["target_people"]) != (1 if scene == "single" else 2)
                or (require_candidates and not group["candidates"])):
            raise ValueError("Study group has no candidates or an incorrect target count")
        content = content_class(group)
        source = _asset(root, group["source"], "source", content)
        # Source A may keep its own rectangular canvas; the pose guide and candidates sit on the target canvas.
        assets = [(source, False), (_asset(root, group["pose"], "pose guide", POSE_UPLOAD_CLASS), True)]
        for candidate in group["candidates"]:
            candidate_id = candidate["candidate_id"]
            if not candidate_id or candidate_id in candidate_ids:
                raise ValueError("A candidate ID is missing or duplicated")
            candidate_ids.add(candidate_id)
            image = _asset(root, candidate["image"], "generated", content)
            observation = (source.sha256, assets[0][0].sha256, task_prompt(group), image.sha256)
            if observation in evaluated_images:
                raise ValueError("Duplicate candidate image under the same condition")
            evaluated_images.add(observation)
            assets.append((image, True))
        for asset, exact in assets:
            if (asset.path, asset.sha256) in verified_assets:
                continue
            data = _verified_bytes(asset)
            with Image.open(BytesIO(data)) as image:
                aligned = image.format == "PNG" and min(image.size) >= 32 and not any(side % 32 for side in image.size)
                if not aligned or (exact and image.size != (w, h)):
                    raise ValueError("Study assets must be PNGs on a 32-pixel canvas, with pose and candidates on the target canvas")
            verified_assets.add((asset.path, asset.sha256))
    return {**manifest, "manifest_sha256": expected}


def _json_line(stream, value: dict) -> None:
    assert_no_secrets(value, context="judge study")
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def _write_blind(directory: Path, items: list[tuple], *, seed: int) -> None:
    blind = directory / "blind"
    blind.mkdir(exist_ok=False)
    order = list(items)
    random.Random(seed).shuffle(order)
    key = {}
    with (blind / "ratings.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["blind_id", "region_id", "person_id", "body_part", "score", "visibility", "notes", "body_error", "defect_bbox"])
        for i, (group, candidate, source, pose, image, anchors) in enumerate(order, start=1):
            code = f"case-{i:04d}"
            item_dir = blind / code
            item_dir.mkdir()
            (item_dir / "task.txt").write_text(task_prompt(group), encoding="utf-8")
            key[code] = {"group_id": group["group_id"], "candidate_id": candidate["candidate_id"],
                         "candidate_sha256": image.sha256, "source_sha256": source.sha256, "pose_sha256": pose.sha256,
                         "regions": {a.region_id: [a.person_id, a.body_part] for a in anchors}}
            for role, asset in (("source", source), ("pose", pose), ("candidate", image)):
                (item_dir / f"{role}.png").write_bytes(_verified_bytes(asset))
            for region in anchors:
                writer.writerow([code, region.region_id, region.person_id, region.body_part, "", "", "", "", ""])
    with (directory / "blind_key.json").open("x", encoding="utf-8") as stream:
        _json_line(stream, key)
    (blind / "README.md").write_text(
        "# 人工盲评\n\n"
        "按 case 编号阅读原图、目标骨架和候选，填写 ratings.csv。左右手按人物自身区分，"
        "多人由目标画布左到右编号。4 自然，3 轻微瑕疵，2 明显缺陷，1 严重，0 结构崩坏。"
        "自然遮挡和分辨率不足时保留空分并填写 visibility 与原因。核对候选的同时参考原图和骨架。身体行另填 body_error（正常填 none），严重异常的 defect_bbox 填整图 0–1000 的 JSON 数组 [左,上,右,下]。\n",
        encoding="utf-8",
    )


def _fixture_response(*, prompt, images, schema_name, schema):
    """Deterministic offline schema fixture for exercising the study entry point."""
    from .judge.rubric import _STATIC_CRITERIA
    if schema_name == "rubric":
        return {"criteria": dict(_STATIC_CRITERIA), "preserve_constraints": []}
    payload = json.loads(prompt.rsplit("\n", maxsplit=1)[1])
    seed = int(sha256_bytes(next(data for label, data in images if label == "generated"))[:8], 16)
    rows = []
    for i, region in enumerate(payload["regions"]):
        evaluable = region["expected_visible"]
        score = (seed + i) % 5 if evaluable else None
        rows.append({
            **{key: region[key] for key in ("region_id", "person_id", "body_part")},
            "score": score, "visibility": "visible" if evaluable else "not_visible", "evaluable": evaluable,
            "confidence": 0.8, "bbox": (region["bbox"] or [200, 200, 800, 800]) if evaluable else None,
            "error_type": ("none" if score == 4 else "other") if evaluable else "unassessable",
            "visual_evidence": "Offline fixture", "diagnosis": "", "correction_prompt": "", "preserve_constraints": [],
        })
    if "hand_attributes" in schema["properties"]["regions"]["items"]["properties"]:
        from .judge.schema import HAND_WEIGHTS
        for row in rows:
            row["hand_attributes"] = ({key: {"score": row["score"], "evidence": "fixture"}
                                      for key in HAND_WEIGHTS}
                                      if row["evaluable"] and row["body_part"].endswith("_hand") else None)
    return {"regions": rows, "overall": seed % 5, "preservation": dict.fromkeys(
        ("pose", "identity", "clothing", "background"), None), "summary": "Offline fixture"}


def _within_budget(job):
    try:
        return job()
    except BudgetExceeded:
        return JudgeResult("not_run", None, "budget_exceeded", None)


def run_study(
    cfg: SemanticRLConfig,
    *,
    manifest_path: Path,
    output: Path,
    repeats: int = 3,
    mock: bool = False,
    prompt_version: str = PROMPT_VERSION,
) -> dict:
    from .calibration import judge_signature
    from .judge.backends import MockJudge
    from .judge_study_metrics import render_study_summary, summarize_study
    from .study_pose import build_anchors, match_candidate

    if cfg.region.credit_protocol != "legacy" and prompt_version == PROMPT_VERSION:
        from .judge.prompts import separated_version
        prompt_version = separated_version(cfg.judge)
    if repeats < 2:
        raise ValueError("Repeatability requires at least two independent calls")
    manifest = load_study_manifest(manifest_path, cfg)
    root, hw = manifest_path.resolve().parent, tuple(manifest["hw"])
    plans = []
    for group in manifest["groups"]:
        source = _asset(root, group["source"], "source", content_class(group))
        pose = _asset(root, group["pose"], "pose guide", POSE_UPLOAD_CLASS)
        anchors = build_anchors(group["target_people"], hw=hw, cfg=cfg.region)
        items = []
        for candidate in group["candidates"]:
            img = _asset(root, candidate["image"], "generated", source.upload_class)
            refs = match_candidate(group["target_people"], candidate["people"], anchors, hw=hw, cfg=cfg.region)
            items.append((candidate, img, refs))
        plans.append((group, source, pose, anchors, items))

    output.mkdir(parents=True, exist_ok=False)
    _write_blind(output, [
        (group, candidate, source, pose, img, anchors) for group, source, pose, anchors, items in plans
        for candidate, img, _ in items
    ], seed=manifest["seed"])
    mock = mock or cfg.judge.backend == "mock"
    judge_cfg = replace(cfg.judge, backend="mock") if mock else cfg.judge
    client = JudgeClient(judge_cfg, MockJudge(_fixture_response, revision="study-fixture-v1") if mock else None)
    print(
        f"Judge {client.backend.revision}: max_tokens={judge_cfg.max_tokens}, "
        f"concurrency={judge_cfg.concurrency}, rpm={judge_cfg.rpm}",
        flush=True,
    )
    before = client.ledger.summary() if client.ledger is not None else None
    rows, failure = [], None
    with (output / "rubrics.jsonl").open("x", encoding="utf-8") as rubric_log, (
        output / "judgments.jsonl"
    ).open("x", encoding="utf-8") as score_log:
        for group, source, pose, anchors, items in plans:
            if failure:
                rubric = JudgeResult("not_run", None, failure, None)
            else:
                rubric = _within_budget(lambda: generate_rubric(
                    client, source, pose, task_prompt(group), anchors,
                    dynamic=cfg.enable_dynamic_rubric, prompt_version=prompt_version,
                ))
            is_valid = isinstance(rubric, RubricLock)
            _json_line(rubric_log, {"group_id": group["group_id"], "status": "ok" if is_valid else rubric.status,
                                    "result": asdict(rubric) if is_valid else rubric.record()})
            rubric_log.flush()
            specs = [(candidate, img, refs, repeat) for candidate, img, refs in items for repeat in range(repeats)]
            if is_valid:
                results = client.evaluate_many([
                    lambda image=img, index=repeat, ref=refs: _within_budget(lambda: critique_image(
                        client, rubric, image, source=source, pose=pose, repeat_index=index,
                        crop_boxes=matched_crops(rubric, ref),
                    ))
                    for _, img, refs, repeat in specs
                ])
            else:
                reason = rubric.error if rubric.status == "not_run" else "rubric_invalid"
                results = [JudgeResult("not_run", None, reason, None)] * len(specs)
            for (candidate, _, refs, index), result in zip(specs, results, strict=True):
                if result.error == "budget_exceeded":
                    failure = result.error
                row = {"group_id": group["group_id"], "candidate_id": candidate["candidate_id"],
                       "scene": group["scene"], "steps": candidate["steps"], "repeat_index": index,
                       "reference_regions": refs, "result": result.record()}
                _json_line(score_log, row)
                rows.append(row)
            score_log.flush()
            ok = sum(result.status == "ok" for result in results)
            print(f"Judge {group['group_id']}: {ok}/{len(results)} valid repetitions", flush=True)

    stats = summarize_study(rows, expected_repeats=repeats)
    expected_candidates = sum(len(g["candidates"]) for g in manifest["groups"])
    missing_rows = stats["repeat_coverage"]["missing_repeats"]
    if failure:
        stats["gate"]["passed"] = None
    stats.update(
        model=client.backend.model, model_revision=client.backend.revision, prompt_version=prompt_version,
        evidence_sha256={name: sha256_bytes((output / name).read_bytes())
                         for name in ("blind_key.json", "judgments.jsonl", "rubrics.jsonl")},
        backend=judge_cfg.backend, min_confidence=cfg.region.min_confidence, judge_signature=judge_signature(cfg),
        manifest_sha256=manifest["manifest_sha256"], mock=mock, failure=failure,
        expected_candidates=expected_candidates, missing_rows=missing_rows,
        request_settings={"max_tokens": judge_cfg.max_tokens, "concurrency": judge_cfg.concurrency,
                          "rpm": judge_cfg.rpm, "mode": judge_cfg.input_mode,
                          "reasoning_effort": judge_cfg.reasoning_effort},
        paid_budget_before=before, paid_budget_after=client.ledger.summary() if client.ledger is not None else None,
    )
    with (output / "study.json").open("x", encoding="utf-8") as stream:
        _json_line(stream, stats)
    report_heading, _, report_body = render_study_summary(stats).partition("\n\n")
    protocol = [
        f"合成数据集 SHA256 为 `{manifest['manifest_sha256']}`。"
        f"共 {expected_candidates} 张候选，每张计划评分 {repeats} 次，"
        f"实际进入 Critique {stats['repeat_coverage']['attempted_repeats']} 次。",
        f"Judge 版本 `{client.backend.revision}`，提示词版本 `{prompt_version}`。",
        f"每次请求输出上限 {judge_cfg.max_tokens} tokens，并发 {judge_cfg.concurrency}，"
        f"限流 {judge_cfg.rpm} 次/分钟。",
    ]
    if mock:
        protocol.append("本次使用离线固定返回，仅验证分析链路。")
    if failure:
        protocol.append(f"中止状态为 `{failure}`，尚有 {missing_rows} 条评分待执行。")
    if before and stats["paid_budget_after"]:
        after = stats["paid_budget_after"]
        protocol.append(
            f"共享账本本次新增 {after['request_count'] - before['request_count']} 次真实请求（含 Rubric 和重试），"
            f"供应商上报 {after['total_tokens'] - before['total_tokens']} tokens，"
            f"峰时费用上界 ¥{after['cost_cny_upper_bound'] - before['cost_cny_upper_bound']:.5f}。"
        )
    (output / "judge_stage1.md").write_text(
        "\n\n".join((report_heading, "\n".join(protocol), report_body)), encoding="utf-8",
    )
    return stats
