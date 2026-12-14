"""Construct source/guide/candidate and crop modes for one frozen rubric."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from typing import Mapping

from .auth import Crop, ImageAsset
from .client import JudgeClient, JudgeResult
from .prompts import ANATOMY_PROMPT, ANATOMY_VERSION, CRITIQUE_PROMPT_V1, HAND_PROMPT, HAND_VERSION
from .rubric import RubricLock
from .schema import critique_schema, validate_box, validate_critique


def _crop_bounds(box: tuple[int, int, int, int], margin: float) -> tuple[int, int, int, int]:
    validate_box(box)
    if not 0 <= margin <= 1:
        raise ValueError("Expected a crop margin between 0 and 1")
    x1, y1, x2, y2 = box
    w, h = margin * (x2 - x1), margin * (y2 - y1)
    return max(0, math.floor(x1 - w)), max(0, math.floor(y1 - h)), min(1000, math.ceil(x2 + w)), min(1000, math.ceil(y2 + h))


def matched_crops(rubric, references):
    """Use the same candidate geometry for calibration, rollout, repeats and corrections."""
    if rubric.prompt_version not in (ANATOMY_VERSION, HAND_VERSION):
        return None
    return {key: row["bbox_1000"] for key, row in references.items()
            if row.get("matched") and row.get("detectable") and row.get("bbox_1000") is not None}


def critique_image(
    client: JudgeClient,
    rubric: RubricLock,
    generated: ImageAsset,
    *,
    source: ImageAsset | None = None,
    pose: ImageAsset | None = None,
    interaction: ImageAsset | None = None,
    mode: int | None = None,
    repeat_index: int = 0,
    crop_boxes: Mapping[str, tuple[int, int, int, int]] | None = None,
) -> JudgeResult:
    rubric.check()
    if client.backend.revision != rubric.model_revision:
        raise ValueError("Judge revision differs from the locked rubric")
    mode = client.cfg.input_mode if mode is None else mode
    if mode not in (1, 2, 3, 4):
        raise ValueError("Unknown judge input mode")
    images: list[ImageAsset | Crop] = []
    if mode >= 3:
        if source is None or pose is None or (source.sha256, pose.sha256) != rubric.reference_shas[:2]:
            raise ValueError("Critique source and pose must match the locked rubric")
        images.extend((source, pose))
    if mode == 4:
        if interaction is None or (interaction.sha256,) != rubric.reference_shas[2:]:
            raise ValueError("Interaction reference must match the locked rubric")
        images.append(interaction)
    images.append(generated)
    granular = rubric.prompt_version == HAND_VERSION
    anatomy = granular or rubric.prompt_version == ANATOMY_VERSION
    if mode >= 2 and anatomy:
        from io import BytesIO
        from PIL import Image
        from .strict import context_box

        with Image.open(BytesIO(generated.path.read_bytes())) as candidate:
            hw = candidate.size[::-1]
        images.append(Crop(generated, "lower_body", (0, 520, 1000, 1000)))
        for spec in rubric.regions:
            if spec.body_part not in ("left_hand", "right_hand", "face", "interaction"):
                continue
            boxes = [b for b in (spec.bbox, (crop_boxes or {}).get(spec.region_id)) if b is not None]
            if boxes:
                size = {"face": 144, "interaction": 224}.get(spec.body_part, 112)
                images.append(Crop(generated, spec.region_id, context_box(boxes, hw, size)))
    elif mode >= 2:
        supplied = crop_boxes or {}
        for spec in rubric.regions:
            bbox = supplied.get(spec.region_id, spec.bbox)
            if bbox is not None and spec.body_part in ("left_hand", "right_hand", "face", "interaction"):
                images.append(Crop(generated, spec.region_id, _crop_bounds(bbox, client.cfg.crop_margin)))
    payload = {"rubric": rubric.criteria, "original_prompt": rubric.original_prompt,
               "regions": [asdict(r) for r in rubric.regions]}
    instructions = CRITIQUE_PROMPT_V1 + (ANATOMY_PROMPT if anatomy else "") + (HAND_PROMPT if granular else "")
    return client.evaluate(
        instructions + "\n" + json.dumps(payload, ensure_ascii=False),
        images, schema_name="critique", schema=critique_schema(anatomy, granular),
        validator=lambda result: validate_critique(result, rubric.regions, hand_attributes=granular),
        mode=mode, rubric_sha=rubric.sha256, repeat_index=repeat_index,
        score_logprobs=True, prompt_version=rubric.prompt_version,
    )
