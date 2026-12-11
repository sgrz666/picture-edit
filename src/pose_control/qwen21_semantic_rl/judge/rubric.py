"""Generate and bind a rubric using only pre-rollout conditions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json

from ..config import sha256_json
from .auth import ImageAsset
from .client import JudgeClient, JudgeResult
from .prompts import PROMPT_VERSION, RUBRIC_PROMPT_V1
from .schema import RUBRIC_SCHEMA, RegionSpec, validate_rubric


_STATIC_CRITERIA = {
    "hand_anatomy": "Count distinct digits, inspect their joints, and check connection to each wrist.",
    "hand_interaction": "Check contact with the other person's hand or named objects against the reference.",
    "face_quality": "Check coherent features and natural facial structure and texture.",
    "spatial_relation": "Cross-check relative depth, occlusion, person ownership and collisions.",
    "pose_alignment": "Compare each person's visible pose and position with the target.",
    "identity_preservation": "Keep the person's facial identity, hairstyle and clothes from the source.",
    "background_preservation": "Retain the source scene and untreated visible regions.",
}


@dataclass(frozen=True)
class RubricLock:
    criteria: dict
    regions: tuple[RegionSpec, ...]
    original_prompt: str
    reference_shas: tuple[str, ...]
    model_revision: str
    prompt_version: str
    sha256: str

    def check(self) -> None:
        record = asdict(self)
        sha256 = record.pop("sha256")
        if sha256_json(record) != sha256:
            raise ValueError("Locked rubric changed")


def generate_rubric(
    client: JudgeClient,
    source: ImageAsset,
    pose: ImageAsset,
    original_prompt: str,
    regions: tuple[RegionSpec, ...],
    *,
    interaction: ImageAsset | None = None,
    dynamic: bool = True,
    prompt_version: str = PROMPT_VERSION,
    repeat_index: int = 0,
) -> RubricLock | JudgeResult:
    if not 1 <= len(regions) <= 16 or len({region.region_id for region in regions}) != len(regions):
        raise ValueError("A rubric needs 1–16 unique condition regions")
    images = (source, pose) if interaction is None else (source, pose, interaction)
    fields = {"original_prompt": original_prompt, "regions": [asdict(r) for r in regions]}
    if dynamic:
        result = client.evaluate(
            RUBRIC_PROMPT_V1 + "\n" + json.dumps(fields, ensure_ascii=False),
            images, schema_name="rubric", schema=RUBRIC_SCHEMA, validator=validate_rubric,
            repeat_index=repeat_index, prompt_version=prompt_version,
        )
        if result.status != "ok":
            return result
        criteria = result.data
    else:
        criteria = {"criteria": dict(_STATIC_CRITERIA), "preserve_constraints": []}
    fields.update(
        criteria=criteria, reference_shas=tuple(i.sha256 for i in images),
        model_revision=client.backend.revision, prompt_version=prompt_version,
    )
    return RubricLock(**{**fields, "regions": regions}, sha256=sha256_json(fields))
