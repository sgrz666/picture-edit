"""Frozen SDPose, glintr100, and Source A background constraints for Qwen LoRA."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from src.data.canvas_contract import CanvasSpec, native_pad
from src.pose_control.qwen21_full.native_rl.background import prepare_source_background
from src.pose_control.qwen21_full.native_rl.rewards import ImageRewardBank, RewardTarget, _head_box, score_candidate

from .correspondence import target_identities
from .judge.schema import ANATOMY_ERRORS
from .judge.strict import SEVERE
from .study_pose import _read_people, _target_poses


IDENTITY_SHA256 = {
    "scrfd_10g_bnkps.onnx": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    "glintr100.onnx": "4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
}

_JUDGE_PARTS = {"left_hand": "hand", "right_hand": "hand", "face": "face",
                "body": "body", "interaction": "interaction", "background": "background"}


def judge_reward_dimensions(data: dict | None) -> dict[str, float | None]:
    """Expose independent Judge scores for the global GRPO and GDPO controls."""
    preservation = {} if data is None else data["preservation"]
    groups = {part: [] for part in _JUDGE_PARTS.values()}
    for row in () if data is None else data["regions"]:
        if row["evaluable"] and row["confidence"] >= 0.5:
            value = row.get("score_value", row["score"])
            groups[_JUDGE_PARTS[row["body_part"]]].append(float(value) / 4)
    return {
        "overall": None if data is None else float(data["overall"]) / 4,
        "judge_overall": (
            None
            if data is None
            else float(data.get("overall_score_value", data["overall"])) / 4
        ),
        **{f"judge_{name}": mean(values) if values else None for name, values in groups.items()},
        **{f"preserve_{name}": None if preservation.get(name) is None else float(preservation[name]) / 4
           for name in ("pose", "identity", "clothing", "background")},
    }


def reward_channels(values, data, *, min_confidence):
    """Independent continuous signals; invalid/missing anatomy evidence cannot clear a quality gate."""
    rows = [] if data is None else data["regions"]
    bodies = [r for r in rows if r["body_part"] == "body"]
    flags = [r["region_id"] for r in bodies if r["error_type"] in ANATOMY_ERRORS]
    verified = bool(bodies) and all(r["evaluable"] and r["confidence"] >= min_confidence
                                    and r["error_type"] == "none" and r["score"] > 1 for r in bodies)
    anatomy = 0.0 if flags else (1.0 if verified else None)
    return {
        "anatomy": anatomy, "anatomy_gate": "reject" if flags else "pass" if verified else "review",
        "defects": flags,
        "hand": values.get("judge_hand"), "face": values.get("judge_face"),
        "interaction": values.get("judge_interaction"),
        "preservation": {key: values.get(key) for key in ("pose", "identity", "preserve_clothing", "background")},
        "overall_diagnostic": values.get("overall"),
    }


def severe_regions(data, names):
    """Keep raw scores for group statistics, suppress promotion of a severely defective ROI."""
    bad = {r["region_id"] for r in (data or {}).get("regions", [])
           if (r["error_type"] in SEVERE or r["error_type"] in ANATOMY_ERRORS
               or r["visibility"] == "missing_abnormal" or r["score"] is not None and r["score"] <= 1)}
    return [name.removesuffix("_defect") in bad for name in names]


def load_reward_bank(models_root: str | Path, worker) -> tuple[ImageRewardBank, dict]:
    root = Path(models_root)
    assets = {}
    for filename, expected in IDENTITY_SHA256.items():
        path = root / "antelopev2" / filename
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen identity evaluator SHA256 differs for {filename}")
        assets[filename] = {"path": str(path), "sha256": actual}
    from src.evaluation import sdpose

    source = Path(sdpose.__file__)
    return ImageRewardBank(root, pose=worker), {
        "pose_backend": "sdpose",
        "estimator": "SDPose-Wholebody",
        "detector": "YOLO11x",
        "slot_order": "geometry",
        "confidence_threshold": sdpose.DEFAULT_SCORE_THRESHOLD,
        "pose_code_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pose_environment": worker.identity,
        "identity_assets": assets,
        "background_foreground": "conservative_person_boxes",
    }


def _foreground(poses, hw):
    """Exclude each accepted person box and let the shared background metric expand its boundary."""
    if not poses or any(int(pose.valid.sum()) < 4 for pose in poses):
        return None
    mask = np.zeros(hw, dtype=bool)
    height, width = hw
    for pose in poses:
        x1, y1, x2, y2 = pose.box
        mask[max(0, math.floor(y1)):min(height, math.ceil(y2)),
             max(0, math.floor(x1)):min(width, math.ceil(x2))] = True
    return mask


def build_reward_target(
    source: Image.Image, target_people: list[dict], bank, *, hw: tuple[int, int],
    foreground: dict[str, np.ndarray] | None = None, target_canvas: CanvasSpec | None = None,
    source_canvas: CanvasSpec | None = None, person_mapping=None,
) -> RewardTarget:
    """Bind global evaluation before rollouts using Source A and target SDPose geometry.

    ``foreground`` supplies instance-segmented ``source`` and ``target`` masks on their
    canvases. Without it the foreground is the union of the SDPose person boxes.
    ``target_canvas`` carries the content placement of a padded output canvas; Source A is
    then resized onto that content instead of the padded canvas size.
    """
    if source_canvas is not None and source.size != source_canvas.canvas_hw[::-1]:
        raise ValueError("Source canvas does not match the catalog PNG")
    if target_canvas is not None and tuple(target_canvas.canvas_hw) != tuple(hw):
        raise ValueError("Target canvas does not match the scored output size")
    targets = tuple(_target_poses(target_people, hw))
    if not targets or any(int(pose.valid.sum()) < 4 for pose in targets):
        raise ValueError("Global constraints require a fixed qualifying Body17 target for each person")

    own_hw = (source.height, source.width)
    source_people = bank.pose.detect(source)["people"]
    if len(source_people) == len(targets):
        source_poses = tuple(_target_poses(source_people, own_hw))
        identities = bank._faces(source, [_head_box(pose) for pose in source_poses])
    else:
        source_poses = ()
        identities = (None,) * len(targets)

    if foreground is None:
        masks = (_foreground(source_poses, own_hw), _foreground(targets, hw))
    else:
        masks = (foreground["source"], foreground["target"])
    # Catalog PNGs are already padded. Inferring original_hw from them includes the border.
    background_source = source
    if source_canvas is None:
        source_canvas = native_pad(own_hw)
        background_source = source_canvas.image(source)
    background, reason = prepare_source_background(
        background_source, source_canvas, target_canvas or native_pad(hw), *masks,
    )
    return RewardTarget(
        poses=targets, identities=target_identities(identities, person_mapping), content_hw=hw,
        background=background, background_status=reason or "aligned",
    )


def identity_observations(details, judge_data, min_confidence):
    """Resolve missing observations before the Native evaluator's zero imputation."""
    from ..qwen21_full.region_rewards import person_balance
    regions = {(r["person_id"], r["body_part"]): r for r in (judge_data or {}).get("regions", [])
               if r["confidence"] >= min_confidence}
    scores = details.get("person_identity", {})
    states, usable = {}, []
    for index, cosine in enumerate(details["id_cosine"]):
        pid = f"p{index+1}"
        face = regions.get((pid, "face"), {})
        body = regions.get((pid, "body"), {})
        if str(index) not in scores:
            state = "source_unavailable"
        elif (body.get("visibility") == "missing_abnormal" and cosine is None
              and details["matched_people"] < len(details["id_cosine"])):
            state = "confirmed_missing"
            usable.append(0.)
        elif face.get("visibility") == "occluded_normal" or body.get("visibility") == "occluded_normal":
            state = "occluded_normal"
        elif cosine is None:
            state = "detector_review"
        else:
            state = "observed"
            usable.append(scores[str(index)])
        states[pid] = state
    return states, person_balance(usable) if usable else None


def score_global_rewards(
    image: Image.Image,
    predicted_people: list[dict],
    target: RewardTarget,
    bank,
    *,
    judge_data: dict | None, min_confidence: float = 0.5, masked_identity: bool = False,
) -> tuple[dict, dict]:
    if image.size != target.content_hw[::-1]:
        raise ValueError("Scored image does not match the fixed target canvas")
    observed = _read_people(predicted_people, target.content_hw)
    faces = bank._faces(image, [_head_box(pose) for pose in observed]) if any(
        identity is not None for identity in target.identities
    ) else (None,) * len(observed)
    rewards, details = score_candidate(target, observed, faces)
    details["background_status"] = target.background_status
    states, masked = identity_observations(details, judge_data, min_confidence)
    details.update(identity_states=states, masked_identity=masked)
    if masked_identity:
        details["fixed_identity"] = rewards.get("identity")
        rewards["identity"] = masked
    if target.background is not None:
        metric = target.background.score(image.convert("RGB"))
        rewards["background"] = metric["background_reward"]
        details.update(**metric, background_reference="source_a", background_source_index=0)
    values = {key: rewards.get(key) for key in ("pose", "identity", "background", "person_count")}
    values.update(judge_reward_dimensions(judge_data))
    for value in values.values():
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Independent evaluator returned an out-of-range reward")
    return values, details
