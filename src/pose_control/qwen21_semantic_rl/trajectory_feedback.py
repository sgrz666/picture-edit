"""Join a live Student trajectory, its own canvas review and local supervision."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .conditioning import Condition, encode_condition
from .config import sha256_bytes, sha256_json
from .corrector import HANDS, feedback_text
from .judge.auth import ImageAsset
from .judge_study import _verified_bytes
from .output_image import rollout_canvas_asset
from .residual_distill import SpatialWeights
from .sampler import Rollout, _tensor_sha256, decode_latent, sample_candidate, save_rollout
from .spatial_rl import _write_json
from .teacher_evaluation import effective_score


@dataclass(frozen=True)
class Trajectory:
    student: Condition
    rollout: Rollout
    image: ImageAsset
    rollout_id: str
    trajectory_sha256: str

    def identity(self):
        r = self.rollout
        return {"policy_version": r.policy_version, "condition_sha256": r.condition_sha256, "seed": r.seed,
                "initial_noise_sha256": r.initial_noise_sha256, "final_image_sha256": self.image.sha256,
                "trajectory_sha256": self.trajectory_sha256, "schedule": r.schedule, "noise_level": r.noise_level,
                "true_cfg_scale": 1.0, "states": [_tensor_sha256(t) for t in r.step_latents]}

    def verify(self):
        r = self.rollout
        self.student.verify_identity()
        self.student.verify_frozen()
        _verified_bytes(self.image)
        if (self.student.roles != ("source", "pose") or r.condition_sha256 != self.student.condition_sha256
                or r.schedule.get("intervention") or len(r.step_latents) != len(r.schedule["timesteps"]) + 1
                or not torch.equal(r.final_latent, r.step_latents[-1])
                or sha256_json(self.identity()) != self.rollout_id):
            raise ValueError("Student trajectory does not match the locked rollout")
        if [s.step_index for s in r.replay] != r.schedule["sde_steps"]:
            raise ValueError("SDE steps do not match the Student scheduler")
        for s in r.replay:
            i = s.step_index
            if (s.condition_sha256 != r.condition_sha256 or s.policy_version != r.policy_version
                    or s.noise_level != r.noise_level or s.timestep != r.schedule["timesteps"][i]
                    or [s.sigma, s.next_sigma] != r.schedule["sigmas"][i:i+2]
                    or not torch.equal(s.state, r.step_latents[i]) or not torch.equal(s.action, r.step_latents[i+1])):
                raise ValueError("SDE transition does not belong to this rollout")


@torch.no_grad()
def collect_trajectory(pipe, student, directory: Path, *, upload_class, canvas, **sampling) -> Trajectory:
    if student.roles != ("source", "pose"):
        raise ValueError("V2 Student only accepts source and pose")
    r = sample_candidate(pipe, student, save_all_step_latents=True, **sampling)
    image = decode_latent(pipe, r.final_latent, student.target_hw).convert("RGB")
    record = save_rollout(directory, image, r, student, target_canvas=canvas)
    asset = rollout_canvas_asset(record)
    failed = ImageAsset("generated", directory / asset["path"], upload_class, asset["sha256"])
    trajectory = Trajectory(student, r, failed, "", record["trajectory"]["sha256"])
    return replace(trajectory, rollout_id=sha256_json(trajectory.identity()))


@dataclass(frozen=True)
class Review:
    image: ImageAsset
    rubric_sha256: str
    critique: dict
    references: dict
    people: list
    receipt: dict


@dataclass(frozen=True)
class Feedback:
    trajectory: Trajectory
    review: Review
    region: dict | None
    weights: SpatialWeights
    teacher_checkpoint_sha256: str
    binding: str

    @property
    def prompt(self):
        return feedback_text(self.trajectory.student.prompt, self.region) if self.region else ""

    @property
    def error_type(self):
        return self.region["error_type"] if self.region else "none"

    def record(self):
        t, w = self.trajectory, self.weights
        return {"rollout_id": t.rollout_id, "rollout_seed": t.rollout.seed, "condition_sha256": t.student.condition_sha256,
                "policy_version": t.rollout.policy_version, "final_image_sha256": self.review.image.sha256,
                "rubric_sha256": self.review.rubric_sha256, "critique_sha256": sha256_json(self.review.critique),
                "correction_prompt_sha256": sha256_bytes(self.prompt.encode()),
                "target_region_id": self.region["region_id"] if self.region else None, "error_type": self.error_type,
                "region_mask_sha256": _tensor_sha256(w.error_mask),
                "preservation_mask_sha256": _tensor_sha256(w.preservation_mask),
                "confidence_weight": w.confidence_weight, "severity_weight": w.severity_weight,
                "teacher_checkpoint_sha256": self.teacher_checkpoint_sha256}

    def verify(self):
        self.trajectory.verify()
        if self.review.image != self.trajectory.image or sha256_json(self.record()) != self.binding:
            raise ValueError("Critique, prompt or mask differs from the reviewed trajectory")

    def teacher_condition(self, pipe, *, neutral=False):
        t = self.trajectory
        student = t.student
        refs = {role: path for role, path, _, _ in student.references}
        condition = encode_condition(pipe, student.prompt if neutral else self.prompt, {**refs, "failed": t.image.path},
                                     target_hw=student.target_hw, base_sha256=student.base_sha256)
        if condition.references[:-1] != student.references or condition.references[-1][2] != t.image.sha256:
            raise ValueError("Teacher must use the Student references and its own final image")
        return condition


def _hand_too_small(row: dict, hw: tuple[int, int] | None, min_hand_px: float | None) -> bool:
    if min_hand_px is None or hw is None:
        return False
    bbox = row.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False
    x0, y0, x1, y1 = bbox
    h, w = hw
    bw = max(0.0, (x1 - x0) / 1000.0 * w)
    bh = max(0.0, (y1 - y0) / 1000.0 * h)
    return max(bw, bh) < min_hand_px


def bind_feedback(t: Trajectory, review: Review, credit, *, teacher_sha: str, min_confidence: float,
                  coverage: torch.Tensor, min_hand_px: float | None = None,
                  hw: tuple[int, int] | None = None) -> Feedback | None:
    """Route only localized, visible hands. Ambiguous feedback is neither failure nor a clean sample."""
    if review.image != t.image:
        raise ValueError("Judge reviewed a different final image")
    candidates = []
    clean = []
    for row in review.critique["regions"]:
        if row["body_part"] not in HANDS:
            continue
        i = credit.region_ids.index(row["region_id"])
        score = effective_score(row)
        if (not row["evaluable"] or row["visibility"] not in ("visible", "partial")
                or row["confidence"] < min_confidence or not torch.isfinite(credit.scores[i])
                or _hand_too_small(row, hw, min_hand_px)):
            continue
        mask = credit.masks[i] * coverage
        if not mask.any():
            continue
        if (score <= 2 or row["score"] <= 1) and row["error_type"] != "none" and row["correction_prompt"].strip():
            candidates.append((row, mask))
        elif score >= 3 and row["error_type"] == "none":
            clean.append(row)
    if candidates:
        region, mask = min(candidates, key=lambda pair: (effective_score(pair[0]), -pair[0]["confidence"]))
        weights = SpatialWeights(mask, coverage - mask, region["confidence"], 1 - effective_score(region) / 4)
    elif (clean and review.critique["overall"] >= 3 and review.critique.get("person_count_correct", True)
          and not review.critique.get("anatomy_diagnosis", {}).get("severe_anatomy_defect")
          and all(r["score"] >= 3 and r["error_type"] == "none"
                  for r in review.critique["regions"] if r["evaluable"])):
        region = None
        weights = SpatialWeights(torch.zeros_like(coverage), coverage)
    else:
        return None
    item = Feedback(t, review, region, weights, teacher_sha, "")
    digest = sha256_json(item.record())
    path = t.image.path.parent
    with (path / "supervision.pt").open("xb") as stream:
        torch.save({"error_mask": weights.error_mask, "preservation_mask": weights.preservation_mask}, stream)
    _write_json(path / "feedback.json", {**item.record(), "binding": digest, "prompt": item.prompt,
                                         "critique": review.critique})
    return replace(item, binding=digest)
