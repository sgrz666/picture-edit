"""A Student rollout group and its blind, paired correction candidates."""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from .catalog import group_foreground, load_source_canvas, load_target_canvas
from .conditioning import encode_condition
from .config import sha256_json
from .correction import ablation_prompt
from .correction_buffer import CorrectionBuffer
from .correction_data import write_correction_data
from .correction_runner import RepairCase, _asset_record, _dataset_row, _independent
from .correspondence import correspondence, task_prompt
from .distill import _eval
from .distill_v2 import TeacherQuery, save_heatmap
from .judge.auth import ImageAsset, bbox_to_pixels
from .judge.group_reward import adapt_group_to_critiques, build_group_workspace
from .judge.rubric import generate_rubric
from .judge_study import POSE_UPLOAD_CLASS, _asset, content_class
from .output_image import rollout_canvas_asset, save_generated
from .regions import build_spatial_credit
from .rewards import build_reward_target
from .sampler import decode_latent, sample_candidate
from .spatial_rl import _read_image, _require_group_score, _write_json, scoring_client
from .study_pose import build_anchors, match_candidate
from .teacher_evaluation import CONTROLS, correction_gate
from .trajectory_feedback import Review, bind_feedback, collect_trajectory


def _budget(r):
    return sha256_json({"seed": r.seed, "noise": r.initial_noise_sha256, "noise_level": r.noise_level,
                        "schedule": {k: v for k, v in r.schedule.items() if k != "intervention"}, "cfg": 1.})


@dataclass
class Candidate:
    arm: str
    image: ImageAsset
    budget: str
    trace: dict


class CorrectionGroup:
    """Fix all scoring supports before drawing the first noise sample."""

    def __init__(self, pipe, cfg, group, root, *, bank, judge, policy, directory: Path):
        self.pipe, self.cfg, self.group, self.policy = pipe, cfg, group, policy
        self.bank, self.judge, self.directory = bank, judge, directory
        self.hw = tuple(group["hw"])
        self.canvas = load_target_canvas(group)
        self.source = _asset(root, group["source"], "source", content_class(group))
        self.pose = _asset(root, group["pose"], "pose guide", POSE_UPLOAD_CLASS)
        self.anchors = build_anchors(group["target_people"], hw=self.hw, cfg=cfg.region)
        self.rubric = generate_rubric(scoring_client(cfg), self.source, self.pose, task_prompt(group),
                                      self.anchors, dynamic=False)
        self.target = build_reward_target(
            _read_image(self.source), group["target_people"], bank, hw=self.hw,
            foreground=group_foreground(root, group), target_canvas=self.canvas,
            source_canvas=load_source_canvas(group), person_mapping=correspondence(group))
        self.student = self.encode(task_prompt(group))
        self.condition_key = sha256_json([self.source.sha256, self.pose.sha256])
        self.coverage = (self.canvas.token_valid_coverage().flatten() if self.canvas
                         else torch.ones((self.hw[0] // 16) * (self.hw[1] // 16)))

    def encode(self, prompt):
        cond = encode_condition(self.pipe, prompt, {"source": self.source.path, "pose": self.pose.path},
                                target_hw=self.hw, base_sha256=self.cfg.base_manifest_sha256)
        if tuple(ref[2] for ref in cond.references) != self.rubric.reference_shas:
            raise ValueError("Student references changed since catalog verification")
        return cond

    def review(self, assets, directory):
        people = [self.bank.pose.detect(_read_image(asset))["people"] for asset in assets]
        refs = [match_candidate(self.group["target_people"], p, self.anchors, hw=self.hw, cfg=self.cfg.region)
                for p in people]
        self.rubric.check()
        opts = self.cfg.judge.group_reward
        workspace = build_group_workspace(
            directory, group_id=self.group["group_id"], original_prompt=self.student.prompt,
            source=self.source, pose=self.pose, candidate_assets=assets, anchors=self.anchors,
            matched_references=refs, hw=self.hw, policy_version=self.policy,
            person_count=len(self.group["target_people"]), person_mapping=correspondence(self.group),
            rubric_criteria=self.rubric.criteria["criteria"], rubric_version=opts.protocol,
            preserve_constraints=self.rubric.criteria["preserve_constraints"],
            allowed_upload_classes=self.cfg.judge.allowed_upload_classes, randomize_candidate_ids=opts.randomize_candidate_ids,
            order_mode=opts.order_mode, freeze_files=opts.workspace_isolation,
            allow_roi_recheck=opts.allow_roi_recheck, max_roi_reads=opts.max_roi_reads)
        result = self.judge.evaluate_group(workspace)
        _require_group_score(result, self.cfg)
        critiques, _ = adapt_group_to_critiques(
            result.compiled_scores, result.compiled_rankings, candidate_mapping=workspace.candidate_mapping,
            anchors=self.anchors, rubric_sha256=workspace.rubric_sha256, cache_key=result.cache_key,
            cache_hit=result.cache_hit, latency_s=result.latency_s, attempts=result.attempts, usage=result.usage,
            expected_asset_shas=[a.sha256 for a in assets], preserve_constraints=self.rubric.criteria["preserve_constraints"])
        reviews = [Review(a, j.rubric_sha, j.data, ref, p, j.record())
                   for a, j, ref, p in zip(assets, critiques, refs, people, strict=True)]
        _write_json(directory / "reviews.json", {"reviews": [
            {"image": _asset_record(r.image), "judge": r.receipt} for r in reviews]})
        return reviews

    def _case(self, f):
        return RepairCase(f.trajectory.rollout_id, self.group["scene"], self.group["group_id"],
                          self.source, self.pose, f.review.image, self.rubric, self.group["target_people"],
                          f.review.people, f.review.critique, f.region, self.hw)

    def independent(self, feedback, review):
        return _independent(_read_image(review.image), review.people, self._case(feedback),
                            self.target, self.bank, self.cfg)[0]

    def _generate(self, arm, condition, seed, directory, *, policy, sde_steps=(), intervention=None):
        r = sample_candidate(self.pipe, condition, seed=seed, policy_version=policy, steps=self.cfg.rl.steps,
                             noise_level=self.cfg.rl.noise_level, sde_steps=sde_steps, velocity_intervention=intervention)
        image = decode_latent(self.pipe, r.final_latent, self.hw)
        record = save_generated(directory / "image.png", image, self.canvas)
        canvas = rollout_canvas_asset(record)
        asset = ImageAsset("generated", directory / canvas["path"], self.source.upload_class, canvas["sha256"])
        trace = {"condition_sha256": condition.condition_sha256, "seed": seed, "policy_version": policy,
                 "schedule": r.schedule, "initial_noise_sha256": r.initial_noise_sha256, "true_cfg_scale": 1.}
        return Candidate(arm, asset, _budget(r), trace)

    def _candidates(self, f, teachers, options, directory, evaluate):
        f.verify()
        query = TeacherQuery.encode(self.pipe, f, residual=evaluate and options.method == "residual")
        r = f.trajectory.rollout
        conditions = {"corrector": query.positive}
        if evaluate:
            conditions.update(A0=self.student, A1=self.encode(ablation_prompt("A1", self.student.prompt, f.region)[1]),
                              A5=query.positive)
        candidates = []
        for arm, condition in conditions.items():
            adapter = teachers.corrector.use() if arm == "corrector" else nullcontext()
            policy = teachers.version if arm == "corrector" else self.policy
            with adapter:
                for j in range(options.candidates):
                    seed = (r.seed + (j + 1) * self.cfg.rl.group_size) % 2**64
                    candidates.append(self._generate(arm, condition, seed, directory / f"{arm}-{j}", policy=policy))
        if evaluate:
            candidates.append(self.intervention(query, teachers, options, directory / "intervention"))
        return candidates

    def intervention(self, query, teachers, options, directory):
        f = query.feedback
        r = f.trajectory.rollout
        indices = options.timing.indices(r.schedule, f.error_type, stochastic_only=options.sampler == "sde")
        directory.mkdir(parents=True, exist_ok=False)
        maps = {}

        def intervene(i, state, time, velocity):
            if i not in indices:
                return velocity
            target, ref = query.target(self.pipe.transformer, teachers, state, time, options.gamma,
                                       regional=options.regional)
            if ref is not None and options.method != "residual":
                mask, _ = f.weights.normalized(state)
                target = torch.lerp(ref.float(), target.float(), mask[None, :, None])
            maps[str(i)] = save_heatmap(directory / f"velocity-{i:03d}.png",
                                        target.float() - (ref if ref is not None else velocity).float(),
                                        self.student.target_token_hw)
            return target.to(velocity.dtype)

        candidate = self._generate("intervention", self.student, r.seed, directory, policy=self.policy,
                                   sde_steps=r.schedule["sde_steps"], intervention=intervene)
        candidate.trace.update(velocity_residuals=maps, method=options.method, gamma=options.gamma,
                               regional=options.regional, intervention_indices=indices)
        return candidate

    def _repair(self, f, teachers, options, directory, evaluate):
        candidates = self._candidates(f, teachers, options, directory, evaluate)
        return self.score_repairs(f, candidates, directory)

    def score_repairs(self, f, candidates, directory):
        before = self.independent(f, f.review)
        results = defaultdict(list)
        # Keep the diagnostic critique for prompt/mask construction. Estimate gain within a
        # single blinded session so a change of comparison group cannot masquerade as repair.
        control, *reviews = self.review([f.review.image, *(c.image for c in candidates)], directory / "review")
        if control.image != f.review.image or control.rubric_sha256 != f.review.rubric_sha256:
            raise ValueError("Paired baseline must match the original rollout and rubric")
        paired_before = {"image_sha256": control.image.sha256, "critique_sha256": sha256_json(control.critique),
                         "rubric_sha256": control.rubric_sha256, "cache_key": control.receipt.get("cache_key")}
        # Keep one fixed Y0 crop across all paired arms, including detector misses.
        box = bbox_to_pixels(f.region["bbox"], *self.hw[::-1])
        for item in (f.review, *reviews):
            crop = directory / "before-hand.png" if item is f.review else item.image.path.parent / "hand.png"
            save_generated(crop, _read_image(item.image).crop(box), None)
        for c, review in zip(candidates, reviews, strict=True):
            after = self.independent(f, review)
            if review.image != c.image or review.receipt.get("cache_key") != paired_before["cache_key"]:
                raise ValueError("Correction and baseline must be reviewed in one workspace")
            gate = correction_gate(control, review, f.region["region_id"], before, after, self.cfg.correction)
            results[c.arm].append({"arm": c.arm, "feedback_binding": f.binding, "image": _asset_record(c.image),
                                   "paired_before": paired_before,
                                   "budget_sha256": c.budget, "sampler": c.trace, "gate": gate,
                                   "independent_before": before, "independent_after": after,
                                   "critique_sha256": sha256_json(review.critique)})
        _write_json(directory / "gates.json", results)
        return results, {str(r.image.path.resolve()): r for r in reviews}

    def _sft_pair(self, entry, after, teachers):
        # Y1 needs a localized mask on the repaired canvas. KD keeps its original Y0 mask.
        f = entry.feedback
        candidate = {"arm": "A5", "image": after.image, "sampler": entry.result["sampler"]}
        support = self.target.background.support if self.target.background is not None else None
        row = _dataset_row(self._case(f), candidate, entry.result["gate"], after.critique, after.references,
                           support, self.cfg, teachers.sha256, teachers.version)
        if row:
            row.update(rubric_sha256=after.rubric_sha256, feedback_binding=f.binding,
                       student_policy_version=self.policy, pair_source="student")
        return row

    @torch.no_grad()
    def collect(self, teachers, options, *, seed, evaluate=False):
        with _eval(self.pipe.transformer):
            return self._collect(teachers, options, seed, evaluate)

    def diagnose(self, teachers, options, seed):
        cfg = self.cfg
        trajectories = [collect_trajectory(
            self.pipe, self.student, self.directory / f"{i:04d}", upload_class=self.source.upload_class,
            canvas=self.canvas, seed=seed + i, steps=cfg.rl.steps, policy_version=self.policy,
            sde_steps=cfg.rl.sde_steps if options.sampler == "sde" else (), noise_level=cfg.rl.noise_level)
            for i in range(cfg.rl.group_size)]
        for error_type in ("none", *options.timing.by_error):
            options.timing.indices(trajectories[0].rollout.schedule, error_type, stochastic_only=options.sampler == "sde")
        reviews = self.review([t.image for t in trajectories], self.directory / "review")
        for t, review in zip(trajectories, reviews, strict=True):
            credit = build_spatial_credit(self.anchors, review.references, review.critique, hw=self.hw, cfg=cfg.region)
            f = bind_feedback(t, review, credit, teacher_sha=teachers.sha256, min_confidence=cfg.correction.min_confidence,
                              coverage=self.coverage)
            if f is None:
                continue
            yield f

    def _collect(self, teachers, options, seed, evaluate):
        buffer, cases, pairs = CorrectionBuffer(options.ratios), [], []
        for f in self.diagnose(teachers, options, seed):
            t = f.trajectory
            if f.region is None:
                buffer.add(f, [])
                continue
            results, after = self._repair(f, teachers, options, t.image.path.parent / "repairs", evaluate)
            winner = buffer.add(f, results["corrector"])
            if winner and not evaluate:
                row = self._sft_pair(winner, after[winner.result["image"]["path"]], teachers)
                if row:
                    pairs.append(row)
            if evaluate:
                arms = {}
                for name in (*CONTROLS, "corrector", "intervention"):
                    attempts = results[name]
                    best = max(attempts, key=lambda a: (a["gate"]["passed"], a["gate"]["target"]["delta"]
                                                        if a["gate"]["target"]["delta"] is not None else -5))
                    budget = [a["budget_sha256"] for a in attempts]
                    arms[name] = {**best, "budget_sha256": sha256_json(budget) if name != "intervention" else budget[0]}
                cases.append({**f.record(), "binding": f.binding, "condition_key": self.condition_key,
                              "failed": _asset_record(t.image), "student_budget_sha256": _budget(t.rollout), "arms": arms})
        if pairs:
            write_correction_data(self.directory / "corrections.jsonl", pairs)
        _write_json(self.directory / "buffer.json", {"entries": [e.record(self.policy) for e in buffer.entries]})
        return buffer, cases
