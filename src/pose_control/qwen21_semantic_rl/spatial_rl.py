"""On-policy Qwen LoRA rollouts and spatial Flow-SDE updates."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from io import BytesIO
import json
import math
import time
from pathlib import Path
import statistics

from PIL import Image
import torch

from src.data.canvas_contract import CanvasSpec
from src.pose_control.qwen21_full.frozen_bfs_lora import _tensor_digest
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.runner import FrozenReference

from .advantage import global_advantages, regional_advantages
from .anatomy_gate import HARD_REASON, count_guard, diagnosis, gate_batch, hard_record
from .local_signals import adjust_pose, endpoint_misses, face_fallback, hand_fallback
from .conditioning import Condition, encode_condition
from .correspondence import correspondence, task_prompt, two_image_prompt, dual_rl_prompt
from .config import SemanticRLConfig, assert_no_secrets, sha256_bytes, sha256_json
from .flow_sde import token_replay_parity_error
from .gradient_audit import GradientAudit
from .judge.auth import ImageAsset
from .judge.client import JudgeClient, JudgeResult
from .judge.critique import critique_image, matched_crops
from .judge.prompts import separated_version, PROMPT_VERSION
from .judge.rubric import RubricLock, generate_rubric
from .judge.schema import ANATOMY_ERRORS
from .judge_study import POSE_UPLOAD_CLASS, _asset, _verified_bytes, content_class, load_study_manifest
from .lora import lora_parameters_digest, select_trainable_and_frozen, verify_freeze_integrity
from .output_image import rollout_canvas_asset
from .regions import build_spatial_credit, render_advantage_heatmap, render_region_masks, severe_protection_tokens
from .rewards import build_reward_target, load_reward_bank, reward_channels, score_global_rewards, severe_regions
from .runtime import load_pipeline
from .sampler import Rollout, choose_sde_steps, decode_latent, replay_transition, sample_candidate, save_rollout
from .spatial_loss import gaussian_reference_kl, spatial_policy_loss, spatialflow_alpha
from .study_pose import build_anchors, match_candidate


@dataclass
class SpatialBatch:
    condition: Condition
    rollouts: list[Rollout]
    masks: torch.Tensor
    advantages: torch.Tensor
    global_advantage: torch.Tensor | None = None
    references: list[list[torch.Tensor]] = field(default_factory=list)
    region_ids: tuple[str, ...] = ()
    reward_probes: dict[str, torch.Tensor] = field(default_factory=dict)
    candidate_conditions: list[Condition] | None = None
    assignments: list[dict] | None = None
    severe_regions: torch.Tensor | None = None
    severe_tokens: torch.Tensor | None = None
    audit_means: dict = field(default_factory=dict)
    pending_reviews: int = 0
    anatomy: dict | None = None

    def condition_for(self, index):
        if self.candidate_conditions is None and self.assignments is None:  # Shared single-prompt condition.
            return self.condition
        if (not self.assignments or not self.candidate_conditions or
                len(self.candidate_conditions) != len(self.rollouts) or len(self.assignments) != len(self.rollouts)):
            raise ValueError("Incomplete candidate conditions")
        condition, row, sample = self.candidate_conditions[index], self.assignments[index], self.rollouts[index]
        condition.verify_frozen()
        if (row["candidate_id"] != f"{index:04d}" or row["prompt_sha256"] != sha256_bytes(condition.prompt.encode())
                or row["condition_sha256"] != condition.condition_sha256 or sample.condition_sha256 != condition.condition_sha256
                or row["seed"] != sample.seed or row["policy_version"] != sample.policy_version):
            raise ValueError("Candidate condition, policy or seed changed")
        return condition


@dataclass(frozen=True)
class SpatialTransitionLoss:
    region: torch.Tensor
    global_loss: torch.Tensor
    kl: torch.Tensor
    first_replay_deviation: float | None
    contributions: torch.Tensor | None = None
    batch_index: int = 0
    candidate_index: int = 0
    global_ratio: torch.Tensor | None = None


def _write_json(path: Path, data: dict) -> None:
    assert_no_secrets(data, context=path.name)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _read_image(asset):
    with Image.open(BytesIO(_verified_bytes(asset))) as image:
        return image.convert("RGB")


def _policy_version(transformer, base_sha, step):
    return sha256_json({"base_manifest_sha256": base_sha, "lora": lora_parameters_digest(transformer), "step": step})


class _RejectedScoreGroup(RuntimeError):
    """Only a fully read group whose scores failed validation may consume a replacement."""


def _require_group_score(result, cfg):
    if result.status == "ok":
        return
    if (cfg.judge.on_invalid_policy == "skip_group" and cfg.rl.max_skipped_batches > 0
            and cfg.rl.groups_per_update == 1 and cfg.rl.shuffle_pool
            and result.metrics.get("replaceable") is True
            and result.metrics.get("failure_stage") in {"response", "repair", "repaired_response"}):
        raise _RejectedScoreGroup("judge_unusable: rejected scores")
    raise RuntimeError(f"judge_unusable: {result.error}")


def judge_block_reason(critiques, policy):
    """A missing judge must not silently turn a scored batch into a geometry-only update."""
    valid = sum(c.status == "ok" and c.data is not None for c in critiques)
    if not valid:
        return "judge_unusable"
    if valid < len(critiques) and policy != "skip_region":
        return "judge_group_incomplete"
    return None


def score_generated_group(
    cfg,
    group,
    root,
    directory,
    *,
    condition,
    conditions=None,
    assignments=None,
    source,
    pose,
    anchors,
    target,
    support,
    rubric,
    pairs,
    hw,
    policy,
    sde_steps,
    seed,
    provenance,
    images,
    assets,
    detections,
    rollouts,
    client,
    bank,
    candidate_prefix: str = "",
    sink: dict | None = None,
    source_canvas: CanvasSpec | None = None,
    group_judge=None,
    frozen_group=None,
    budget_before=None,
):
    """Score already-generated rollout candidates without sampling or mutating latents.

    Shared by `_make_group` (Flow-SDE / Spatial GRPO) and `GeminiNFTGroupScorer`
    (DiffusionNFT / Spatial NFT / Joint NFT).
    """
    separated = cfg.region.credit_protocol != "legacy"
    group_mode = cfg.judge.evaluation_mode == "group_workspace"
    matched = [match_candidate(group["target_people"], d["people"], anchors, hw=hw, cfg=cfg.region)
               for d in detections]
    group_eval = None
    group_workspace = None
    ordered_cids = None
    if group_mode:
        from .judge.group_reward import (
            GroupRewardJudge,
            adapt_group_to_critiques,
            build_group_workspace,
            compile_expected_scores,
            fuse_score_and_rank_advantages,
            rank_reward_tensor_for_regions,
            write_group_artifacts,
        )
        gcfg = cfg.judge.group_reward
        _write_json(directory / "rubric.json", asdict(rubric) if isinstance(rubric, RubricLock) else rubric.record())
        rubric_criteria = rubric.criteria.get("criteria") if isinstance(rubric, RubricLock) else None
        preserve_constraints = rubric.criteria.get("preserve_constraints", []) if isinstance(rubric, RubricLock) else []
        person_count = len(group["target_people"]) if group.get("target_people") else len({
            s.person_id for s in anchors if s.person_id.startswith("p") and s.person_id[1:].isdigit()
        })
        person_count = max(1, min(2, person_count))
        board_args = {}
        if gcfg.face_hand:
            source_hw = source_canvas.canvas_hw if source_canvas else hw
            faces = build_anchors(group["source_people"], hw=source_hw, cfg=cfg.region)
            board_args = dict(face_hand=True, source_face_boxes={
                a.person_id: a.bbox for a in faces if a.body_part == "face" and a.bbox})
        group_workspace = build_group_workspace(
            directory,
            **board_args,
            group_id=group["group_id"],
            original_prompt=task_prompt(group),
            source=source,
            pose=pose,
            candidate_assets=assets,
            anchors=anchors,
            matched_references=matched,
            hw=hw,
            policy_version=policy,
            person_count=person_count,
            person_mapping=pairs,
            rubric_criteria=rubric_criteria,
            preserve_constraints=preserve_constraints,
            rubric_version=gcfg.protocol,
            allowed_upload_classes=cfg.judge.allowed_upload_classes,
            external=True,
            randomize_candidate_ids=gcfg.randomize_candidate_ids,
            order_mode=gcfg.order_mode,
            candidate_metadata=[
                {"seed": r.seed if hasattr(r, "seed") else seed + idx, "candidate_index": idx}
                for idx, r in enumerate(rollouts)
            ],
            freeze_files=gcfg.workspace_isolation,
            allow_roi_recheck=gcfg.allow_roi_recheck, max_roi_reads=gcfg.max_roi_reads,
        )
        active_group_judge = group_judge if group_judge is not None else GroupRewardJudge(cfg.judge)
        group_eval = active_group_judge.evaluate_group(group_workspace)
        _require_group_score(group_eval, cfg)
        if group_eval.status == "ok" and group_eval.compiled_scores is not None and group_eval.compiled_rankings is not None:
            critiques, ordered_cids = adapt_group_to_critiques(
                group_eval.compiled_scores,
                group_eval.compiled_rankings,
                candidate_mapping=group_workspace.candidate_mapping,
                anchors=anchors,
                rubric_sha256=group_workspace.rubric_sha256,
                cache_key=group_eval.cache_key,
                cache_hit=group_eval.cache_hit,
                latency_s=group_eval.latency_s,
                attempts=group_eval.attempts,
                usage=group_eval.usage,
                expected_asset_shas=[a.sha256 for a in assets],
                preserve_constraints=preserve_constraints,
            )
            repeats = [[result] for result in critiques]
            provenance["group_reward"] = {
                "protocol": gcfg.protocol,
                "score_mode": gcfg.score_mode,
                "rank_advantage_weight": gcfg.rank_advantage_weight,
                "cache_key": group_eval.cache_key,
                "cache_hit": group_eval.cache_hit,
                "session_sha256": group_eval.session_sha256,
                "model": group_eval.model,
                "effort": group_eval.effort,
            }
        else:
            critiques = [JudgeResult("invalid", None, group_eval.error or "group_eval_failed",
                                     group_workspace.rubric_sha256, group_eval.cache_key)] * len(images)
            repeats = [[result] for result in critiques]
    elif isinstance(rubric, RubricLock):
        _write_json(directory / "rubric.json", asdict(rubric))
        critiques = client.evaluate_many([
            lambda asset=asset, ref=ref: critique_image(client, rubric, asset, source=source, pose=pose,
                                                       crop_boxes=matched_crops(rubric, ref))
            for asset, ref in zip(assets, matched, strict=True)
        ])
        repeats = _repeat_critiques(client, rubric, assets, critiques, source, pose, cfg, matched)
    else:
        _write_json(directory / "rubric.json", rubric.record())
        critiques = [JudgeResult("invalid", None, "rubric_invalid", None)] * len(images)
        repeats = [[result] for result in critiques]

    credits, global_rewards, details = [], [], []
    for index, (image, detection, critique) in enumerate(zip(images, detections, critiques, strict=True)):
        people = detection["people"]
        references = matched[index]
        structured = critique.data if critique.status == "ok" else None
        credit = build_spatial_credit(anchors, references, structured, hw=hw, cfg=cfg.region, background_support=support)
        values, detail = score_global_rewards(image, people, target, bank, judge_data=structured,
                                               min_confidence=cfg.region.min_confidence,
                                               masked_identity=cfg.rl.masked_min_valid is not None)
        if cfg.rl.endpoint_weight:
            adjust_pose(values, detail, target.poses, people, hw, cfg.rl.endpoint_weight)
        if cfg.rl.pose_oks_target is not None and values.get("pose") is not None:
            detail["raw_pose_oks"] = values["pose"]
            values["pose"] = min(values["pose"], cfg.rl.pose_oks_target)
        credits.append(credit)
        global_rewards.append(values)
        render_region_masks(
            image, credit, references=references, critique=structured, path=directory / f"{index:04d}" / "masks.png",
        )
        mask_payload = {
            "region_ids": list(credit.region_ids), "quantization": 255,
            "pixel_masks": torch.from_numpy((credit.pixels * 255).round()).to(torch.uint8),
            "token_masks": credit.masks.clone(),
        }
        if cfg.region.reservation_policy != "legacy":
            if credit.reserved_masks is None:
                raise ValueError("Missing candidate reservation masks under non-legacy reservation_policy")
            mask_payload["reserved_masks"] = credit.reserved_masks.clone()
            mask_payload["reservation_policy"] = cfg.region.reservation_policy
            mask_payload["reservation_states"] = dict(credit.reservation_states or {})
        with (directory / f"{index:04d}" / "masks.pt").open("xb") as stream:
            torch.save(mask_payload, stream)
        details.append({
            **({"binding": assignments[index]} if assignments else {}),
            "candidate": f"{index:04d}", "candidate_id": f"{candidate_prefix}{index:04d}",
            **({"initial_noise_sha256": rollouts[index].initial_noise_sha256, "seed": rollouts[index].seed}
               if cfg.rl.sde_window else {}),
            "critique": critique.record(), "critique_repeats": [row.record() for row in repeats[index][1:]],
            "defect_stability": _defect_stability(repeats[index], cfg), "pose_detections": detection,
            "reference_regions": references, "global_rewards": values, "global_details": detail,
            "region_eligibility": credit.reasons,
            **({"reservation_states": dict(credit.reservation_states or {})}
               if cfg.region.reservation_policy != "legacy" else {}),
            "reward_channels": reward_channels(values, structured, min_confidence=cfg.region.min_confidence),
            "masks": {"path": f"{index:04d}/masks.png", "tensors": f"{index:04d}/masks.pt"},
        })

    scores = torch.stack([credit.scores for credit in credits])
    masks = torch.stack([credit.masks for credit in credits])
    if group_mode and group_eval is not None and group_eval.status == "ok" and ordered_cids is not None:
        gcfg = cfg.judge.group_reward
        rank_tensor = rank_reward_tensor_for_regions(
            group_eval.compiled_rankings, credits[0].region_ids, ordered_cids
        )
        severe_for_fusion = (
            torch.tensor([severe_regions(c.data, credits[0].region_ids) for c in critiques], dtype=torch.bool)
            if separated or gcfg.strict_anatomy_gate
            else None
        )
        advantage, stats = fuse_score_and_rank_advantages(
            scores,
            rank_tensor,
            score_mode=gcfg.score_mode,
            lambda_rank=gcfg.rank_advantage_weight,
            min_valid=cfg.region.min_valid,
            std_floor=cfg.region.std_floor,
            severe_mask=severe_for_fusion,
        )
        # Compile offline E1 (integer) / E2 (expected) / E4 (expected + rank) comparison from the SAME group output.
        int_compiled = compile_expected_scores(
            group_eval.validated_response, score_mode="integer",
            strict_anatomy_gate=gcfg.strict_anatomy_gate, protocol_version=gcfg.protocol,
        )
        int_critiques, _ = adapt_group_to_critiques(
            int_compiled, group_eval.compiled_rankings, candidate_mapping=group_workspace.candidate_mapping,
            anchors=anchors, rubric_sha256=group_workspace.rubric_sha256, cache_key=group_eval.cache_key,
            cache_hit=True, latency_s=0.0, attempts=0, usage=None,
        )
        int_scores = torch.stack([
            build_spatial_credit(anchors, matched[idx], ic.data, hw=hw, cfg=cfg.region, background_support=support).scores
            for idx, ic in enumerate(int_critiques)
        ])
        from .judge.group_reward.comparison import compare_signals
        expected_scores = scores
        if gcfg.score_mode in ("integer", "rank"):
            expected_compiled = compile_expected_scores(group_eval.validated_response, score_mode="expected",
                strict_anatomy_gate=gcfg.strict_anatomy_gate, protocol_version=gcfg.protocol)
            expected_rows, _ = adapt_group_to_critiques(expected_compiled, group_eval.compiled_rankings,
                candidate_mapping=group_workspace.candidate_mapping, anchors=anchors,
                rubric_sha256=group_workspace.rubric_sha256, cache_key=group_eval.cache_key,
                cache_hit=True, latency_s=0., attempts=0, usage=None)
            expected_scores = torch.stack([build_spatial_credit(anchors, matched[i], result.data,
                hw=hw, cfg=cfg.region, background_support=support).scores for i,result in enumerate(expected_rows)])
        comparisons = compare_signals(int_scores,expected_scores,rank_tensor,severe_for_fusion,
            credits[0].region_ids,min_valid=cfg.region.min_valid,floors=[cfg.region.std_floor, .05, .03])
        ablation_summary = comparisons[str(cfg.region.std_floor)]
    else:
        advantage, stats = regional_advantages(scores, min_valid=cfg.region.min_valid, std_floor=cfg.region.std_floor)
    if group_mode and group_eval.status != "ok":
        raise RuntimeError(f"judge_unusable: {group_eval.error}")
    if cfg.judge.hand_attributes:
        from .category_credit import hand_diagnostics
        stats["hand_attributes"] = hand_diagnostics(critiques)
    severe, protected = None, None
    reviews = []
    if separated:
        blocked = torch.tensor([severe_regions(c.data, credits[0].region_ids) for c in critiques], dtype=torch.bool)
        if cfg.region.visibility_policy == "review":
            severe = blocked & scores.isfinite() & (masks.sum(-1) > 0)
            extra_protected = torch.stack([
                severe_protection_tokens(anchors, matched[i], c.data, hw=hw, cfg=cfg.region)
                for i, c in enumerate(critiques)
            ])
            protected = (severe[:, :, None] & (masks > 0)).any(1) | extra_protected
            stats["severe_regions"] = severe.tolist()
            stats["severe_protection_token_counts"] = extra_protected.sum(-1).tolist()
            stats["protected_token_counts"] = protected.sum(-1).tolist()
            for i, item in enumerate(details):
                states = {}
                for j, spec in enumerate(anchors):
                    if spec.body_part not in ("left_hand", "right_hand", "face") or not spec.expected_visible:
                        continue
                    name = spec.region_id
                    reason = credits[i].reasons[name]
                    ref = item["reference_regions"].get(name, {})
                    detected = bool(ref.get("matched") and ref.get("detectable") and ref.get("bbox_1000") is not None)
                    value = float(scores[i,j]) if scores[i,j].isfinite() else None
                    states[name] = {"state": reason, "detected": detected, "anatomy_score": value,
                                    "fixed_eligible_score": (None if reason == "occluded_normal" else
                                                             value if value is not None else 0.)}
                    identity_review = (spec.body_part == "face" and item["global_details"].get(
                        "identity_states", {}).get(spec.person_id) == "detector_review")
                    if identity_review or (not detected and reason not in ("occluded_normal", "missing_abnormal")):
                        reviews.append({"candidate": item["candidate"], "region": name, "reason": "identity_detector_miss" if identity_review else reason,
                                        "target_bbox": spec.bbox, "image_sha256": assets[i].sha256})
                item["visibility_states"] = states
            provenance["visibility_review_sha256"] = sha256_json(reviews)
            _write_json(directory / "visibility_review.json", {"pending": reviews})
        suppressed = blocked & (advantage > 0)
        advantage = advantage.masked_fill(suppressed, 0.)
        stats["suppressed"] = suppressed.tolist()
        stats["credit_protocol"] = cfg.region.credit_protocol
    if cfg.rl.category_weights is not None:
        from .category_credit import activate_cost, coverage
        activate_cost(credits[0].region_ids, credits, advantage, stats, cfg)
    anatomy = None
    if cfg.rl.severe_candidate_gate:
        anatomy = diagnosis(group_eval.validated_response, ordered_cids, cfg.rl.group_size)
        if (cfg.rl.count_penalty_floor is not None or gcfg.face_hand) and person_count == 2:
            if cfg.region.count_dispute_policy == "legacy":
                anatomy = count_guard(anatomy, global_rewards, cfg.rl.count_penalty_floor or 0.)
            else:
                anatomy = count_guard(
                    anatomy,
                    global_rewards,
                    cfg.rl.count_penalty_floor or 0.,
                    policy=cfg.region.count_dispute_policy,
                    target_people=group["target_people"],
                    detections=detections,
                    hw=hw,
                    image_shas=[a.sha256 for a in assets],
                )
    if cfg.region.count_dispute_policy != "legacy":
        provenance["count_dispute_policy"] = cfg.region.count_dispute_policy
    if cfg.region.reservation_policy != "legacy":
        provenance["reservation_policy"] = cfg.region.reservation_policy
    if group_mode and gcfg.face_hand:
        from .face_hand_credit import compile_credit
        failed = torch.tensor([cid in anatomy["failures"] for cid in ordered_cids], dtype=torch.bool)
        advantage, attrs, values = compile_credit(
            credits[0].region_ids, scores, details, target.poses, hw, cfg.region, severe, failed,
            anatomy=anatomy if cfg.region.count_dispute_policy != "legacy" else None,
        )
        stats["face_hand"] = attrs
        stats["active_regions"] = [attrs.get(k, {}).get("active", False) for k in credits[0].region_ids]
        for row, value in zip(details, values, strict=True):
            row["face_hand_scores"] = value
        provenance["anatomy"] = anatomy
    if cfg.rl.face_identity_fallback:
        face_fallback(credits[0].region_ids, details, masks, scores, advantage, stats, anatomy, cfg.region)
    if cfg.rl.hand_gesture_fallback:
        hand_fallback(credits[0].region_ids, details, masks, scores, advantage, stats, anatomy,
                      cfg.region, target.poses, hw)
    active = torch.tensor(stats["active_regions"], dtype=torch.bool)
    if group_mode and (gcfg.score_mode == "rank" or (gcfg.score_mode=="expected_rank" and gcfg.rank_advantage_weight>0)):
        masks = masks * rank_tensor.isfinite()[:,:,None]
    masks = masks * active.view(1, -1, 1)
    if cfg.rl.category_weights is not None:
        stats.update(coverage(credits[0].region_ids, scores, masks, cfg.rl))
    if group_mode:
        write_group_artifacts(
            group_workspace.judge_results,
            compiled_scores=group_eval.compiled_scores,
            compiled_rankings=group_eval.compiled_rankings,
            candidate_mapping=group_workspace.candidate_mapping,
            reward_summary={
                "schema": "group_reward_summary_v1",
                "group_id": group["group_id"],
                "policy_version": policy,
                "score_mode": gcfg.score_mode,
                "lambda_rank": gcfg.rank_advantage_weight,
                "region_ids": list(credits[0].region_ids),
                "ordered_anonymous_ids": ordered_cids,
                "scores": [[None if not math.isfinite(v) else float(v) for v in row] for row in scores.tolist()],
                "rank_rewards": [[None if not math.isfinite(v) else float(v) for v in row] for row in rank_tensor.tolist()],
                "advantage": advantage.tolist(),
                "region_statistics": stats,
                "global_rewards": global_rewards,
                "ablation_e1_e2_e4": ablation_summary,
                "floor_sensitivity": comparisons,
            },
            metrics=group_eval.metrics,
            candidate_images_by_cid={cid: images[idx] for idx, cid in enumerate(ordered_cids)},
        )
    reserved_masks_tensor = (
        torch.stack([credit.reserved_masks for credit in credits])
        if cfg.region.reservation_policy != "legacy"
        else None
    )
    with (directory / "credit.pt").open("xb") as stream:
        torch.save({"scores": scores, "masks": masks,
                    **({"reserved_masks": reserved_masks_tensor} if reserved_masks_tensor is not None else {}),
                    **({"face_fallback": stats["face_identity_fallback"]} if cfg.rl.face_identity_fallback else {}),
                    **({"hand_fallback": stats["hand_gesture_fallback"]} if cfg.rl.hand_gesture_fallback else {}),
                    **({"rank_rewards":rank_tensor,"fusion_severe":severe_for_fusion} if group_mode else {}), **(
            {"severe_regions": severe, "severe_tokens": protected} if severe is not None else {})}, stream)
    with (directory / "advantage.pt").open("xb") as stream:
        torch.save({"region_ids": list(credits[0].region_ids), "scores": scores, "masks": masks,
                    "advantage": advantage, "region_statistics": stats}, stream)
    _write_json(directory / "credit.json", {
        **provenance, "group_id": group["group_id"], "hw": list(hw),
        "region_ids": list(credits[0].region_ids), "region_statistics": stats,
        "upload_class": source.upload_class, "sde_steps": list(sde_steps), "steps": cfg.rl.steps,
        "policy_version": policy,
        "config_signature": cfg.signature(), "candidates": details,
        "advantage": advantage.tolist(),
        "credit_sha256": sha256_bytes((directory / "credit.pt").read_bytes()),
        "judge_budget_before": budget_before,
        "judge_budget_after": client.ledger.summary() if client.ledger is not None else None,
    })
    render_advantage_heatmap(images, torch.einsum("brt,br->bt", masks, advantage), directory / "advantage.png")
    print(f"Collected {group['group_id']}: {sum(c.status == 'ok' for c in critiques)}/{len(critiques)} valid critiques, "
          f"{int(active.sum())} active regions", flush=True)
    blocked_reason = judge_block_reason(critiques, cfg.judge.on_invalid_policy)
    if blocked_reason and sink is None:
        raise RuntimeError(f"{blocked_reason}: stopping the synchronous batch before replay")
    if sink is not None:
        sink.update(judge_block=blocked_reason, rubric=rubric, condition=condition, source=source, pose=pose, anchors=anchors, images=images,
                    assets=assets, detections=detections, references=references, credits=credits, critiques=critiques,
                    repeats=repeats, target=target, support=support, statistics=stats, advantage=advantage,
                    group_workspace=group_workspace, group_eval=group_eval, ordered_cids=ordered_cids,
                    details=details, anatomy=anatomy, severe=severe, protected=protected, masks=masks,
                    reserved_masks=reserved_masks_tensor,
                    region_ids=tuple(credits[0].region_ids), global_rewards=global_rewards)
    if frozen_group is not None:
        return global_rewards
    batch = SpatialBatch(conditions[0] if conditions else condition, rollouts, masks, advantage,
                         region_ids=tuple(credits[0].region_ids), candidate_conditions=conditions,
                         assignments=assignments, severe_regions=severe, severe_tokens=protected, pending_reviews=len(reviews))
    batch.anatomy = anatomy
    if cfg.rl.endpoint_weight:
        anatomy["endpoint_misses"] = endpoint_misses(details, ordered_cids)
    if cfg.rl.gradient_diagnostics:
        for key, weight in cfg.rl.global_weights.items():
            values = [r.get(key) for r in global_rewards]
            if weight > 0 and all(v is not None for v in values):
                probe, status = regional_advantages(torch.tensor(values)[:, None], min_valid=len(values), std_floor=.001)
                if status["active_regions"][0]:
                    batch.reward_probes[key] = probe[:, 0]
    return batch, global_rewards


def _make_group(pipe, cfg, group, root, directory, *, client, bank, base_sha, policy, number, seed,
                prompt_bank=None, schedule_index=0, candidate_prefix: str = "", foreground: dict | None = None, sink: dict | None = None,
                target_canvas: CanvasSpec | None = None, source_canvas: CanvasSpec | None = None, group_judge=None,
                frozen_group=None):
    """Sample, judge and credit one rollout group.

    ``candidate_prefix`` prefixes reported candidate IDs, ``foreground`` supplies segmented
    Source A support, ``target_canvas`` places the content of a padded output canvas, and
    ``sink`` receives the intermediate objects for a loop runner.
    """
    if cfg.prompt_exploration.enabled != (prompt_bank is not None):
        raise ValueError("Missing or unexpected Prompt Bank")
    if prompt_bank is not None:
        from .prompt_exploration.bank import encode_group, validate
        validate(prompt_bank, group, cfg.prompt_exploration.evidence_mode, root=root)
    hw = tuple(group["hw"])
    if group.get("canvas"):
        from .catalog import load_source_canvas, load_target_canvas
        target_canvas = target_canvas or load_target_canvas(group)
        source_canvas = source_canvas or load_source_canvas(group)
    source = _asset(root, group["source"], "source", content_class(group))
    pose = _asset(root, group["pose"], "pose guide", POSE_UPLOAD_CLASS)
    pairs = correspondence(group)
    if foreground is None and group.get("foreground"):
        from .catalog import group_foreground
        foreground = group_foreground(root, group)
    anchors = build_anchors(group["target_people"], hw=hw, cfg=cfg.region)
    target = build_reward_target(
        _read_image(source), group["target_people"], bank, hw=hw, foreground=foreground, target_canvas=target_canvas,
        source_canvas=source_canvas, person_mapping=pairs,
    )
    support = None if target.background is None else target.background.support
    budget_before = client.ledger.summary() if client.ledger is not None else None
    separated = cfg.region.credit_protocol != "legacy"
    group_mode = cfg.judge.evaluation_mode == "group_workspace"
    rubric = generate_rubric(
        client, source, pose, task_prompt(group), anchors,
        dynamic=(False if group_mode else cfg.enable_dynamic_rubric),
        prompt_version=separated_version(cfg.judge) if separated else PROMPT_VERSION,
    )
    def encode(text):
        if cfg.rl.two_image_prompt and two_image_prompt(text) != text:
            raise ValueError("Rebuild stale four-image prompt bank before encoding")
        value = encode_condition(pipe, text, {"source": source.path, "pose": pose.path},
                                 target_hw=hw, base_sha256=base_sha)
        if [r[2] for r in value.references] != [source.sha256, pose.sha256]:
            raise ValueError("Rollout condition differs from the locked study assets")
        return value

    directory.mkdir(parents=True, exist_ok=False)
    conditions = assignments = None
    provenance = {"schema": "semantic_rl_credit_v1"}
    if cfg.rl.two_image_prompt:
        provenance["effective_prompt_sha256"] = sha256_bytes(task_prompt(group).encode())
    if prompt_bank is None:
        if frozen_group is None:
            condition = encode(task_prompt(group))
        else:
            if pipe is not None or not group_mode or cfg.enable_spatial_rl or sink is not None:
                raise ValueError("Saved candidates are for isolated group scoring only")
            condition = frozen_group.condition
        provenance["condition_sha256"] = condition.condition_sha256
    else:
        conditions, assignments = encode_group(prompt_bank, cfg.prompt_exploration.mode, schedule_index,
                                                seed, encode, policy)
        _write_json(directory / "prompt_bank.json", prompt_bank)
        _write_json(directory / "prompt_assignments.json", assignments)
        provenance = dict(schema="semantic_rl_credit_v2", prompt_bank_sha256=prompt_bank["sha256"],
                          assignments_sha256=sha256_json(assignments), schedule_index=schedule_index)

    provenance.update(person_mapping=pairs, region_order="target_left_to_right",
                      foreground_method="segmented_source_a_support" if foreground is not None else "conservative_person_boxes")
    images, assets, detections, rollouts = [], [], [], []
    if cfg.rl.sde_window:
        from .sampler import intervention_step, prepare_schedule
        scheduler, _ = prepare_schedule(pipe, (hw[0] // 16) * (hw[1] // 16), cfg.rl.steps,
                                        next(pipe.transformer.parameters()).device)
        sigmas = scheduler.sigmas.detach().cpu().tolist()
        # Offset groups but rotate each condition once per batch even with three groups.
        rotation = number if sink is not None else sum(divmod(number, cfg.rl.groups_per_update))
        sde_steps = intervention_step(cfg.rl.sde_window, sigmas, rotation)
        provenance["sde_intervention"] = {"window": cfg.rl.sde_window, "sigmas": sigmas,
                                          "group_index": number, "rotation": rotation}
    else:
        sde_steps = choose_sde_steps(cfg.rl.sde_steps, cfg.rl.sde_mode, number)
    if not sde_steps and not cfg.judge.group_reward.face_hand:
        raise ValueError("Spatial RL needs a stochastic step")
    if frozen_group is not None:
        if tuple(sde_steps) != tuple(frozen_group.sde_steps):
            raise ValueError("Frozen schedule differs")
        for i, (asset, record) in enumerate(zip(frozen_group.assets, frozen_group.rollouts, strict=True)):
            frozen_group.copy_candidate(i, directory)
            image = _read_image(asset)
            images.append(image)
            assets.append(asset)
            detections.append(bank.pose.detect(image))
            rollouts.append(record)
    for index in range(cfg.rl.group_size if frozen_group is None else 0):
        if conditions is not None:
            condition = conditions[index]
        rollout = sample_candidate(
            pipe, condition, seed=seed + index, steps=cfg.rl.steps, policy_version=policy,
            sde_steps=sde_steps, noise_level=cfg.rl.noise_level,
            save_all_step_latents=cfg.rl.save_all_step_latents,
        )
        if cfg.rl.sde_window and (rollout.schedule["sigmas"] != sigmas or len(rollout.replay) != 1
                                  or rollout.replay[0].step_index != sde_steps[0]):
            raise RuntimeError("Intervention schedule or transition budget changed")
        image = decode_latent(pipe, rollout.final_latent, hw).convert("RGB")
        candidate_dir = directory / f"{index:04d}"
        record = save_rollout(candidate_dir, image, rollout, condition, target_canvas=target_canvas,
                              **({"prompt_binding": assignments[index]} if assignments else {}))
        asset = rollout_canvas_asset(record)
        assets.append(ImageAsset("generated", candidate_dir / asset["path"], source.upload_class, asset["sha256"]))
        images.append(image)
        detections.append(bank.pose.detect(image))
        rollouts.append(rollout)

    return score_generated_group(
        cfg, group, root, directory,
        condition=condition, conditions=conditions, assignments=assignments,
        source=source, pose=pose, anchors=anchors, target=target, support=support,
        rubric=rubric, pairs=pairs, hw=hw, policy=policy, sde_steps=sde_steps, seed=seed,
        provenance=provenance, images=images, assets=assets, detections=detections, rollouts=rollouts,
        client=client, bank=bank, candidate_prefix=candidate_prefix, sink=sink,
        source_canvas=source_canvas, group_judge=group_judge, frozen_group=frozen_group,
        budget_before=budget_before,
    )


_REPEAT_PARTS = ("left_hand", "right_hand", "face", "interaction")


def _low_quality_regions(data: dict | None, cfg: SemanticRLConfig) -> list[dict]:
    """Hand, face and interaction regions whose integer score marks a clear defect."""
    if data is None:
        return []
    return [
        row for row in data["regions"]
        if (row["body_part"] in _REPEAT_PARTS or row.get("error_type") in ANATOMY_ERRORS)
        and row["evaluable"] and row["score"] is not None
        and row["score"] <= cfg.judge.repeat_max_score
    ]


def _repeat_critiques(client, rubric, assets, critiques, source, pose, cfg, matched=None) -> list[list[JudgeResult]]:
    """Re-score the candidates with the clearest defects after every first-pass critique."""
    count = cfg.judge.repeat_count
    if count < 2:
        return [[result] for result in critiques]
    flagged = []
    for index, result in enumerate(critiques):
        regions = _low_quality_regions(result.data if result.status == "ok" else None, cfg)
        if regions:
            flagged.append((min(row["score"] for row in regions), -len(regions), index))
    requests, owners, results = [], [], {}
    for _, _, index in sorted(flagged)[:max(0, cfg.judge.repeat_max_candidates)]:
        results[index] = [critiques[index]]
        for repeat in range(1, count):
            boxes = matched_crops(rubric, matched[index]) if matched is not None else None
            requests.append(lambda asset=assets[index], repeat=repeat, crops=boxes: critique_image(
                client, rubric, asset, source=source, pose=pose, repeat_index=repeat, crop_boxes=crops,
            ))
            owners.append(index)
    for index, result in zip(owners, client.evaluate_many(requests), strict=True):
        results[index].append(result)
    return [results.get(index, [result]) for index, result in enumerate(critiques)]


def _defect_stability(results: list[JudgeResult], cfg) -> dict:
    """Track every first-pass defect region across the independent repeats of one candidate."""
    valid = [result.data for result in results if result.status == "ok"]
    regions = {}
    for row in _low_quality_regions(valid[0] if valid else None, cfg):
        seen = [next((r for r in data["regions"] if r["region_id"] == row["region_id"]), None) for data in valid]
        scores = [None if r is None or not r["evaluable"] else r["score"] for r in seen]
        errors = [None if r is None else r["error_type"] for r in seen]
        numeric = [score for score in scores if score is not None]
        regions[row["region_id"]] = {
            "body_part": row["body_part"], "scores": scores, "error_types": errors,
            "score_std": statistics.pstdev(numeric) if numeric else None,
            "persistent": bool(numeric) and len(numeric) == len(valid) and max(numeric) <= cfg.judge.repeat_max_score,
            "same_error_type": len(set(errors)) == 1,
        }
    return {"attempts": len(results), "valid_repeats": len(valid), "regions": regions}


def render_saved_advantage(group_dir: Path, output: Path, cfg: SemanticRLConfig) -> dict:
    """Recompute a heatmap from immutable scores, masks, and candidate images."""
    meta = json.loads((group_dir / "credit.json").read_text(encoding="utf-8"))
    multi = cfg.prompt_exploration.enabled
    if meta["schema"] != ("semantic_rl_credit_v2" if multi else "semantic_rl_credit_v1") or meta["config_signature"] != cfg.signature():
        raise ValueError("Saved group uses a different configuration or credit schema")
    if multi:
        from .prompt_exploration.bank import verify_saved
        verify_saved(group_dir, meta, cfg.prompt_exploration)
    binary = (group_dir / "credit.pt").read_bytes()
    if sha256_bytes(binary) != meta["credit_sha256"]:
        raise ValueError("Saved credit SHA256 differs from the recorded group")
    tensors = torch.load(BytesIO(binary), map_location="cpu", weights_only=True)
    advantage, stats = regional_advantages(tensors["scores"], min_valid=cfg.region.min_valid, std_floor=cfg.region.std_floor)
    if "rank_rewards" in tensors:
        from .judge.group_reward import fuse_score_and_rank_advantages
        gr = cfg.judge.group_reward
        advantage,stats=fuse_score_and_rank_advantages(tensors["scores"], tensors["rank_rewards"],
            score_mode=gr.score_mode,lambda_rank=gr.rank_advantage_weight,
            min_valid=cfg.region.min_valid,std_floor=cfg.region.std_floor,severe_mask=tensors["fusion_severe"])
    suppressed = meta["region_statistics"].get("suppressed")
    if suppressed is not None:
        advantage = advantage.masked_fill(torch.tensor(suppressed, dtype=torch.bool), 0.)
    if "face_fallback" in tensors or "hand_fallback" in tensors:
        stats = meta["region_statistics"]
        for key, field, status in (("face_fallback", "face_identity_fallback", "identity_only"),
                                   ("hand_fallback", "hand_gesture_fallback", "gesture_only")):
            if tensors.get(key) != stats.get(field):
                raise ValueError("Fallback evidence mismatch")
            for name, info in tensors.get(key, {}).items():
                if info["status"] == status:
                    advantage[:, meta["region_ids"].index(name)] = torch.tensor(info["advantage"])
        if not torch.equal(advantage, torch.tensor(meta["advantage"], dtype=advantage.dtype)):
            raise ValueError("Saved fallback credit differs")
    if cfg.rl.category_weights is not None:
        recorded = meta["region_statistics"]
        costs = torch.tensor(recorded["anatomy_cost"], dtype=torch.bool)
        advantage = advantage.masked_fill(costs, -1.)
        if not torch.equal(advantage, torch.tensor(meta["advantage"], dtype=advantage.dtype)):
            raise ValueError("Saved category credit differs")
        stats = recorded
    images = []
    for candidate in meta["candidates"]:
        directory = group_dir / candidate["candidate"]
        info = json.loads((directory / "rollout.json").read_text(encoding="utf-8"))
        if (info["condition"]["condition_sha256"], info["policy_version"]) != (
            candidate["binding"]["condition_sha256"] if multi else meta["condition_sha256"], meta["policy_version"],
        ):
            raise ValueError("Saved candidate provenance differs from the group credit")
        asset = rollout_canvas_asset(info)
        image = ImageAsset("candidate", directory / asset["path"], meta.get("upload_class", "synthetic_qwen_t2i"),
                           asset["sha256"])
        images.append(_read_image(image))
    render_advantage_heatmap(images, torch.einsum("brt,br->bt", tensors["masks"], advantage), output)
    return stats


@torch.no_grad()
def prepare_replay(transformer, batches: list[SpatialBatch], policy: str, *, cfg, reference) -> float:
    """Verify old-policy ratios and compute the fixed reference means before gradients."""
    maximum = 0.0
    for batch in batches:
        batch.audit_means.clear()
        count = cfg.rl.post_update_samples
        selected = {k * len(batch.rollouts) // count for k in range(count)}
        for i, rollout in enumerate(batch.rollouts):
            for j, row in enumerate(rollout.replay):
                logp, mean, variance = replay_transition(transformer, batch.condition_for(i), row, policy,
                                                          noise_level=rollout.noise_level)
                if i in selected:
                    batch.audit_means[i, j] = (mean.detach().cpu().clone(), float(variance))
                error = token_replay_parity_error(logp, row.old_log_prob_tokens.to(logp.device))
                if not math.isfinite(error) or error > cfg.rl.replay_tolerance:
                    raise RuntimeError(f"First replay parity failed at seed {rollout.seed}: {error}")
                maximum = max(maximum, error)
    if reference is not None:
        with reference.use():
            for batch in batches:
                batch.references = [
                    [replay_transition(transformer, batch.condition_for(i), row, policy, noise_level=rollout.noise_level)[1].cpu()
                     for row in rollout.replay]
                    for i, rollout in enumerate(batch.rollouts)
                ]
    return maximum


@torch.no_grad()
def post_update_audit(transformer, batches, policy, cfg):
    """Compare the current distribution with the rollout policy on the exact stored states."""
    from .policy_audit import measure_shift, summarize

    records = []
    for b, batch in enumerate(batches):
        if not batch.audit_means:
            raise RuntimeError("Post-update audit needs cached old-policy means")
        for (i, j), (old_mean, old_variance) in batch.audit_means.items():
            rollout = batch.rollouts[i]
            row = rollout.replay[j]
            condition = batch.condition_for(i)
            logp, mean, variance = replay_transition(transformer, condition, row, policy,
                                                    noise_level=rollout.noise_level)
            if float(variance) != old_variance:
                raise RuntimeError("Replay transition variance changed")
            shift = measure_shift(logp.cpu(), row.old_log_prob_tokens.cpu(), mean.cpu(), old_mean,
                                  variance, batch.masks[i], batch.region_ids, cfg.rl.clip)
            records.append(dict(batch=b, candidate=i, seed=rollout.seed, step=row.step_index,
                                condition_sha256=condition.condition_sha256, **shift))
    return summarize(records, policy, cfg.rl.clip)


def iter_spatial_transition_losses(
    transformer, batches: list[SpatialBatch], *, cfg: SemanticRLConfig,
    rollout_policy: str, update_index: int, first_epoch: bool = False,
    diagnostics: list[dict] | None = None,
) -> Iterator[SpatialTransitionLoss]:
    """Yield one live Student graph for each locked stochastic action.

    ``diagnostics`` collects detached per-region ratios and losses for every transition.
    """
    for batch_index, batch in enumerate(batches):
        if batch.global_advantage is None:
            raise ValueError("The rollout batch needs its fixed global advantages")
        for i, rollout in enumerate(batch.rollouts):
            condition = batch.condition_for(i)
            device = condition.prompt_embeds.device
            masks = batch.masks[i:i + 1].to(device)
            regional = batch.advantages[i:i + 1].to(device)
            global_value = batch.global_advantage[i:i + 1].to(device)
            for j, row in enumerate(rollout.replay):
                logp, mean, variance = replay_transition(
                    transformer, condition, row, rollout_policy, noise_level=rollout.noise_level,
                )
                old_logp = row.old_log_prob_tokens.to(device)
                error = None
                if first_epoch:
                    error = token_replay_parity_error(logp, old_logp)
                    if not math.isfinite(error) or error > cfg.rl.replay_tolerance:
                        raise RuntimeError(f"Differentiable first replay drifted for seed {rollout.seed}: {error}")
                terms = {} if diagnostics is not None else None
                live = {} if cfg.rl.gradient_diagnostics else None
                region, global_loss = spatial_policy_loss(
                    logp, old_logp, masks, regional, global_value,
                    cfg=cfg.rl, update_index=update_index, diagnostics=terms, live_terms=live,
                    region_ids=batch.region_ids,
                    severe_regions=None if batch.severe_regions is None else batch.severe_regions[i:i+1],
                    severe_tokens=None if batch.severe_tokens is None else batch.severe_tokens[i:i+1],
                )
                kl = (gaussian_reference_kl(mean, batch.references[i][j].to(device), variance)
                      if batch.references else mean.new_zeros(()))
                if diagnostics is not None:
                    diagnostics.append({
                        "batch": batch_index, "candidate": i, "step_index": row.step_index,
                        **{key: terms[key][0].tolist() for key in ("mixed_advantages", "local_conflicts", "post_mix_suppressed",
                            "protected_token_counts", "disputed_tokens", "effective_areas", "positive_ratios", "negative_ratios")},
                        **{key: terms[key][0].tolist() for key in ("region_weights", "anatomy_cost") if key in terms},
                        "region_ratios": terms["region_ratios"][0].tolist(),
                        "raw_region_losses": terms["raw_region_losses"][0].tolist(),
                        "region_losses": terms["region_losses"][0].tolist(),
                        "region_areas": terms["region_areas"][0].tolist(),
                        "region_loss": float(region.detach()), "alpha": terms["alpha"], "update_index": update_index,
                        "region_present": terms["region_present"][0].tolist(),
                        "global_loss": float(terms["global_losses"][0]), "reference_kl": float(kl.detach()),
                    })
                yield SpatialTransitionLoss(region, global_loss, kl, error,
                                            None if live is None else live["contributions"][0], batch_index, i,
                                            None if live is None else live["global_ratio"])


def has_policy_signal(batches, cfg, update_index):
    """Test the effective terms, including warmup and masks, before touching optimizer state."""
    alpha = spatialflow_alpha(cfg, update_index) if cfg.region_objective == "spatialflow_paper" else 1.
    for batch in batches:
        if batch.global_advantage is None:
            raise ValueError("Missing global advantage")
        if cfg.preserve_local_direction or cfg.category_weights is not None or (
                getattr(batch, "severe_tokens", None) is not None and batch.severe_tokens.any()):
            # A low-variance or fully protected batch can have nonzero raw advantages but zero gradient.
            with torch.enable_grad():
                delta = torch.zeros_like(batch.masks[:, 0, :], requires_grad=True)
                local, whole = spatial_policy_loss(delta, torch.zeros_like(delta), batch.masks,
                    batch.advantages, batch.global_advantage, cfg=cfg, update_index=update_index,
                    severe_regions=batch.severe_regions, severe_tokens=batch.severe_tokens, region_ids=batch.region_ids)
                grad, = torch.autograd.grad(cfg.lambda_region * local + cfg.lambda_global * whole, delta)
                if grad.any():
                    return True
            continue
        if cfg.lambda_global and batch.global_advantage.any():
            return True
        mixed = alpha * batch.advantages + (1 - alpha) * batch.global_advantage[:, None]
        if cfg.lambda_region and ((batch.masks.sum(-1) > 0) & (mixed != 0)).any():
            return True
    return False


def update_spatial_policy(
    transformer, optimizer, batches: list[SpatialBatch], *, cfg: SemanticRLConfig,
    active: list[torch.nn.Parameter], rollout_policy: str, update_index: int, first_epoch: bool = False,
    diagnostics: list[dict] | None = None,
) -> dict:
    """Replay a single policy cohort with one graph in memory at a time."""
    transitions = sum(len(rollout.replay) for batch in batches for rollout in batch.rollouts)
    if not transitions:
        raise ValueError("No stochastic actions to update")
    if not has_policy_signal(batches, cfg.rl, update_index):
        raise RuntimeError("No active global or regional policy signal; no optimizer step")
    audit = GradientAudit(active) if cfg.rl.gradient_diagnostics else None
    optimizer.zero_grad(set_to_none=True)
    sums = dict(region=0.0, global_loss=0.0, kl=0.0, total=0.0)
    ratio_error = None
    for terms in iter_spatial_transition_losses(
        transformer, batches, cfg=cfg, rollout_policy=rollout_policy, update_index=update_index, first_epoch=first_epoch,
        diagnostics=diagnostics,
    ):
        if terms.first_replay_deviation is not None:
            ratio_error = max(ratio_error or 0.0, terms.first_replay_deviation)
        loss = cfg.rl.lambda_region * terms.region + cfg.rl.lambda_global * terms.global_loss + cfg.rl.beta_kl * terms.kl
        if not torch.isfinite(loss):
            raise RuntimeError("Spatial policy loss is non-finite")
        if audit is not None:
            audit.transition(terms, batches[terms.batch_index], cfg.rl, transitions)
        (loss / transitions).backward()
        for name, value in (("region", terms.region), ("global_loss", terms.global_loss), ("kl", terms.kl), ("total", loss)):
            sums[name] += float(value.detach()) / transitions
    gradient = float(torch.nn.utils.clip_grad_norm_(active, cfg.rl.max_grad, error_if_nonfinite=True))
    if gradient <= 0:
        raise RuntimeError("The locked batch produced no LoRA gradient")
    extra = {"gradient_audit": audit.report()} if audit is not None else {}
    if cfg.prompt_exploration.enabled:
        before = [p.detach().cpu().clone() for p in active]
    if cfg.rl.trust_limits is not None:
        from .policy_audit import guarded_step
        if any(len(b.audit_means) != sum(len(r.replay) for r in b.rollouts) for b in batches):
            raise RuntimeError("Incomplete trust audit coverage")
        extra.update(guarded_step(optimizer, active, cfg.rl,
                                   lambda: post_update_audit(transformer, batches, rollout_policy, cfg)))
    else:
        optimizer.step()
        if cfg.rl.post_update_samples:
            extra["post_update"] = post_update_audit(transformer, batches, rollout_policy, cfg)
    if cfg.prompt_exploration.enabled:
        squared = sum(float((p.detach().cpu().float() - old.float()).square().sum())
                      for p, old in zip(active, before, strict=True))
        norm = sum(float(old.float().square().sum()) for old in before)
        extra["lora_delta_l2"] = math.sqrt(squared)
        extra["lora_relative_l2"] = math.sqrt(squared / norm) if norm else None
    return {**sums, **extra, "gradient_norm": gradient, "transitions": transitions,
            "differentiable_first_replay_deviation": ratio_error}


def _frozen_digest(pipe):
    return _tensor_digest(
        (f"{name}.{key}", value)
        for name, module in (("transformer", pipe.transformer), ("vae", pipe.vae), ("text_encoder", pipe.text_encoder))
        for key, value in module.named_parameters() if not value.requires_grad
    )


def _selected_groups(manifests, group_ids, cfg):
    groups = {}
    for manifest in manifests:
        # Candidates are sampled on policy, so a rollout catalog does not need to list any.
        catalog = load_study_manifest(manifest, cfg, require_candidates=False)
        for group in catalog["groups"]:
            group_id = group["group_id"]
            if Path(group_id).name != group_id or group_id in (".", "..") or "\\" in group_id:
                raise ValueError("Invalid run directory for a condition group")
            if group_id in groups:
                raise ValueError("Duplicate condition group across catalogs")
            if cfg.rl.two_image_prompt:
                version = cfg.rl.dual_prompt_version if group["scene"] == "dual" else None
                group = {**group, "prompt": dual_rl_prompt(group["prompt"], version)}
            groups[group_id] = ({**group, "hw": catalog["hw"], "canvas": catalog.get("canvas")},
                                manifest.resolve().parent, catalog["manifest_sha256"])
    if not group_ids or any(group_id not in groups for group_id in group_ids) or len(set(group_ids)) != len(group_ids):
        raise ValueError("Select distinct group IDs from the locked input manifests")
    return [groups[group_id] for group_id in group_ids]


def choose_cohort(selected, cfg, batch_index):
    if not cfg.rl.shuffle_pool:
        return selected
    import random
    rng = random.Random(sha256_json([cfg.seed, batch_index, "condition-pool-v1"]))
    return rng.sample(selected, cfg.rl.groups_per_update)


def scoring_client(cfg):
    if cfg.judge.evaluation_mode == "group_workspace":
        # Only static rubric generation is used here. GroupRewardJudge owns the transport.
        from types import SimpleNamespace
        return SimpleNamespace(backend=SimpleNamespace(revision=cfg.judge.model_revision),ledger=None)
    return JudgeClient(cfg.judge)


def check_group_training(cfg):
    """Keep diagnostic rollouts separate from policy updates. No inferred trust threshold."""
    if cfg.judge.evaluation_mode != "group_workspace":
        return
    if not cfg.lora.init_from or not cfg.lora.init_sha256:
        raise ValueError("Group training requires an explicit parent LoRA and SHA256")
    if cfg.rl.trust_limits is None or cfg.rl.post_update_samples != cfg.rl.group_size:
        raise ValueError("Group training requires calibrated trust limits and full audit; use score-rollout for diagnostics")
    if any((cfg.enable_native_adapter,cfg.enable_correction_sft,cfg.enable_semantic_correction,
            cfg.enable_velocity_distillation,cfg.enable_on_policy_distillation)):
        raise ValueError("Group policy updates require the isolated DiT LoRA profile")


def _check_pilot_transition(old, new, *, local_rewards=False, hand_rewards=False, two_image=False,
                            forty_limits=None, judge_model=False):
    """Allow a separately signed pilot to change only the audited gates and cache location."""
    old.validate()
    new.validate()
    check_group_training(old)
    check_group_training(new)
    left, right = old.to_dict(), new.to_dict()
    if old.judge.evaluation_mode != "group_workspace" or not new.rl.require_hand_signal:
        raise ValueError("Expected a gated group pilot")
    if judge_model:
        from .judge.group_reward.cli_runner import SUPPORTED_CLI_MODELS
        if (new.judge.model == old.judge.model or new.judge.model not in SUPPORTED_CLI_MODELS
                or new.judge.reasoning_effort != old.judge.reasoning_effort):
            raise ValueError("Invalid judge model transition")
        for doc in (left, right):
            doc["judge"].pop("model", None)
            doc["judge"].pop("model_revision", None)
    if forty_limits is not None:
        if old.rl.steps == 10:
            bad = (not two_image or new.rl.steps != 40 or old.rl.sde_steps != [1, 2, 3]
                   or new.rl.sde_steps != [5, 9, 14] or new.rl.dual_prompt_version != "replace_pose_v1"
                   or new.rl.trust_limits != forty_limits or "max_kl_by_step" not in forty_limits
                   or forty_limits["lr_factor"] != old.rl.trust_limits["lr_factor"]
                   or any(forty_limits["max_kl_by_step"][str(b)] > old.rl.trust_limits["max_kl_by_step"][str(a)]
                          for a, b in zip(old.rl.sde_steps, new.rl.sde_steps, strict=True)))
        elif old.rl.steps == 40:
            ceilings = {"5": 1.122e-6, "9": 1.784e-6, "14": 2.489e-6}
            bad = (two_image or new.rl.steps != 40 or old.rl.sde_steps != [5, 9, 14]
                   or new.rl.sde_steps != [5, 9, 14] or new.rl.dual_prompt_version != "replace_pose_v1"
                   or new.rl.trust_limits != forty_limits or "max_kl_by_step" not in forty_limits
                   or forty_limits["lr_factor"] != old.rl.trust_limits["lr_factor"]
                   or any(forty_limits["max_kl_by_step"][k] > ceilings[k] for k in ceilings))
        else:
            bad = True
        if bad:
            raise ValueError("Invalid calibrated 40-step transition")
        for doc in (left, right):
            for key in ("steps", "sde_steps", "trust_limits"):
                doc["rl"].pop(key)
    if two_image:
        if (local_rewards or hand_rewards or not new.rl.two_image_prompt
                or old.rl.dual_prompt_version is not None
                or (old.rl.two_image_prompt and new.rl.dual_prompt_version is None)):
            raise ValueError("Expected an isolated two-image transition")
        left["rl"].pop("two_image_prompt", None)
        right["rl"].pop("two_image_prompt")
        right["rl"].pop("dual_prompt_version", None)
    elif hand_rewards:
        if local_rewards:
            raise ValueError("Use one reward transition at a time")
        for key in ("neutralize_overlap", "hand_gesture_fallback"):
            if key in left["rl"] or right["rl"].pop(key, None) is not True:
                raise ValueError("Unexpected hand reward transition")
    elif local_rewards:
        # One-way opt-in only. Preserve the original KL, hand, skip and optimizer settings.
        for key, value in dict(severe_candidate_gate=True, count_penalty_floor=.03,
                               preserve_local_direction=True, face_identity_fallback=True,
                               endpoint_weight=.5).items():
            if key in left["rl"] or right["rl"].pop(key, None) != value:
                raise ValueError("Unexpected local reward transition")
    for doc in (left, right):
        doc["judge"].pop("cache_root", None)
        if not local_rewards and not hand_rewards and not two_image:
            for key in ("trust_limits", "max_skipped_batches", "require_hand_signal"):
                doc["rl"].pop(key, None)
    if left != right:
        raise ValueError("Pilot transition changed a locked training variable")


def _has_hand_signal(batch, cfg=None, step=0):
    if cfg is not None and cfg.neutralize_overlap:
        delta = torch.zeros_like(batch.masks[:, 0, :])
        diag = {}
        spatial_policy_loss(delta, delta, batch.masks, batch.advantages, batch.global_advantage,
                            cfg=cfg, update_index=step, diagnostics=diag, region_ids=batch.region_ids,
                            severe_regions=batch.severe_regions, severe_tokens=batch.severe_tokens)
        return any(name.endswith(("_hand", ":interaction")) and
                   bool(((diag["effective_areas"][:, j] > 0) & (batch.advantages[:, j] != 0)
                         & (diag["region_losses"][:, j] != 0)).any())
                   for j, name in enumerate(batch.region_ids))
    return any((name.endswith("_hand") or name.endswith(":interaction"))
               and bool(((batch.masks[:, j].sum(-1) > 0) & (batch.advantages[:, j] != 0)).any())
               for j, name in enumerate(batch.region_ids))


def _resume_difficult(phase, selected, cfg, policy, step, index, skipped, tokens):
    """Consume only contiguous, completed hard-group records under this exact signature."""
    while True:
        batch = phase / f"batch-{index:04d}"
        path = batch / "skipped.json"
        if not path.exists():
            break
        note = json.loads(path.read_bytes())
        if note.get("reason") != HARD_REASON:
            break
        group = choose_cohort(selected, cfg, index)[0][0]["group_id"]
        expected = hard_record(batch / group, policy=policy, step=step, skipped=skipped,
                               index=index, tokens=note["tokens_after"], size=cfg.rl.group_size,
                               signature=cfg.signature(), count_floor=cfg.rl.count_penalty_floor)
        if (note != expected or (batch / "rejected.json").exists()
                or note["tokens_before"] < tokens):
            raise ValueError("Difficult-group skip evidence mismatch")
        if skipped >= cfg.rl.max_skipped_batches:
            raise RuntimeError("Difficult-group replacement budget exhausted")
        tokens = note["tokens_after"]
        index += 1
        skipped += 1
    return index, skipped, tokens


def _resume_skips(checkpoint, marker, selected, cfg, proofs):
    """Advance past proven no-signal groups only. Never jump over optimizer or LR changes."""
    index = marker["extra"]["next_batch_index"]
    skipped = marker["extra"].get("skipped_batches", 0)
    if (not cfg.rl.shuffle_pool or not cfg.rl.require_hand_signal or cfg.rl.groups_per_update != 1
            or cfg.rl.replay_epochs != 1 or index != marker["step"] + skipped
            or skipped + len(proofs) > cfg.rl.max_skipped_batches):
        raise ValueError("Invalid skip history for this checkpoint")
    for skip_sha, credit_sha in proofs:
        batch = checkpoint.parent / f"batch-{index:04d}"
        group = choose_cohort(selected, cfg, index)[0][0]["group_id"]
        note_raw = (batch / "skipped.json").read_bytes()
        credit_raw = (batch / group / "credit.json").read_bytes()
        if (sha256_bytes(note_raw) != skip_sha or sha256_bytes(credit_raw) != credit_sha
                or (batch / "rejected.json").exists()):
            raise ValueError("Skip evidence mismatch")
        note, credit = json.loads(note_raw), json.loads(credit_raw)
        active = credit["region_statistics"]["active_regions"]
        if (note != dict(policy=marker["policy_version"], step=marker["step"],
                         reason="no_hand_or_interaction_signal", skipped_before=skipped)
                or credit["policy_version"] != marker["policy_version"] or credit["group_id"] != group
                or credit["config_signature"] != marker["run_signature"]
                or not active or len(active) != len(credit["region_ids"])
                or any(flag is not False for flag in active)):
            raise ValueError("Skip evidence does not match the policy or inactive cohort")
        index += 1
        skipped += 1
    return index, skipped


def run_spatial_rl(
    cfg: SemanticRLConfig,
    *,
    manifests: list[Path],
    group_ids: list[str],
    output: Path,
    device: str,
    sdpose_python: Path,
    updates: int,
    resume: Path | None = None,
    group_judge=None,
    resume_cfg: SemanticRLConfig | None = None,
    resume_skips=(),
    resume_difficult_phases: tuple[Path, ...] = (),
    local_reward_transition: bool = False,
    hand_reward_transition: bool = False,
    two_image_transition: bool = False,
    forty_limits: dict | None = None,
    judge_model_transition: bool = False,
    rollout_limit: int | None = None,
) -> dict:
    from .checkpoint import load_checkpoint, save_checkpoint

    if cfg.judge.group_reward.face_hand:
        raise ValueError("Use the five-arm face-hand runner for local-only advantages")
    if not cfg.enable_spatial_rl or not cfg.train_lora or min(updates, cfg.rl.replay_epochs, cfg.rl.save_every) < 1:
        raise ValueError("Spatial RL requires LoRA training and positive update and checkpoint counts")
    from .calibration import validate_body_calibration
    cfg.validate()
    check_group_training(cfg)
    if (local_reward_transition or hand_reward_transition or two_image_transition
            or forty_limits is not None or judge_model_transition) and resume_cfg is None:
        raise ValueError("Local reward transition needs a signed parent configuration")
    if rollout_limit is not None and (type(rollout_limit) is not int or rollout_limit < 1
            or cfg.rl.groups_per_update != 1 or cfg.rl.save_every != 1 or cfg.rl.replay_epochs != 1):
        raise ValueError("Rollout limit requires one group, epoch and checkpoint per update")
    if resume_skips and resume is None:
        raise ValueError("Skip evidence requires a parent checkpoint")
    if resume_difficult_phases and (resume is None or not cfg.rl.severe_candidate_gate):
        raise ValueError("Difficult-group recovery requires a gated parent checkpoint")
    if resume_cfg is not None:
        if resume is None:
            raise ValueError("Pilot transition requires a committed checkpoint")
        _check_pilot_transition(resume_cfg, cfg, local_rewards=local_reward_transition,
                                hand_rewards=hand_reward_transition, two_image=two_image_transition,
                                forty_limits=forty_limits, judge_model=judge_model_transition)
    validate_body_calibration(cfg, manifests)
    selected = _selected_groups(manifests, group_ids, cfg)
    for group, _, _ in selected:
        if group.get("scene") == "dual" and two_image_prompt(group["prompt"]) != group["prompt"]:
            raise ValueError("Four-image prompt in two-image training. Enable rl.two_image_prompt.")
    if cfg.rl.shuffle_pool and len(selected) < cfg.rl.groups_per_update:
        raise ValueError("Condition pool smaller than cohort")
    if not cfg.rl.shuffle_pool and cfg.region.credit_protocol != "legacy" and len(selected) != cfg.rl.groups_per_update:
        raise ValueError("Supply exactly groups_per_update distinct groups per cohort")
    banks, binding = {}, {}
    if cfg.prompt_exploration.enabled:
        from .prompt_exploration.bank import load_banks
        banks = load_banks(selected, cfg.prompt_exploration)
        binding = {"prompt_schedule_v1": [[g["group_id"], sha, banks[g["group_id"]]["sha256"]]
                                          for g, _, sha in selected]}
    if cfg.rl.shuffle_pool or cfg.rl.max_skipped_batches or cfg.rl.trust_limits is not None:
        binding["condition_pool_v1"] = [[g["group_id"], sha] for g, _, sha in selected]
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "config.json", cfg.to_dict())
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    pipe, base_sha, _, initialization = load_pipeline(cfg, device)
    transformer = pipe.transformer
    if cfg.rl.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    active, frozen = select_trainable_and_frozen(transformer)
    optimizer = torch.optim.AdamW(active, lr=cfg.rl.lr, weight_decay=cfg.rl.weight_decay)
    reference = FrozenReference(active, storage_device="cpu") if cfg.enable_reference_kl else None
    step, batch_index, skipped, parent = 0, 0, 0, None
    restored_tokens = 0
    if resume is not None:
        restored = load_checkpoint(resume, transformer, optimizer, cfg=resume_cfg or cfg,
                                   base_sha256=base_sha, reference=reference)
        step, batch_index = int(restored["step"]), int(restored["extra"]["next_batch_index"])
        skipped = restored["extra"].get("skipped_batches", 0)
        if (any(restored["extra"].get(k) != v for k, v in binding.items())
                or not 0 <= skipped <= cfg.rl.max_skipped_batches
                or (cfg.rl.replay_epochs == 1 and step + skipped != batch_index)
                or restored["policy_version"] != _policy_version(transformer, base_sha, step)):
            raise ValueError("Prompt Bank, group order, budget or policy changed on resume")
        parent = {"commit_sha256": restored["commit_sha256"], "step": step, "path": str(resume)}
        if resume_skips:
            batch_index, skipped = _resume_skips(resume, restored, selected, cfg, resume_skips)
        if cfg.rl.severe_candidate_gate:
            restored_tokens = restored["extra"].get("judge_tokens", 0)
            # A restart can fail before its first optimizer commit in a separate output directory.
            for phase in (resume.parent, *resume_difficult_phases):
                before = batch_index
                batch_index, skipped, restored_tokens = _resume_difficult(
                    phase, selected, cfg, restored["policy_version"], step, batch_index, skipped, restored_tokens)
                if phase != resume.parent and before == batch_index:
                    raise ValueError("No matching difficult-group evidence in supplied phase")
        if resume_cfg is not None or resume_skips or batch_index != restored["extra"]["next_batch_index"]:
            _write_json(output / "transition.json", dict(parent=parent, old=restored["run_signature"],
                        new=cfg.signature(), next_batch_index=batch_index, skipped_batches=skipped,
                        skip_proofs=resume_skips, difficult_phases=list(map(str, resume_difficult_phases)),
                        restored_judge_tokens=restored_tokens))
    if binding and resume is None:
        initial = output / "checkpoint-000000"
        marker = save_checkpoint(initial, transformer, optimizer, cfg=cfg, step=0, base_sha256=base_sha,
                                 policy_version=_policy_version(transformer, base_sha, 0), reference=reference,
                                 extra={"next_batch_index": 0, "parent": None, **binding})
        parent = {"commit_sha256": marker["commit_sha256"], "step": 0, "path": str(initial)}
    initial_digest = lora_parameters_digest(transformer)
    print("Verifying frozen Qwen tensors before spatial RL", flush=True)
    frozen_before = _frozen_digest(pipe)
    client = scoring_client(cfg)
    active_group_judge = group_judge
    if active_group_judge is None and cfg.judge.evaluation_mode == "group_workspace":
        from .judge.group_reward import GroupRewardJudge
        active_group_judge = GroupRewardJudge(cfg.judge)
    if cfg.rl.severe_candidate_gate:
        active_group_judge.tokens = max(active_group_judge.tokens, restored_tokens)
    usage_before = client.ledger.summary() if client.ledger is not None else None
    final_step = step + updates
    start_batch = batch_index
    updates_log, training_groups = [], []
    with SDPoseWorker(sdpose_python, device=device) as worker:
        bank, evaluator = load_reward_bank(cfg.models_root, worker)
        while step < final_step:
            if rollout_limit is not None and batch_index - start_batch >= rollout_limit:
                if not updates_log:
                    raise RuntimeError("Rollout limit reached without an accepted update")
                break
            started = time.monotonic()
            policy = _policy_version(transformer, base_sha, step)
            batches, rewards = [], []
            cohort = choose_cohort(selected, cfg, batch_index)
            for offset, (group, root, catalog_sha) in enumerate(cohort):
                group_number = batch_index * len(cohort) + offset
                directory = output / f"batch-{batch_index:04d}" / group["group_id"]
                try:
                    batch, scores = _make_group(
                        pipe, cfg, group, root, directory, client=client, bank=bank, base_sha=base_sha, policy=policy,
                        number=group_number, seed=cfg.seed + group_number * cfg.rl.group_size,
                        prompt_bank=banks.get(group["group_id"]), schedule_index=batch_index,
                        group_judge=active_group_judge,
                    )
                except _RejectedScoreGroup:
                    _write_json(directory.parent / "skipped.json", dict(
                        reason="invalid_judge_scores", policy=policy, step=step, skipped_before=skipped))
                    if skipped >= cfg.rl.max_skipped_batches:
                        raise RuntimeError("Judge replacement budget exhausted, no optimizer step")
                    skipped += 1
                    batch_index += 1
                    break
                batches.append(batch)
                rewards.append(scores)
                if not cfg.rl.severe_candidate_gate or len(batch.anatomy["failures"]) != cfg.rl.group_size:
                    training_groups.append({"group_id": group["group_id"], "catalog_sha256": catalog_sha,
                                            "directory": str(directory.relative_to(output)), "policy_version": policy})
            if not batches:
                continue
            mode = "sum" if (cfg.rl.lambda_region == 0 and cfg.region.credit_protocol != "legacy"
                             or sum(weight > 0 for weight in cfg.rl.global_weights.values()) == 1) else "gdpo-guarded"
            global_values, trace = global_advantages(rewards, cfg.rl.global_weights,
                                               mode="masked-gdpo" if cfg.rl.masked_min_valid is not None else mode,
                                               min_valid=cfg.rl.masked_min_valid)
            for batch, values in zip(batches, global_values, strict=True):
                batch.global_advantage = values
            if cfg.rl.severe_candidate_gate:
                gate = gate_batch(batches[0], batches[0].anatomy)
                trace["severe_candidate_gate"] = gate
            _write_json(output / f"batch-{batch_index:04d}" / "global_advantages.json", trace)
            reason = None
            if cfg.rl.severe_candidate_gate and gate["skip"]:
                reason = HARD_REASON
            elif cfg.rl.require_visibility_review and any(b.pending_reviews for b in batches):
                reason = "pending_visibility_review"
            elif cfg.rl.require_hand_signal and not _has_hand_signal(batches[0], cfg.rl, step):
                reason = "no_hand_or_interaction_signal"
            elif not has_policy_signal(batches, cfg.rl, step):
                reason = "no_policy_signal"
            if reason:
                note = dict(reason=reason, policy=policy, step=step, skipped_before=skipped)
                if reason == HARD_REASON:
                    note = hard_record(directory, policy=policy, step=step, skipped=skipped,
                                       index=batch_index, tokens=active_group_judge.tokens,
                                       size=cfg.rl.group_size, signature=cfg.signature(),
                                       count_floor=cfg.rl.count_penalty_floor)
                _write_json(output / f"batch-{batch_index:04d}" / "skipped.json", note)
                if skipped >= cfg.rl.max_skipped_batches:
                    raise RuntimeError(f"{reason}: replacement budget exhausted, no optimizer step")
                skipped += 1
                batch_index += 1
                continue
            parity = prepare_replay(transformer, batches, policy, cfg=cfg, reference=reference)
            epochs = min(cfg.rl.replay_epochs, final_step - step)
            for epoch in range(epochs):
                transitions = []
                log = update_spatial_policy(
                    transformer, optimizer, batches, cfg=cfg, active=active, rollout_policy=policy,
                    update_index=step, first_epoch=epoch == 0, diagnostics=transitions,
                )
                if not log.get("accepted", True):
                    _write_json(output / f"batch-{batch_index:04d}" / "rejected.json",
                                dict(policy=policy, step=step, audit=log, transitions=transitions))
                    if skipped >= cfg.rl.max_skipped_batches:
                        raise RuntimeError("Trust gate rolled back update, replacement budget exhausted")
                    skipped += 1
                    break
                _write_json(output / f"replay-{step+1:06d}.json", {
                    "region_ids_by_batch": [list(batch.region_ids) for batch in batches], "transitions": transitions})
                step += 1
                log.update(step=step, epoch=epoch, rollout_policy_version=policy, first_replay_parity=parity)
                if banks:
                    log["elapsed_seconds"] = time.monotonic() - started
                updates_log.append(log)
                _write_json(output / f"update-{step:06d}.json", log)
                print(f"Update {step}: grad norm {log['gradient_norm']:.6g}, first replay deviation {parity:.6g}", flush=True)
            batch_index += 1
            if not log.get("accepted", True):
                continue
            if step == final_step or (banks and step in (1, 3, 5, 10)) or step // cfg.rl.save_every > (step - epochs) // cfg.rl.save_every:
                checkpoint = output / f"checkpoint-{step:06d}"
                marker = save_checkpoint(
                    checkpoint, transformer, optimizer, cfg=cfg, step=step,
                    base_sha256=base_sha, policy_version=_policy_version(transformer, base_sha, step),
                    reference=reference, extra={"next_batch_index": batch_index, "skipped_batches": skipped,
                                                "parent": parent, **binding,
                                                **({"judge_tokens": active_group_judge.tokens}
                                                   if cfg.rl.severe_candidate_gate else {})},
                )
                parent = {"commit_sha256": marker["commit_sha256"], "step": step, "path": str(checkpoint)}
    final_digest = lora_parameters_digest(transformer)
    final_checkpoint = output / f"checkpoint-{step:06d}"
    marker = load_checkpoint(final_checkpoint, transformer, None, cfg=cfg, base_sha256=base_sha)
    if lora_parameters_digest(transformer) != final_digest or initial_digest == final_digest:
        raise RuntimeError("LoRA update or checkpoint reload failed its parameter digest check")
    unchanged = _frozen_digest(pipe) == frozen_before and all(value.grad is None for value in frozen)
    if not unchanged:
        raise RuntimeError("A frozen model tensor changed during spatial RL")
    verify_freeze_integrity(transformer, expected_lora_count=len(active))
    report = {
        "schema": "semantic_rl_spatial_run_v1", "base_manifest_sha256": base_sha, "initialization": initialization,
        "config_signature": cfg.signature(), "group_size": cfg.rl.group_size, "groups": training_groups,
        "rollout_limit": rollout_limit, "attempted_batches": batch_index - start_batch,
        "skipped_batches": skipped, "optimizer_updates": updates_log, "evaluator": evaluator, "frozen_sha256": frozen_before,
        "frozen_unchanged": unchanged, "initial_lora_digest": initial_digest, "final_lora_digest": final_digest,
        "checkpoint": {"path": final_checkpoint.name, "commit_sha256": marker["commit_sha256"], "reloaded": True},
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
        "judge_budget_before": usage_before,
        "judge_budget_after": client.ledger.summary() if client.ledger is not None else None,
    }
    _write_json(output / "run.json", report)
    return report
