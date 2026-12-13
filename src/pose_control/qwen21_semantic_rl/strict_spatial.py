"""Regional advantages for a locked strict-judge group, independent of the global gate."""
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from .advantage import regional_advantages
from .judge.schema import validate_box
from .regions import _add_box_mask, _expand, _token_grid, _validate_config, body_defect_region


@dataclass
class GroupCredit:
    names: list[str]
    boxes: list
    reasons: list
    scores: torch.Tensor
    masks: torch.Tensor
    advantages: torch.Tensor
    stats: dict


def local_only(cfg):
    """An explicit ablation, leaving the paper schedule and training defaults intact."""
    return replace(cfg, region_objective="spatialflow_paper", spatialflow_alpha_max=1.,
                   spatialflow_warmup_steps=0, lambda_global=0., lambda_region=1., beta_kl=0.)


def strict_group_credit(anchors, candidates, results, *, hw, cfg, legacy_replay=False):
    """Use target eligibility and SDPose-matched geometry, never a VLM crop as a defect box."""
    _validate_config(cfg)
    _token_grid(hw)
    parts = {"face", "left_hand", "right_hand", "interaction"}
    if cfg.credit_protocol == "localized_body" and not legacy_replay:
        parts.add("body")
    specs = [s for s in anchors if s.body_part in parts and s.expected_visible and s.bbox is not None]
    names = [s.region_id + ("_defect" if s.body_part == "body" else "") for s in specs]
    if not specs or len(set(names)) != len(names) or len(candidates) < 2 or len(candidates) != len(results):
        raise ValueError("Invalid spatial group or anchors")
    scores = torch.full((len(results), len(specs)), torch.nan)
    blocked = torch.zeros_like(scores, dtype=torch.bool)
    masks, boxes, reasons = [], [], []
    for i, (candidate, result) in enumerate(zip(candidates, results, strict=True)):
        pixels = np.zeros((len(specs), *hw), dtype=np.float32)
        boxes.append([])
        reasons.append([])
        for j, spec in enumerate(specs):
            ref = candidate["reference_regions"][spec.region_id]
            contact = spec.body_part == "interaction"
            key = "interaction" if contact else spec.region_id.replace(":", "_")
            item = result["regions"][key]
            box = ref.get("bbox_1000") if ref["detectable"] and ref["matched"] else None
            reason = "detected"
            error = item.get("raw_error")
            if not legacy_replay and error == "occluded_normal":
                boxes[i].append(None)
                reasons[i].append("occluded_normal")
                continue
            if spec.body_part == "body":
                defect = result.get("boxes", {}).get(key)
                if item["score"] is None or (not item["errors"] and item["score"] <= 1):
                    reason = "anatomy_unassessable"
                else:
                    scores[i,j], reason = body_defect_region(
                        ref, defect, item["errors"], pixels=pixels[j], cfg=cfg)
                boxes[i].append(defect if reason == "localized_body_defect" else None)
                reasons[i].append(reason)
                blocked[i,j] = True
                continue
            if contact and (box is None or item["score"] is None):
                boxes[i].append(None)
                reasons[i].append("no_contact_evidence")
                continue
            if not legacy_replay and error in ("missing_hand", "missing_abnormal"):
                box, reason = spec.bbox, "missing_abnormal"
            elif (not legacy_replay and cfg.credit_protocol != "legacy" and cfg.visibility_policy == "review"
                  and (box is None or item["score"] is None)):
                boxes[i].append(None)
                reasons[i].append("unassessable_" + (error or "unknown") if item["score"] is None else "detector_miss")
                continue
            elif box is None:
                box, reason = spec.bbox, "miss_target_zero" if legacy_replay or not error else "detector_miss"
            elif item["score"] is None:
                reason = "unassessable_zero" if legacy_replay or not error else "unassessable_" + error
            validate_box(box)
            if reason == "detected":
                value = item["raw_score"]
                if type(value) is not int or not 0 <= value <= 4:
                    raise ValueError("Expected verified regional score")
                scores[i, j] = value / 4
                blocked[i, j] = item["score"] <= 1
            else:
                scores[i, j] = 0
                blocked[i, j] = True
            boxes[i].append(list(box))
            reasons[i].append(reason)
            _add_box_mask(pixels[j], box, _expand(box, cfg.bbox_prior_expand), cfg)
        masks.append(F.avg_pool2d(torch.from_numpy(pixels)[:, None], 16).flatten(1))
    advantage, stats = regional_advantages(scores, min_valid=cfg.min_valid, std_floor=cfg.std_floor)
    # Never reward the least broken severe example. A tie has zero credit even on a valid ROI.
    suppress = blocked & (advantage > 0)
    stats["suppressed"] = suppress.tolist()
    stats["severe_regions"] = blocked.tolist()
    advantage = advantage.masked_fill(suppress, 0.)
    mask = torch.stack(masks) * torch.tensor(stats["active_regions"])[None, :, None]
    mask = mask / mask.sum(dim=1, keepdim=True).clamp_min(1)
    return GroupCredit(names, boxes, reasons, scores, mask, advantage, stats)
