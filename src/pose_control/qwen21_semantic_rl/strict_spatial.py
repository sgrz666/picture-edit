"""Regional advantages for a locked strict-judge group, independent of the global gate."""
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from .advantage import regional_advantages
from .judge.schema import validate_box
from .regions import _add_box_mask, _expand, _token_grid, _validate_config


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


def strict_group_credit(anchors, candidates, results, *, hw, cfg):
    """Use target eligibility and SDPose-matched geometry, never a VLM crop as a defect box."""
    _validate_config(cfg)
    _token_grid(hw)
    specs = [s for s in anchors if s.body_part in ("face", "left_hand", "right_hand", "interaction")
             and s.expected_visible and s.bbox is not None]
    names = [s.region_id for s in specs]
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
            if contact and (box is None or item["score"] is None):
                boxes[i].append(None)
                reasons[i].append("no_contact_evidence")
                continue
            if box is None:
                box, reason = spec.bbox, "miss_target_zero"
            elif item["score"] is None:
                reason = "unassessable_zero"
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
    advantage = advantage.masked_fill(suppress, 0.)
    mask = torch.stack(masks) * torch.tensor(stats["active_regions"])[None, :, None]
    mask = mask / mask.sum(dim=1, keepdim=True).clamp_min(1)
    return GroupCredit(names, boxes, reasons, scores, mask, advantage, stats)
