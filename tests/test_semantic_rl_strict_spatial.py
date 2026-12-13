import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import RegionConfigSpec, RLConfigSpec
from src.pose_control.qwen21_semantic_rl.judge.schema import RegionSpec
from src.pose_control.qwen21_semantic_rl.spatial_loss import spatial_policy_loss
from src.pose_control.qwen21_semantic_rl.strict_spatial import local_only, strict_group_credit


def group(scores, part="face", missed=(), capped=()):
    name = "p1:" + part
    spec = RegionSpec(name, "p1", part, True, (0, 0, 200, 200))
    candidates, results = [], []
    for i, value in enumerate(scores):
        ref = dict(detectable=i not in missed, matched=True, bbox_1000=(650, 650, 900, 900))
        candidates.append({"reference_regions": {name: ref}})
        key = "interaction" if part == "interaction" else "p1_" + part
        results.append(dict(overall=1, regions={key: dict(score=1 if i in capped else value, raw_score=value)}))
    return strict_group_credit([spec], candidates, results, hw=(128, 128), cfg=RegionConfigSpec())


def gradient(g, cfg):
    tokens = torch.zeros_like(g.masks[:, 0], requires_grad=True)
    loss, _ = spatial_policy_loss(tokens, tokens.detach(), g.masks, g.advantages,
                                  torch.zeros(len(tokens)), cfg=cfg)
    return torch.autograd.grad(loss, tokens)[0]


def test_tied_global_still_moves_local_tokens_but_warmup_does_not():
    cfg = RLConfigSpec(region_objective="spatialflow_paper")
    g = group([1, 2, 3, 4])
    assert not gradient(g, cfg).any()
    grad = gradient(g, local_only(cfg))
    assert grad[0].sum() > 0 and grad[-1].sum() < 0
    assert not grad[g.masks[:, 0] == 0].any()
    assert cfg.spatialflow_warmup_steps == 500


@pytest.mark.parametrize("scores", [(2, 2, 2, 2), (1, 3, 4)])
def test_tied_or_insufficient_group_has_no_policy_signal(scores):
    g = group(scores)
    assert not g.advantages.any() and not g.masks.any()
    assert not gradient(g, local_only(RLConfigSpec())).any()


def test_face_hand_missing_zero_is_localized_at_target_not_other_person():
    g = group([None, 2, 3, 4], "left_hand", missed=[0])
    assert g.reasons[0] == ["miss_target_zero"] and g.scores[0, 0] == 0
    assert g.masks[0, 0, 0] > 0 and g.masks[0, 0, -1] == 0
    assert g.advantages[0, 0] < 0


def test_missing_contact_evidence_is_excluded():
    g = group([4, 1, 2, 3, 4], "interaction", missed=[0])
    assert g.stats["valid_counts"] == [4]
    assert g.scores[0, 0].isnan() and not g.masks[0].any()
    assert g.advantages[0, 0] == 0


def test_positive_severe_region_is_suppressed():
    g = group([0, 1, 1, 2], capped=[3])
    assert g.stats["suppressed"][3] == [True]
    assert g.advantages[3, 0] == 0 and g.advantages[0, 0] < 0
