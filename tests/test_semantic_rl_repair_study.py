"""No remote calls, models or paid API access."""
from pathlib import Path

import torch

from src.pose_control.qwen21_semantic_rl.config import CorrectionConfigSpec


def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] /
        "experiments/xiaohongshu-dual-single-sample-closed-loop-rollout/scripts"))


def test_repair_names_and_mask_coverage(monkeypatch):
    scripts(monkeypatch)
    from run_repair_group import CASES, multi_mask
    assert len(set(CASES)) == 8 and CASES[1] == "原始提示词重新生成"
    assert all(not name.isascii() for name in CASES)
    mask = multi_mask({"p1_body": [0, 700, 200, 999], "interaction": [460, 330, 520, 390]}, (736, 544))
    assert mask.shape == (736, 544) and set(torch.unique(mask).tolist()) == {0., 1.}
    assert mask[735, 0] == 1 and mask[264, 265] == 1 and mask[735, 543] == 0


def test_improved_prompt_still_needs_independent_checks(monkeypatch):
    scripts(monkeypatch)
    from repair_results import gate
    def variant(interaction):
        regions = {k: dict(raw_score=3, score=3) for k in ("identity","clothing","background")}
        regions["interaction"] = {"score": interaction}
        return dict(regions=regions, confidence=.9, overall=3, decision="pass",
                    unassessable=[], severe_structure=False)
    old, new = variant(0), variant(3)
    metrics = dict(pose_oks=.9, background=.8, identity_cosine=.6)
    cfg = CorrectionConfigSpec()
    assert gate(old, new, metrics, metrics, cfg)["passed"]
    assert not gate(old, new, metrics, dict(metrics,identity_cosine=None), cfg)["passed"]
    assert not gate(old, new, metrics, dict(metrics,background=.7), cfg)["passed"]
    assert not gate(old, dict(new,severe_structure=True), metrics, metrics, cfg)["passed"]
    assert not gate(old, dict(new,confidence=.5), metrics, metrics, cfg)["passed"]
    assert not gate(old, old, metrics, metrics, cfg)["passed"]
