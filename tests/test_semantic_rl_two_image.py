from pathlib import Path

import pytest

from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.correspondence import two_image_prompt, task_prompt
from src.pose_control.qwen21_semantic_rl.prompt_exploration.templates import SOURCE, TEMPLATE


def test_legacy_hand_description_keeps_exact_text_and_mapping():
    hand = "Left person waves. Right hand is behind the other person's wrist."
    text = two_image_prompt(SOURCE.replace("{hand_interaction_description}", hand))
    assert hand in text and "<image1>" in text and "<image2>" in text
    assert "<image3>" not in text and "<image4>" not in text and "facial reference" not in text
    assert two_image_prompt(text) == text == TEMPLATE.replace("{hand_interaction_description}", hand)
    group = dict(prompt=text, target_people=[{}, {}], person_mapping=[["p1", "p2"], ["p2", "p1"]])
    assert task_prompt(group).count("Match Person") == 2


@pytest.mark.parametrize("tag", ["<image3>", "<image4>", "<Image 5>", "<image0>"])
def test_unknown_external_reference_fails_closed(tag):
    with pytest.raises(ValueError, match="Two-image"):
        two_image_prompt("Copy " + tag)


def test_new_two_image_config_changes_signature_without_rewriting_frozen_configs():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/semantic_feedback_rl_group_reward.yaml")
    assert cfg.rl.two_image_prompt
    signature = cfg.signature()
    cfg.rl.two_image_prompt = False
    assert signature != cfg.signature() and "two_image_prompt" not in cfg.to_dict()["rl"]


def test_pair_generation_template_does_not_edit_workflow_file(monkeypatch, tmp_path):
    from scripts.data import xhs_full_v2
    path = tmp_path / "template.txt"
    path.write_text(SOURCE, encoding="utf8")
    monkeypatch.setattr(xhs_full_v2, "QWEN_TEMPLATE", path)
    assert xhs_full_v2.two_reference_template() == TEMPLATE
    assert path.read_text(encoding="utf8") == SOURCE
