from pathlib import Path

import pytest

from src.pose_control.qwen21_semantic_rl.config import load_config
from src.pose_control.qwen21_semantic_rl.correspondence import (
    HAND_SLOT, REPLACE_POSE_V1, dual_rl_prompt, two_image_prompt, task_prompt,
)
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
    assert xhs_full_v2.two_reference_template() == REPLACE_POSE_V1
    assert path.read_text(encoding="utf8") == SOURCE


@pytest.mark.parametrize("template", [SOURCE, TEMPLATE, REPLACE_POSE_V1])
def test_q4_hand_slot_survives_wrapper_change(template):
    hand = "The left person's palm faces up.  Their right hand is partially hidden."
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/semantic_feedback_rl_group_reward.yaml")
    text = dual_rl_prompt(template.replace(HAND_SLOT, hand).strip(), cfg.rl.dual_prompt_version)
    assert text == REPLACE_POSE_V1.replace(HAND_SLOT, hand)
    assert text.count(hand) == 1 and text.count("<image2>") == 1
    assert "each appearing once" in text and "Reconstruct the background" in text
    assert dual_rl_prompt(text, cfg.rl.dual_prompt_version) == text


def test_prompt_migration_preserves_custom_and_rejects_missing_slot():
    assert dual_rl_prompt("Custom two-person instruction.", "replace_pose_v1") == "Custom two-person instruction."
    with pytest.raises(ValueError):
        dual_rl_prompt(SOURCE, "replace_pose_v1")
    with pytest.raises(ValueError):
        dual_rl_prompt(SOURCE + " Extra task.", "replace_pose_v1")
