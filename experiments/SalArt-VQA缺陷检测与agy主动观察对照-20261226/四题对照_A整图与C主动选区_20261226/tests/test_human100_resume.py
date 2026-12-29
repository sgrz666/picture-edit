"""Exercise prompt leakage detection without calling a model."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ac4_prompts import build_ac4_prompt


def prompt(question):
    return build_ac4_prompt(arm="A", system_prompt="Inspect.", question_prompt=question,
                            full_image_path="/ws/img_full.png")


@pytest.mark.parametrize("text", [
    "the man's right arm are distorted", "left arm appears", "barrier arm and the torso",
    "A. the left arm\nB. the edge", "B. right arm\r\nC. left arm",
])
def test_official_body_part_does_not_become_group_label(text):
    assert prompt(text).endswith("[Question]\n" + text)


@pytest.mark.parametrize("text", ["Arm A", "Arm B.", "arm c:", "ARM  A", "Arm\tB", "q1_answer", "pair_id"])
def test_group_labels_and_answer_keys_still_blocked(text):
    with pytest.raises(RuntimeError, match="Forbidden leakage"):
        prompt(text)
