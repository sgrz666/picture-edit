from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw


def _person(left):
    xy = [[0.0, 0.0] for _ in range(134)]
    scores = [0.0] * 134
    for i, point in {0: [left + 14, 22], 2: [left + 8, 44], 5: [left + 23, 44],
                     3: [left + 5, 53], 6: [left + 27, 53], 4: [left + 4, 61], 7: [left + 29, 62]}.items():
        xy[i], scores[i] = point, 0.9
    return {"points": xy, "scores": scores, "box_xyxy": [left, 12, left + 32, 100]}


def test_source_background_excludes_source_and_target_people():
    from src.pose_control.qwen21_semantic_rl.rewards import build_reward_target, score_global_rewards

    source = Image.new("RGB", (160, 128), (190, 190, 190))
    source_people = [_person(30)]
    target_people = [_person(90)]
    face = np.array([1.0, 0.0], dtype=np.float32)
    bank = SimpleNamespace(
        pose=SimpleNamespace(detect=lambda _: {"people": source_people}),
        _faces=lambda _image, boxes: tuple(face for _ in boxes),
    )
    target = build_reward_target(source, target_people, bank, hw=(128, 160))
    assert not target.background.support[50, 44] and not target.background.support[50, 104]
    assert target.background.support[0, 0]
    candidate = source.copy()
    painter = ImageDraw.Draw(candidate)
    painter.rectangle((30, 12, 62, 100), fill="red")
    painter.rectangle((90, 12, 122, 100), fill="blue")
    scores, details = score_global_rewards(candidate, target_people, target, bank, judge_data=None)
    assert scores["background"] == 1 and scores["pose"] == 1 and scores["identity"] == 1
    assert details["background_reference"] == "source_a"


def test_missed_candidate_is_zero_for_bound_reference_but_invalid_judge_is_missing():
    from src.pose_control.qwen21_semantic_rl.rewards import build_reward_target, score_global_rewards

    source = Image.new("RGB", (128, 128))
    people = [_person(30)]
    bank = SimpleNamespace(
        pose=SimpleNamespace(detect=lambda _: {"people": people}),
        _faces=lambda _image, boxes: tuple(np.array([1.0]) for _ in boxes),
    )
    target = build_reward_target(source, people, bank, hw=(128, 128))
    rewards, _ = score_global_rewards(source, [], target, bank, judge_data=None)
    assert rewards["pose"] == rewards["identity"] == 0.0
    assert rewards["overall"] is None


def test_structured_judge_dimensions_remain_independent():
    from src.pose_control.qwen21_semantic_rl.rewards import judge_reward_dimensions

    values = judge_reward_dimensions({
        "overall": 4,
        "preservation": {"identity": 3, "pose": 2, "clothing": None, "background": 4},
        "regions": [
            {"body_part": "left_hand", "evaluable": True, "confidence": 0.8, "score": 2, "score_value": 2.5},
            {"body_part": "right_hand", "evaluable": False, "confidence": 1, "score": None},
            {"body_part": "face", "evaluable": True, "confidence": 0.1, "score": 4},
        ],
    })
    assert values["overall"] == 1 and values["judge_hand"] == 0.625
    assert values["judge_face"] is None and values["preserve_clothing"] is None
    assert values["preserve_pose"] == 0.5 and values["preserve_identity"] == 0.75
