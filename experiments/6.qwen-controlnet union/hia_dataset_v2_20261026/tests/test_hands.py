from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from v2_hands import expected_hand_box, dwpose_hand_box, raw_hand_mapping, match_hands, _out_of_frame_evidence


def skeleton():
    xy = np.zeros((134, 2), float)
    scores = np.ones(134)
    xy[3], xy[4] = (80, 100), (80, 160)
    xy[6], xy[7] = (220, 100), (220, 160)
    xy[92], xy[113] = xy[7], xy[4]
    return xy, scores


def test_expected_hand_crop_contains_wrist_and_forward_hand():
    xy, sc = skeleton()
    box = expected_hand_box(xy, sc, 4, (300, 300))
    assert box[0] <= 80 < box[2]
    assert box[1] <= 160 < 190 < box[3]


def test_uncertain_arm_does_not_invent_crop():
    xy, sc = skeleton()
    sc[4] = .1
    assert expected_hand_box(xy, sc, 4, (300, 300)) is None


def test_raw_blocks_match_body_wrist_not_screen_side():
    xy, sc = skeleton()
    assert raw_hand_mapping(xy, sc) == {'hand_a': [113, 134], 'hand_b': [92, 113]}


def test_one_detected_hand_cannot_supervise_both_sides():
    xy, sc = skeleton()
    hand = {'landmarks21': [[80, 160 + i] for i in range(21)]}
    assigned = match_hands([hand], xy, sc)
    assert assigned['hand_a'] is not None
    assert assigned['hand_b'] is None


def test_dwpose_hand_box_Recovers_bent_wrist_crop():
    xy, sc = skeleton()
    for i in range(21):
        xy[113 + i] = (110 + (i % 5) * 4, 140 + (i // 5) * 5)
    box = dwpose_hand_box(xy, sc, (113, 134), (300, 300))
    assert box is not None
    assert box[0] <= 110 and box[2] >= 126
    assert box[1] <= 140 and box[3] >= 160


def test_half_body_out_of_frame_evidence_identifies_missing_lower_body_hand():
    xy, sc = skeleton()
    sc[[9, 10, 12, 13]] = .05
    sc[4] = .15
    sc[113:134] = .1
    ev = _out_of_frame_evidence(xy, sc, 4, (113, 134), (300, 300))
    assert ev is not None
    assert ev["method"] == "half_body_wrist_below_frame_v2"

