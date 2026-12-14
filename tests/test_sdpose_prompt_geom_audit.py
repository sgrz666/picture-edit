"""Unit tests for SDPose 134-slot prompt geometric consistency auditor (v2.2)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "audit"))

import sdpose_prompt_geom_audit as geom


def _make_person(
    cx: float,
    sh_y: float = 300.0,
    hip_y: float = 450.0,
    r_wrist: tuple[float, float] = (0.0, 0.0),
    l_wrist: tuple[float, float] = (0.0, 0.0),
    r_knee: tuple[float, float] | None = None,
    l_knee: tuple[float, float] | None = None,
    r_wrist_score: float = 0.9,
    l_wrist_score: float = 0.9,
    sdpose_key: str = "p0",
) -> dict:
    pts = [[0.0, 0.0] for _ in range(134)]
    sc = [0.0 for _ in range(134)]

    def set_pt(idx: int, x: float, y: float, s: float = 0.95):
        pts[idx] = [x, y]
        sc[idx] = s

    set_pt(geom.IDX_NOSE, cx, sh_y - 60.0)
    set_pt(geom.IDX_NECK, cx, sh_y)
    set_pt(geom.IDX_R_SHOULDER, cx - 40.0, sh_y)
    set_pt(geom.IDX_L_SHOULDER, cx + 40.0, sh_y)
    set_pt(geom.IDX_R_HIP, cx - 30.0, hip_y)
    set_pt(geom.IDX_L_HIP, cx + 30.0, hip_y)
    rk = r_knee or (cx - 30.0, hip_y + 130.0)
    lk = l_knee or (cx + 30.0, hip_y + 130.0)
    set_pt(geom.IDX_R_KNEE, rk[0], rk[1])
    set_pt(geom.IDX_L_KNEE, lk[0], lk[1])
    set_pt(geom.IDX_R_ANKLE, rk[0], rk[1] + 120.0)
    set_pt(geom.IDX_L_ANKLE, lk[0], lk[1] + 120.0)
    set_pt(geom.IDX_R_WRIST, r_wrist[0], r_wrist[1], r_wrist_score)
    set_pt(geom.IDX_L_WRIST, l_wrist[0], l_wrist[1], l_wrist_score)
    for i in range(92, 113):
        set_pt(i, l_wrist[0], l_wrist[1], l_wrist_score)
    for i in range(113, 134):
        set_pt(i, r_wrist[0], r_wrist[1], r_wrist_score)

    return {
        "sdpose_key": sdpose_key,
        "bbox_xyxy": [cx - 80.0, sh_y - 100.0, cx + 80.0, hip_y + 260.0],
        "points134": pts,
        "scores134": sc,
    }


def test_pair1344_lifted_thigh_conflict_detected_and_fixed_passes():
    # Reproduces Pair 1344 geometry: L.right raised high, L.left + R.right + R.left clustered in center,
    # R.left leg lifted horizontally to the right.
    pL = _make_person(cx=280.0, sh_y=495.0, hip_y=642.0, r_wrist=(177.0, 384.0), l_wrist=(354.0, 642.0), sdpose_key="p0")
    pR = _make_person(
        cx=400.0, sh_y=526.0, hip_y=638.0,
        r_wrist=(352.0, 645.0), l_wrist=(367.0, 648.0),
        r_knee=(423.0, 755.0), l_knee=(528.0, 636.0),
        sdpose_key="p1",
    )
    facts = geom.extract_pose_facts({"width": 720, "height": 960, "people": {"p0": pL, "p1": pR}})
    assert facts is not None
    assert facts["people"]["R"]["lifted_thigh_side"] == "left"

    bad_prompt = (
        "The person on the left raises their right arm high in a waving gesture, while their left hand is held "
        "by the person on the right at waist height between the two; the person on the right wraps their right hand "
        "around the left person's left hand, and rests their left hand on their own raised thigh near the hip."
    )
    res_bad = geom.check_prompt_geometry(bad_prompt, facts)
    assert res_bad["status"] == "CONFLICT_HIGH"
    assert any(c["code"] == "hallucinated_lifted_thigh_contact" and c["person"] == "R" and c["hand"] == "left" for c in res_bad["conflicts"])

    good_prompt = (
        "The person on the left raises their right arm high in a waving gesture, while their left hand is held "
        "by the person on the right at waist height between the two; the person on the right brings both hands together "
        "at waist height between the two torsos, wrapping their right hand around the left person's left hand while "
        "their left hand gathers closely beside the clasped hands."
    )
    res_good = geom.check_prompt_geometry(good_prompt, facts)
    assert res_good["status"] == "PASS"


def test_lr_hand_swap_raised_vs_low():
    # R.right is raised high above head, R.left hangs low at hip; prompt swaps them.
    pL = _make_person(cx=220.0, r_wrist=(170.0, 460.0), l_wrist=(270.0, 460.0), sdpose_key="p0")
    pR = _make_person(cx=500.0, r_wrist=(470.0, 180.0), l_wrist=(540.0, 470.0), sdpose_key="p1")
    facts = geom.extract_pose_facts({"width": 720, "height": 960, "people": {"p0": pL, "p1": pR}})
    assert facts is not None

    swapped = (
        "The person on the right raises their left arm high above the head in a wave, "
        "while their right hand hangs relaxed at their side."
    )
    res = geom.check_prompt_geometry(swapped, facts)
    codes = {c["code"] for c in res["conflicts"]}
    assert "lr_hand_swap_raised_high" in codes
    assert "lr_hand_swap_low_side" in codes


def test_no_false_positives_on_hyphenated_objects_and_thumb_side():
    pL = _make_person(cx=200.0, r_wrist=(180.0, 220.0), l_wrist=(230.0, 360.0), sdpose_key="p0")
    pR = _make_person(cx=540.0, r_wrist=(500.0, 350.0), l_wrist=(560.0, 360.0), sdpose_key="p1")
    facts = geom.extract_pose_facts({"width": 720, "height": 960, "people": {"p0": pL, "p1": pR}})
    assert facts is not None

    prompt = (
        "The person on the left raises their right hand beside their head gripping a wooden spoon by its handle "
        "with fingers curled around it and thumb resting along the side of the handle; "
        "the right person's cup-holding hands sit in front of their chest with papers held by the right person."
    )
    res = geom.check_prompt_geometry(prompt, facts)
    assert res["status"] == "PASS", res


def test_p0_p1_sorted_left_to_right():
    # p0 is actually on the RIGHT (cx=520), p1 is on the LEFT (cx=200)
    p0 = _make_person(cx=520.0, r_wrist=(490.0, 460.0), l_wrist=(550.0, 460.0), sdpose_key="p0")
    p1 = _make_person(cx=200.0, r_wrist=(170.0, 170.0), l_wrist=(230.0, 460.0), sdpose_key="p1")
    facts = geom.extract_pose_facts({"width": 720, "height": 960, "people": {"p0": p0, "p1": p1}})
    assert facts is not None
    assert facts["people"]["L"]["sdpose_key"] == "p1"
    assert facts["people"]["R"]["sdpose_key"] == "p0"
