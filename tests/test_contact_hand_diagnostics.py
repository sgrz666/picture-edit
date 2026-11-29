from dataclasses import replace

import pytest

from src.pose_control.contact_hand_adapter import AdapterConfig


def test_local_diagnostic_dilation_is_explicit():
    from scripts.eval.diagnose_contact_hand_adapter import local_dilation_for_variant

    assert local_dilation_for_variant("adapter-local-050") == 8
    assert local_dilation_for_variant("adapter-local-050-dilation0") == 0


def test_diagnostic_variant_subset_is_explicit():
    from scripts.eval.diagnose_contact_hand_adapter import select_variants

    names = select_variants(["native-global", "adapter-global-025"])
    assert [row[0] for row in names] == ["native-global", "adapter-global-025"]
    with pytest.raises(ValueError):
        select_variants(["unknown"])


def test_diagnostic_variant_changes_one_switch_at_a_time():
    from scripts.eval.diagnose_contact_hand_adapter import variant_config

    base = AdapterConfig(support_mode="sqrt", injection_mask_mode="independent",
                         contact_receiver_embedding=True, gate_type_bypass=True)
    assert variant_config(base, "enhanced") == base
    assert variant_config(base, "routing") == replace(base, injection_mask_mode="routing")
    assert variant_config(base, "support_v3") == replace(base, support_mode="v3")
    assert variant_config(base, "support_raw") == replace(base, support_mode="raw")
    assert variant_config(base, "no_receiver") == replace(base, contact_receiver_embedding=False)
    assert variant_config(base, "no_bypass") == replace(base, gate_type_bypass=False)


def test_scored_diagnostic_summary_keeps_detection_denominator():
    from scripts.eval.score_contact_hand_diagnostics import summarize_results

    rows = [
        {"variant": "v", "person_detected": True, "target_mae_0_255": 2.,
         "background_mae_0_255": 1., "native_response_mae_0_255": 3.,
         "hands": {"left": {"hand_detected": True, "hand_pck_010": .5, "wrist_relative": .4}}},
        {"variant": "v", "person_detected": False, "target_mae_0_255": 4.,
         "background_mae_0_255": 3., "native_response_mae_0_255": 5., "hands": {}},
    ]
    summary = summarize_results(rows)["v"]
    assert summary["cases"] == 2 and summary["person_detected"] == 1
    assert summary["eligible_hands"] == 1 and summary["hand_detected"] == 1.
    assert summary["hand_pck_010"] == .5 and summary["target_mae_0_255"] == 3.


def test_hand_score_reports_both_pck_thresholds_with_visible_denominator():
    import numpy as np
    from scripts.eval.diagnose_contact_hand_adapter import _hand_score
    from src.pose_control.qwen21_full.region_rewards import LEFT21

    target = np.full((134, 2), np.nan)
    pred = np.full((134, 2), np.nan)
    visible = np.zeros(134, dtype=bool)
    valid = np.zeros(134, dtype=bool)
    ids = np.array(LEFT21)
    target[ids, 0] = np.arange(21) * 10
    target[ids, 1] = 100
    pred[ids] = target[ids] + [12., 0.]
    visible[ids] = valid[ids] = True
    score = _hand_score(target, visible, pred, valid)["left"]
    assert score["points"] == 21 and score["matched"] == 21
    assert score["hand_pck_005"] == 0. and score["hand_pck_010"] == 1.


def test_paired_diagnostic_deltas_are_grouped_by_source():
    from scripts.eval.score_contact_hand_diagnostics import paired_source_deltas

    rows = []
    for source, base, variant in (("s1", .2, .4), ("s2", .4, .5)):
        for name, pck in (("native-global", base), ("v", variant)):
            rows.append({"case": source + name, "variant": name, "background_mae_0_255": 1.,
                         "hands": {"left": {"hand_pck_010": pck, "wrist_relative": pck}}})
    result = paired_source_deltas(rows, {row["case"]: row["case"][:2] for row in rows})["v"]
    assert result["hand_pck_010"]["mean"] == pytest.approx(.15)
    assert result["hand_pck_010"]["sources"] == 2


def test_pose_response_groups_counterfactual_targets_by_source(tmp_path):
    from PIL import Image
    from scripts.eval.score_contact_hand_diagnostics import pose_response

    paths = []
    for index, color in enumerate(("black", "white", "red")):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (8, 8), color).save(path)
        paths.append(str(path))
    rows = [
        {"variant": "v", "case": "case-a", "image": paths[0]},
        {"variant": "v", "case": "case-b", "image": paths[1]},
        {"variant": "v", "case": "case-c", "image": paths[2]},
    ]
    response = pose_response(rows, {"case-a": "source", "case-b": "source", "case-c": "other"})
    assert response["v"] == 255.


def test_counterfactual_selection_keeps_one_source_and_distinct_targets():
    from scripts.eval.diagnose_contact_hand_adapter import select_counterfactual

    def row(number, target):
        return {"id": str(number), "source_hashes": ("same",), "target_sha": target,
                "group": "actor", "interhand": {"capture": "1", "sequence": "seq",
                                                  "camera": "cam", "target_frame": number}}
    records = [row(0, "a"), row(1, "b"), row(2, "b"), row(3, "c")]
    selected = select_counterfactual(records, groups=1)
    assert len(selected) == 1
    source, targets = selected[0]
    assert source["id"] == "0"
    assert [target["id"] for target in targets] == ["1", "3"]
    assert len({target["target_sha"] for target in targets}) == 2
