import numpy as np

from scripts.eval.score_contact_hand_validation import seam_metrics, summarize_validation


def test_seam_metrics_use_ring_outside_edit_mask():
    baseline = np.zeros((32, 32, 3), dtype=np.float32)
    adapted = baseline.copy()
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    adapted[:] = 10
    result = seam_metrics(baseline, adapted, mask, width=2)
    assert result["seam_pixels"] > 0
    assert result["seam_mae_0_255"] == 10
    assert result["edit_mae_0_255"] == 10


def test_validation_summary_keeps_missing_detection_in_denominator():
    rows = [
        {"arm": "baseline", "person_detected": True, "category": "left",
         "hands": {"left": {"hand_detected": True, "hand_pck_005": .5, "hand_pck_010": .8, "wrist_relative": .4}},
         "ssim_target": .7, "lpips_target": .2},
        {"arm": "baseline", "person_detected": False, "category": "left", "hands": {},
         "ssim_target": .5, "lpips_target": .3},
    ]
    summary = summarize_validation(rows)["baseline"]
    assert summary["cases"] == 2 and summary["person_detected"] == 1
    assert summary["eligible_hands"] == 1 and summary["hand_detected"] == 1
    assert summary["hand_pck_005"] == .5
    assert summary["groups"]["left"]["cases"] == 2
