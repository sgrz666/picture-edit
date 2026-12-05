import numpy as np
import torch
from PIL import Image

from scripts.eval.score_contact_hand_validation import _tensor, seam_metrics, summarize_validation


def test_lpips_tensor_accepts_pil_and_normalizes_to_minus_one_to_one():
    tensor = _tensor(Image.new("RGB", (8, 8), "white"), torch.device("cpu"))
    assert tensor.shape == (1, 3, 512, 512)
    assert torch.all(tensor == 1)


def test_image_metrics_name_target_background_separately(monkeypatch):
    import scripts.eval.score_contact_hand_validation as scoring

    monkeypatch.setattr(scoring, "_lpips", lambda model, reference, output, device: .1)
    target = Image.new("RGB", (16, 16), "white")
    output = Image.new("RGB", (16, 16), "black")
    background = np.ones((16, 16), dtype=bool)
    result = scoring._image_metrics(target, output, background, None, torch.device("cpu"))
    assert result["target_background_mae_0_255"] == 255.
    assert "background_mae_0_255" not in result
    assert result["target_background_lpips"] == .1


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
