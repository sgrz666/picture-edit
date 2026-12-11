from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from src.pose_control.qwen21_semantic_rl.config import sha256_bytes
from src.pose_control.qwen21_semantic_rl.judge.auth import ImageAsset


def _asset(tmp_path, name, color):
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (64, 64), color).save(path)
    return ImageAsset(name, path, "synthetic_qwen_t2i", sha256_bytes(path.read_bytes()))


def test_background_recheck_uses_driver_only_for_mask_and_reuses_exact_support(tmp_path):
    from src.pose_control.qwen21_semantic_rl.segmented_review import _remeasure_background, _segment_background

    source = _asset(tmp_path, "source", "black")
    driver = _asset(tmp_path, "driver", "red")
    source_people, target_people = [{"value": "source"}], [{"value": "target"}]
    case = SimpleNamespace(source=source, target_people=target_people, hw=(64, 64))
    calls = []

    def segment(image, people):
        calls.append((image.getpixel((0, 0)), people))
        mask = np.zeros((64, 64), dtype=bool)
        mask[32, 24 if people is source_people else 40] = True
        return mask, {"status": "ok", "reason": None}

    background, evidence = _segment_background(case, source_people, driver, SimpleNamespace(segment=segment))
    prior = {"pose_oks": 0.82, "identity_cosine": 0.99, "hand_plausibility": None,
             "hand_plausibility_status": "unmeasurable", "background": None}
    old = _remeasure_background(prior, Image.new("RGB", (64, 64), "black"), background, evidence)
    changed = _remeasure_background(prior, Image.new("RGB", (64, 64), (25, 0, 0)), background, evidence)

    assert calls == [((0, 0, 0), source_people), ((255, 0, 0), target_people)]
    assert old["background"] == pytest.approx(1.0)
    assert changed["background"] < old["background"]
    assert old["background_support_sha256"] == changed["background_support_sha256"]
    assert old["background_support_sha256"] == sha256_bytes(background.support.tobytes())
    assert not background.support[32, 8] and background.support[32, 7]
    assert not background.support[32, 56] and background.support[32, 57]
    assert all(old[key] == changed[key] == prior[key] for key in prior if key != "background")
    assert prior["background"] is None


@pytest.mark.parametrize("qualified", [False, True])
def test_unqualified_or_insufficient_support_stays_unavailable(tmp_path, qualified):
    from src.pose_control.qwen21_semantic_rl.segmented_review import _remeasure_background, _segment_background

    case = SimpleNamespace(source=_asset(tmp_path, "source", "white"), target_people=[], hw=(64, 64))
    driver = _asset(tmp_path, "driver", "black")
    mask = np.ones((64, 64), dtype=bool) if qualified else None
    segmenter = SimpleNamespace(segment=lambda image, people: (
        mask, {"status": "ok" if qualified else "unavailable", "reason": None if qualified else "undercoverage"},
    ))

    background, evidence = _segment_background(case, [], driver, segmenter)
    row = _remeasure_background({"pose_oks": 0.62, "background": 1.0},
                                Image.new("RGB", (64, 64), "white"), background, evidence)

    assert background is None
    assert evidence["background_status"] == ("background_support_insufficient" if qualified
                                              else "foreground_support_missing")
    assert row["background"] is None and row["background_support_sha256"] is None
    assert row["pose_oks"] == 0.62
