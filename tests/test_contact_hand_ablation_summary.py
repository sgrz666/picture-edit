from copy import deepcopy

from scripts.eval.summarize_contact_hand_ablations import summarize_arms


def _arm(name, mode="global"):
    rows = []
    for seed in (42, 43, 44):
        rows.append({
            "id": "pair", "seed": seed, "steps": 40, "mode": mode,
            "base_manifest_sha256": "manifest", "base_sha256": "base",
            "adapter_strength": 0 if name == "E0" else .25,
            "hand_prior": None if name in ("E0", "E1") else {"sha256": "prior"},
            "png_sha256": {"source": "source", "target": "target", "baseline": "native-" + mode,
                           "lora": name, "background": "background", "edit_mask": "mask"},
        })
    pose = {"eligible_hands": 2, "hand_detected": .8, "hand_pck_010": .4, "wrist_relative": .2,
            "target_mae_0_255": 4., "source_background_mae_0_255": .1,
            "ssim_target": .9, "lpips_target": .1}
    validation = {"variants": {"baseline": pose, "lora": {**pose, "hand_pck_010": .45,
                                                          "target_mae_0_255": 3.8}}}
    pose_3d = {"eligible_hands": 2, "hand_detection_rate": .8, "nmpjpe_miss_inclusive": .3,
               "common_detected": {"hands": 2, "relative_delta": -.01}}
    wilor = {"variants": {"baseline": pose_3d, "lora": {**pose_3d, "nmpjpe_miss_inclusive": .28}}}
    return {"receipts": rows, "sdpose": {"summary": {"baseline": pose, "lora": {**pose, "hand_pck_010": .45}}},
            "validation": validation, "wilor": wilor}


def test_ablation_summary_requires_matched_global_inputs_and_reports_each_arm():
    arms = {name: _arm(name) for name in ("E0", "E1", "E2", "E3", "E4", "E2-standard", "E3-standard")}
    arms["E5"] = _arm("E5", "global-local")
    report = summarize_arms(arms)
    assert report["passed"]
    assert report["global_comparison"]["cases"] == 3
    assert report["metrics"]["E1"]["pck_010_delta"] > 0
    assert report["metrics"]["E5"]["mode"] == "global-local"
    assert report["not_tested"]["E6"]


def test_ablation_summary_rejects_changed_source_or_native_baseline():
    arms = {name: _arm(name) for name in ("E0", "E1")}
    arms["E1"]["receipts"][0]["png_sha256"]["baseline"] = "other-native"
    report = summarize_arms(arms)
    assert not report["passed"]
    assert not report["global_comparison"]["checks"]["identical_native_inputs_and_baseline"]
