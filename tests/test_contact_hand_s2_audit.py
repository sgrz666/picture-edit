from scripts.audit.audit_contact_hand_s2_dataset import audit_rows


def _row(index, category):
    frame = 1000 + index * 20
    return {
        "id": f"pair-{index:02d}", "split": "train", "mode": "global",
        "source_refs": [{"path": f"train/Capture1/motion/cam101/image{frame}.jpg", "sha256": f"source-{index}"}],
        "target": {"path": f"train/Capture1/motion/cam101/image{frame + 12}.jpg", "sha256": f"target-{index}"},
        "condition": {"path": f"conditions/pair-{index:02d}.pt", "sha256": f"condition-{index}"},
        "source_condition": {"path": f"conditions/pair-{index:02d}-source.pt", "sha256": f"source-condition-{index}"},
        "interhand": {
            "capture": "1", "sequence": "motion", "camera": "101",
            "source_frame": frame, "target_frame": frame + 12,
            "hand_type": "interacting" if category.startswith("interacting") else category,
            "quality": {"category": category, "motion_bin": ("small", "medium", "large")[index % 3],
                        "motion_strength": 1.5,
                        "source_rgb": {"min_hand_pixels": 600., "min_sharpness": 20.},
                        "target_rgb": {"min_hand_pixels": 600., "min_sharpness": 20.}},
        },
    }


def test_s2_row_audit_enforces_unique_pairs_quota_and_frame_contract():
    categories = ["left"] * 4 + ["right"] * 4 + ["interacting"] * 7 + ["interacting_partial"] * 5
    rows = [_row(index, category) for index, category in enumerate(categories)]
    report = audit_rows(rows, expected_rows=20)
    assert report["passed"]
    assert report["categories"] == {"left": 4, "right": 4, "interacting": 7, "interacting_partial": 5}
    assert report["motion_bins"] == {"small": 7, "medium": 7, "large": 6}


def test_s2_row_audit_rejects_duplicate_and_excluded_pairs():
    categories = ["left"] * 4 + ["right"] * 4 + ["interacting"] * 7 + ["interacting_partial"] * 5
    rows = [_row(index, category) for index, category in enumerate(categories)]
    rows[1]["id"] = rows[0]["id"]
    report = audit_rows(rows, expected_rows=20)
    assert not report["passed"] and not report["checks"]["unique_pair_ids"]
    rows = [_row(index, category) for index, category in enumerate(categories)]
    report = audit_rows(rows, expected_rows=20, excluded_pair_ids={rows[0]["id"]})
    assert not report["passed"] and report["excluded_pair_overlap"] == 1


def test_dataset_audit_can_freeze_an_official_test_split():
    categories = ["left"] * 4 + ["right"] * 4 + ["interacting"] * 7 + ["interacting_partial"] * 5
    rows = [_row(index, category) for index, category in enumerate(categories)]
    for row in rows:
        row["split"] = "test"
    report = audit_rows(rows, expected_rows=20, expected_split="test")
    assert report["passed"] and report["split"] == "test"


def test_s2_asset_audit_verifies_hashes_canvas_and_empty_b_slots(tmp_path):
    import torch
    from PIL import Image
    from scripts.audit.audit_contact_hand_s2_dataset import audit_assets
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.contact_hand_adapter.conditions import HandCondition
    from src.pose_control.contact_hand_adapter.runtime import condition_record
    from src.pose_edit.common import sha256_file

    canvas = CanvasSpec((32, 32), (32, 32), (32, 32))
    joints = torch.zeros(4, 21, 3)
    joints[0, :, 0] = torch.arange(21) % 5 + 4
    joints[0, :, 1] = torch.arange(21) // 5 + 4
    joints[0, :, 2] = 1.
    visible = torch.zeros(4, 21, dtype=torch.bool)
    visible[0] = True
    hands = torch.tensor([True, False, False, False])
    condition = HandCondition(canvas, ("InterHand2.6M:1", None), joints, visible, hand_present=hands)
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    geometry = tmp_path / "geometry.pt"
    source_geometry = tmp_path / "source-geometry.pt"
    Image.new("RGB", (32, 32), "red").save(source)
    Image.new("RGB", (32, 32), "blue").save(target)
    torch.save(condition_record(condition), geometry)
    torch.save(condition_record(condition), source_geometry)
    row = {
        "id": "pair", "source_refs": [{"path": "source.png", "sha256": sha256_file(source)}],
        "target": {"path": "target.png", "sha256": sha256_file(target)},
        "condition": {"path": "geometry.pt", "sha256": sha256_file(geometry)},
        "source_condition": {"path": "source-geometry.pt", "sha256": sha256_file(source_geometry)},
    }
    report = audit_assets([row], tmp_path / "manifest.jsonl")
    assert report["passed"] and report["counts"]["rows_verified"] == 1
    assert report["counts"]["b_slot_rows"] == 0


def test_s2_row_audit_rejects_cross_view_or_identical_rgb_pairs():
    categories = ["left"] * 4 + ["right"] * 4 + ["interacting"] * 7 + ["interacting_partial"] * 5
    rows = [_row(index, category) for index, category in enumerate(categories)]
    rows[0]["target"]["path"] = "train/Capture1/motion/cam102/image1012.jpg"
    rows[1]["target"]["sha256"] = rows[1]["source_refs"][0]["sha256"]
    report = audit_rows(rows, expected_rows=20)
    assert not report["checks"]["same_view_sequence"]
    assert not report["checks"]["distinct_source_target_sha"]
