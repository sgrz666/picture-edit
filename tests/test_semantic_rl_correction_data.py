import json

from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import sha256_bytes, sha256_json


def _ref(path):
    return {"path": str(path), "sha256": sha256_bytes(path.read_bytes())}


def _row(tmp_path):
    row = {
        "schema": "semantic_correction_v1", "case_id": "dual-002-candidate-001", "arm": "A5",
        "original_prompt": "Follow the pose guide.", "correction_prompt": "Separate the near fingertips.",
        "target_region_id": "p1:left_hand", "target_hw": [32, 64],
        "rubric_sha256": "a" * 64, "teacher_policy_version": "locked-policy",
        "teacher_checkpoint_sha256": "b" * 64, "sampler": {"seed": 42, "steps": 20},
        "critique_before": {"regions": [{"region_id": "p1:left_hand", "score": 1}]},
        "critique_after": {"regions": [{"region_id": "p1:left_hand", "score": 3}]}, "gate": {"passed": True},
    }
    for role, size, fill in (("source", (96, 32), "teal"), ("pose", (64, 32), "black"),
                             ("failed", (64, 32), "gray"), ("corrected", (64, 32), "blue")):
        path = tmp_path / f"{role}.png"
        Image.new("RGB", size, fill).save(path)
        row[role] = _ref(path)
    path = tmp_path / "mask.pt"
    torch.save(torch.tensor([0., 0.25, 1., 0., 0., 0., 0., 0.]), path)
    row["error_mask"] = _ref(path)
    return row


@pytest.mark.parametrize("mapped", [False, True])
def test_correction_dataset_round_trip_is_immutable(tmp_path, mapped):
    from src.pose_control.qwen21_semantic_rl.correction_data import load_correction_data, write_correction_data

    row = _row(tmp_path)
    if mapped:
        path = tmp_path / "named-masks.pt"
        torch.save({"error_mask": torch.ones(8, dtype=torch.bool),
                    "region_masks": {"p1:left_hand": torch.ones(8), "p1:right_hand": torch.zeros(8)}}, path)
        row["error_mask"] = _ref(path)
    output = tmp_path / "corrections.jsonl"

    marker = write_correction_data(output, [row])

    assert marker == json.loads((tmp_path / "corrections.jsonl.commit.json").read_bytes())
    assert marker["rows"] == 1 and marker["sha256"] == sha256_bytes(output.read_bytes())
    assert marker["commit_sha256"] == sha256_json({k: v for k, v in marker.items() if k != "commit_sha256"})
    assert load_correction_data(output) == [row]
    with pytest.raises(FileExistsError):
        write_correction_data(output, [row])


def test_corrected_image_sha_mismatch_fails_on_read(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction_data import load_correction_data, write_correction_data

    row = _row(tmp_path)
    output = tmp_path / "corrections.jsonl"
    write_correction_data(output, [row])
    Image.new("RGB", (64, 32), "red").save(row["corrected"]["path"])

    with pytest.raises(ValueError, match="corrected.*SHA256"):
        load_correction_data(output)


@pytest.mark.parametrize("value", [torch.ones(7), torch.zeros(8), torch.full((8,), float("nan")),
                                    {"error_mask": torch.ones(8), "region_masks": {"p1:left_hand": torch.ones(1, 8)}}])
def test_rejects_invalid_masks_even_when_sha_is_valid(tmp_path, value):
    from src.pose_control.qwen21_semantic_rl.correction_data import write_correction_data

    row = _row(tmp_path)
    invalid = tmp_path / "invalid-mask.pt"
    torch.save(value, invalid)
    row["error_mask"] = _ref(invalid)
    output = tmp_path / "corrections.jsonl"

    with pytest.raises(ValueError, match="mask"):
        write_correction_data(output, [row])
    assert not output.exists()


@pytest.mark.parametrize("override, match", [
    ({"gate": {"passed": False}}, "gate"), ({"gate": {"passed": 1}}, "gate"), ({"arm": "A9"}, "arm"),
    ({"case_id": "../../ablation"}, "case_id"), ({"teacher_checkpoint_sha256": "missing"}, "SHA256"),
    ({"sampler": {"scale": float("inf")}}, "finite"), ({"correction_prompt": "sk-fake-test-only123"}, "key"),
])
def test_rejects_invalid_gate_metadata_or_unbound_teacher(tmp_path, override, match):
    from src.pose_control.qwen21_semantic_rl.correction_data import write_correction_data

    output = tmp_path / "corrections.jsonl"
    with pytest.raises(ValueError, match=match):
        write_correction_data(output, [{**_row(tmp_path), **override}])
    assert not output.exists()


def test_exact_teacher_canvas_and_empty_dataset_rules(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction_data import load_correction_data, write_correction_data

    row = _row(tmp_path)
    rgba = tmp_path / "rgba.png"
    Image.new("RGBA", (64, 32)).save(rgba)
    row["corrected"] = _ref(rgba)
    output = tmp_path / "corrections.jsonl"
    with pytest.raises(ValueError, match="corrected.*RGB"):
        write_correction_data(output, [row])

    assert write_correction_data(output, [])["rows"] == 0
    with pytest.raises(ValueError, match="empty"):
        load_correction_data(output)
