import json

import torch
from PIL import Image, ImageDraw

from src.pose_control.contact_hand_adapter.runtime import condition_record
from src.pose_control.contact_hand_adapter.training import load_manifest, load_training_pair
from src.pose_edit.common import sha256_file
from tests.test_contact_hand_adapter import condition


def _asset(path, root):
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def test_local_builder_emits_union_rois_and_matching_canvas_labels(tmp_path):
    from scripts.data.build_contact_hand_local_samples import build_local_manifest

    target_condition = condition()
    source_condition = condition()
    source_condition.support[1] = source_condition.support[1].roll(20, dims=1)
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    source_image = Image.new("RGB", (96, 64), "red")
    ImageDraw.Draw(source_image).rectangle((20, 10, 60, 40), fill="white")
    source_image.save(source)
    Image.new("RGB", (96, 64), "blue").save(target)
    geometry = tmp_path / "geometry.pt"
    source_geometry = tmp_path / "source-geometry.pt"
    torch.save(condition_record(target_condition), geometry)
    torch.save(condition_record(source_condition), source_geometry)
    row = {
        "id": "pair", "group": "actor", "split": "train", "mode": "global",
        "prompt": "Edit the hands.", "source_refs": [_asset(source, tmp_path)],
        "target": _asset(target, tmp_path), "condition": _asset(geometry, tmp_path),
        "source_condition": _asset(source_geometry, tmp_path),
    }
    manifest = tmp_path / "global.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "mixed"
    summary = build_local_manifest(manifest, out, local_size=128, dilation=0, seed=7)

    assert summary["global"] == 1
    assert summary["local"] == {"source": 1, "synthetic": 1}
    assert summary["coarse_rows"] == 0
    records = load_manifest(out / "manifest.jsonl")
    assert len(records) == 3
    local = [record for record in records if record["mode"] == "local"]
    assert {record["context_kind"] for record in local} == {"source", "synthetic"}
    pairs = {}
    for record in local:
        pair = load_training_pair(record, local_size=128)
        assert pair.target.size == (128, 128)
        region = torch.load(record["regions"], weights_only=True)
        assert region["canvas_sha"] == pair.condition.canvas.fingerprint()
        assert set(pair.condition.present_hands().nonzero().flatten().tolist()) == {1, 3}
        pairs[record["context_kind"]] = pair
    assert pairs["source"].references[-1].tobytes() != pairs["synthetic"].references[-1].tobytes()
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert audit["coarse_rows"] == 0
    assert audit["canvas_sha_verified"] == 2
