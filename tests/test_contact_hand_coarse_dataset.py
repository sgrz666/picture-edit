import json

import pytest
import torch
from PIL import Image

from src.pose_control.contact_hand_adapter.geometry import pixel_geometry
from src.pose_control.contact_hand_adapter.runtime import condition_record, load_condition, make_local_plan
from src.pose_edit.common import sha256_file
from tests.test_contact_hand_adapter import condition


def _asset(path, root):
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def test_coarse_builder_exposes_selected_adapter_strength(capsys):
    from scripts.data.build_contact_hand_coarse_samples import main

    with pytest.raises(SystemExit, match="0"):
        main(["--help"])
    assert "--adapter-strength" in capsys.readouterr().out


def test_coarse_local_row_binds_generated_context_and_final_canvas(tmp_path):
    from scripts.data.build_contact_hand_coarse_samples import build_coarse_local_row

    target_condition = condition()
    source_condition = condition()
    source_condition.support[1] = source_condition.support[1].roll(20, dims=1)
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    geometry = tmp_path / "geometry.pt"
    source_geometry = tmp_path / "source-geometry.pt"
    coarse = tmp_path / "coarse.png"
    Image.new("RGB", (96, 64), "red").save(source)
    Image.new("RGB", (96, 64), "blue").save(target)
    Image.new("RGB", (96, 64), "green").save(coarse)
    torch.save(condition_record(target_condition), geometry)
    torch.save(condition_record(source_condition), source_geometry)
    row = {
        "id": "pair", "group": "actor", "split": "train", "mode": "global", "prompt": "Edit hands.",
        "source_refs": [_asset(source, tmp_path)], "target": _asset(target, tmp_path),
        "condition": _asset(geometry, tmp_path), "source_condition": _asset(source_geometry, tmp_path),
    }
    _, source_support = pixel_geometry(source_condition)
    out = tmp_path / "mixed"
    out.mkdir()
    local = build_coarse_local_row(row, tmp_path, target_condition, source_support, coarse, out,
                                   local_size=128, dilation=0)
    assert local["id"] == "pair-local-coarse"
    assert local["mode"] == "local" and local["context_kind"] == "coarse"
    assert local["context"]["sha256"] == sha256_file(coarse)
    support = torch.load(out / local["current_support"]["path"], weights_only=True)
    assert support["canvas_sha"] == target_condition.canvas.fingerprint()
    plan = make_local_plan(target_condition, size=128, current_support=support["support"], dilation=0)
    region = torch.load(out / local["regions"]["path"], weights_only=True)
    assert region["canvas_sha"] == plan.condition.canvas.fingerprint()
    assert region["wrists"].any() and not (region["wrists"].bool() & region["hands"].bool()).any()
    assert local["wrist_token_area"] > 0
