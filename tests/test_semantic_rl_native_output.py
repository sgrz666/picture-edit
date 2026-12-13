"""Native-resolution content is distinct from the tensor canvas and from the pose driver."""

from types import SimpleNamespace

import pytest
from PIL import Image
import torch

from src.data.canvas_contract import native_pad
from src.pose_control.qwen21_semantic_rl.catalog import (
    build_catalog,
    load_frame,
    load_target_canvas,
    plan_target_canvas,
    prepare_rollout_inputs,
)
from src.pose_control.qwen21_semantic_rl.config import SemanticRLConfig, sha256_bytes
from src.pose_control.qwen21_semantic_rl.output_image import rollout_canvas_asset, save_generated
from src.pose_control.qwen21_semantic_rl.sampler import Rollout, save_rollout


@pytest.mark.parametrize("hw", [(960, 720), (721, 1281), (1080, 1920), (1440, 1080), (480, 360), (512, 512)])
def test_output_matches_source_even_with_padding(tmp_path, hw):
    spec = plan_target_canvas(hw, hw)
    assert spec.resized_hw == hw and spec == native_pad(hw)
    image = Image.new("RGB", spec.canvas_hw[::-1], "black")
    image.paste("blue", spec.valid_rect)
    image.putpixel((hw[1] - 1, hw[0] - 1), (255, 0, 11))
    path = tmp_path / "result.png"
    result = save_generated(path, image, spec)
    assert result["image"]["sha256"] == sha256_bytes(path.read_bytes())
    with Image.open(path) as final:
        assert final.size == hw[::-1] and final.tobytes() == image.crop(spec.valid_rect).tobytes()
    assert ("canvas_image" in result) == (spec.canvas_hw != hw)
    with pytest.raises(FileExistsError):
        save_generated(path, image, spec)


def test_budget_is_explicit_and_driver_resolution_does_not_choose_output_size():
    from scripts.train.train_semantic_feedback_rl import build_parser

    args = ["build-real-catalog", "--output", "out", "--selection", "sel", "--sdpose-python", "py"]
    assert build_parser().parse_args(args).max_tokens is None
    assert build_parser().parse_args(args + ["--max-tokens", "1600"]).max_tokens == 1600
    assert plan_target_canvas((960, 720), (960, 720)).token_count == 2760
    assert plan_target_canvas((960, 720), (960, 720), max_tokens=1600).resized_hw == (726, 544)
    for driver in [(480, 360), (1920, 1440)]:
        spec = plan_target_canvas((960, 720), driver)
        assert spec.original_hw == driver and spec.resized_hw == (960, 720)
    with pytest.raises(ValueError, match="aspect"):
        plan_target_canvas((960, 720), (720, 960))
    with pytest.raises(ValueError, match="budget"):
        plan_target_canvas((960, 720), (960, 720), max_tokens=-1)


def test_unpad_uses_both_offsets_and_rejects_a_wrong_canvas(tmp_path):
    spec = native_pad((65, 71), center=True)
    im = Image.new("RGB", spec.canvas_hw[::-1], "red")
    im.paste("blue", spec.valid_rect)
    save_generated(tmp_path / "odd.png", im, spec)
    with Image.open(tmp_path / "odd.png") as final:
        assert final.getcolors() == [(65 * 71, (0, 0, 255))]
    with pytest.raises(ValueError, match="bound output canvas"):
        save_generated(tmp_path / "bad.png", final, spec)


def test_raw_rollout_preserves_content_and_records_both_hashes(tmp_path):
    source, pose = tmp_path / "input.png", tmp_path / "pose.png"
    for path in (source, pose):
        Image.new("RGB", (75, 91), "green").save(path)
    refs, spec = prepare_rollout_inputs(source, pose, tmp_path / "run")
    for path in refs.values():
        with Image.open(path) as im:
            assert im.size == (96, 96) and spec.unpad(im).getcolors() == [(75 * 91, (0, 128, 0))]
    condition = SimpleNamespace(
        target_hw=spec.canvas_hw,
        target_token_hw=spec.token_hw,
        reference_latents=torch.zeros(1),
        condition_sha256="x",
        record=lambda: {},
    )
    sample = Rollout(42, "a" * 64, torch.zeros(1), (), (), "x", "p", 0.7, {})
    saved = save_rollout(tmp_path / "saved", Image.new("RGB", (96, 96)), sample, condition, target_canvas=spec)
    for record, size in [(saved["image"], (75, 91)), (rollout_canvas_asset(saved), (96, 96))]:
        path = tmp_path / "saved" / record["path"]
        assert record["sha256"] == sha256_bytes(path.read_bytes())
        with Image.open(path) as im:
            assert im.size == size
    saved["canvas_image"]["path"] = "../other.png"
    with pytest.raises(ValueError, match="path"):
        rollout_canvas_asset(saved)
    with pytest.raises(ValueError, match="both"):
        prepare_rollout_inputs(source, pose, tmp_path / "partial", width=128)


def test_real_catalog_keeps_source_pixels_and_reloads_without_treating_pad_as_content(tmp_path):
    from src.pose_control.qwen21_semantic_rl.single_sample import _copy_catalog

    def frame(name, size):
        path = tmp_path / name
        Image.new("RGB", size, "navy").save(path)
        return load_frame(path, sha256_bytes(path.read_bytes()), path.stem)

    def detect(image):
        people = []
        for x in (25, 360):
            pts = [[x + i % 80, 100 + 2 * i] for i in range(134)]
            people.append(dict(points=pts, scores=[0.9] * 134, box_xyxy=[x, 80, x + 200, 850]))
        return dict(people=people, raw_detections=2)

    cfg = SemanticRLConfig()
    root = tmp_path / "pair"
    doc = build_catalog(
        root,
        cfg=cfg,
        base_sha=cfg.base_manifest_sha256,
        group_id="dual",
        prompt="Follow the guide",
        upload_class="fixture",
        source=frame("a.png", (720, 960)),
        target=frame("b.png", (360, 480)),
        worker=SimpleNamespace(detect=detect, identity={}),
    )
    assert doc["hw"] == [960, 736] and doc["canvas"]["output_hw"] == [960, 720]
    assert doc["canvas"]["output_policy"] == "source_native"
    _copy_catalog(root, tmp_path / "copy")
    refs, spec = prepare_rollout_inputs(root / "source.png", root / "pose.png", tmp_path / "out")
    assert spec.resized_hw == (960, 720) and refs["pose"] == root / "pose.png"
    assert load_target_canvas(doc) == spec
    doc["canvas"]["output_hw"] = [960, 736]
    with pytest.raises(ValueError, match="output size"):
        load_target_canvas(doc)
