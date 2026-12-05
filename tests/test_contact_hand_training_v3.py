from types import SimpleNamespace
from dataclasses import replace
import json

import pytest
import torch
from PIL import Image

from src.data.canvas_contract import CanvasSpec
from src.pose_control.contact_hand_adapter.conditions import HandCondition


def _pose_condition():
    canvas = CanvasSpec((32, 32), (32, 32), (32, 32))
    joints = torch.zeros(4, 21, 3)
    joints[1, :2] = torch.tensor([[8., 16., 1.], [12., 16., 1.]])
    valid_2d = joints[..., 2].bool()
    visible = valid_2d.clone()
    visible[1, 1] = False
    joints_3d = torch.zeros(4, 21, 3)
    joints_3d[1, :2] = torch.tensor([[.1, .2, 1.], [.15, .2, 1.]])
    return HandCondition(canvas, ("alice", None), joints, visible, joints_3d=joints_3d,
                         joint_3d_valid=valid_2d, joint_2d_valid=valid_2d,
                         joint_occluded=valid_2d & ~visible).validate()


def test_pose_supervision_retains_occluded_3d_and_excludes_its_2d_label():
    from src.pose_control.contact_hand_adapter.objectives import pose_output_labels

    labels = pose_output_labels(_pose_condition())
    pose_2d, seen = labels["pose_2d"]
    pose_3d, known = labels["pose_3d"]
    torch.testing.assert_close(pose_2d[0, 1, 0], torch.tensor([.25, .5]))
    assert seen[0, 1, 0].all() and not seen[0, 1, 1].any()
    assert known[0, 1, 1].all() and not known[:, (0, 2, 3)].any() and not known[:, :, 0].any()
    torch.testing.assert_close(pose_3d[0, 1, 1], torch.tensor([.05, 0., 0.]))
    assert set(labels) == {"pose_2d", "pose_3d"}


def test_pose_3d_output_labels_skip_joints_outside_the_rendered_canvas():
    from src.pose_control.contact_hand_adapter.objectives import pose_output_labels

    sample = _pose_condition()
    sample.joints[1, 1, 0] = 80.
    cropped = replace(sample, joint_occluded=torch.zeros_like(sample.visible)).validate()
    assert not pose_output_labels(cropped)["pose_3d"][1].any()


def test_unreachable_sigma_gate_rejected_during_preflight(capsys):
    from scripts.train.train_contact_hand_adapter import main

    with pytest.raises(SystemExit, match="2"):
        main(["--manifest", "unused.jsonl", "--check-data", "--objective-weight", "appearance=.1",
              "--rgb-sigma-max", ".00001"])
    assert "minimum sampled sigma" in capsys.readouterr().err


def test_unknown_relation_labels_have_zero_gradient_and_detached_heads_fail():
    from src.pose_control.contact_hand_adapter.objectives import (
        check_output_gradients, eligible_output_labels, output_supervision,
    )

    parameter = torch.nn.Parameter(torch.tensor([.3, -.5]))
    clean = parameter * 2
    labels = {"occlusion": (torch.tensor([1., float("nan")]), torch.tensor([True, False])),
              "collision": (torch.tensor([0., -1.]), torch.tensor([True, False]))}
    assert set(eligible_output_labels(labels)) == {"occlusion", "collision"}
    losses = output_supervision({"occlusion": clean, "collision": clean}, labels)
    gradients = check_output_gradients(clean, losses, adapter_parameters=(parameter,))
    assert all(values["adapter"] > 0 and values["clean"] > 0 for values in gradients.values())
    sum(losses.values()).backward()
    assert parameter.grad[0] != 0 and parameter.grad[1] == 0
    with pytest.raises(ValueError, match="collision"):
        check_output_gradients(clean, {"collision": losses["collision"].detach()}, adapter_parameters=(parameter,))


def test_appearance_and_perceptual_use_only_qualified_hand_pixels():
    from src.pose_control.contact_hand_adapter.objectives import ImageObjectiveData, image_output_supervision

    mask = torch.zeros((32, 32), dtype=torch.bool)
    mask[4:12, 4:12] = True
    reference = Image.new("RGB", (32, 32), "white")
    data = ImageObjectiveData(appearance=((mask, torch.tensor([.2, .3, .4])),), perceptual=(mask,))
    rgb = torch.full((1, 3, 32, 32), .4, requires_grad=True)
    extractor = lambda x: torch.cat((x.mean((2, 3)), x.amax((2, 3))), dim=-1)
    terms = image_output_supervision(rgb, reference, data, ("appearance", "perceptual"), extractor)
    assert terms["appearance"] > 0 and terms["perceptual"] > 0
    sum(terms.values()).backward()
    assert rgb.grad[..., mask].any() and not rgb.grad[..., ~mask].any()


def test_source_appearance_matches_semantic_part_and_rejects_unknown_source_mask():
    from src.pose_control.contact_hand_adapter.objectives import image_objective_data

    base = _pose_condition()
    dense = torch.zeros(4, 5, 32, 32)
    known = torch.zeros_like(dense, dtype=torch.bool)
    dense[1, 4, 4:10, 4:10] = 5 / 15
    known[1, 4, 4:10, 4:10] = True
    support = known[:, 4].float()
    source = torch.zeros(4, 3, 8, 8)
    source[1, :, 1:7, 1:7] = .6
    source_parts = torch.full((4, 8, 8), -1)
    source_parts[1, 1:7, 1:7] = 5
    condition = SimpleNamespace(canvas=base.canvas, geometry_maps=dense, map_valid=known, appearance=source,
                                appearance_valid=torch.tensor([False, True, False, False]),
                                appearance_parts=source_parts, appearance_mask=source_parts >= 0)
    pair = SimpleNamespace(condition=condition, regions=SimpleNamespace(hands=support))
    data = image_objective_data(pair)
    assert len(data.appearance) == 1 and len(data.perceptual) == 1
    torch.testing.assert_close(data.appearance[0][1], torch.full((3,), .6))
    condition.appearance_mask.zero_()
    assert not image_objective_data(pair).appearance


def test_feature_cache_roundtrip_and_key_binding(tmp_path):
    from src.pose_control.contact_hand_adapter.training import (
        FlowBatch, feature_cache_key, load_feature_batch, save_feature_batch,
    )

    condition = _pose_condition()
    batch = FlowBatch(condition, torch.randn(1, 4, 64), torch.randn(1, 4, 64),
                      torch.randn(1, 3, 8), torch.ones(1, 3, dtype=torch.bool),
                      torch.ones(1, 7, dtype=torch.bool), ((1, 2, 2), (1, 2, 2)), ("a" * 64,))
    common = dict(base_sha="b" * 64, source_hashes=("a" * 64,), context_sha="c" * 64,
                  target_sha="9" * 64, prompt="edit", canvas_sha=condition.canvas.fingerprint(), synthetic_seed=7,
                  code_sha="d" * 64, transformer_sha="e" * 64, pipeline_sha="f" * 64,
                  dtype="torch.bfloat16", device="cuda:0")
    key = feature_cache_key(**common)
    assert key == feature_cache_key(**common)
    assert key != feature_cache_key(**{**common, "synthetic_seed": 8})
    path = save_feature_batch(tmp_path / "cache", key, batch, common)
    loaded = load_feature_batch(path, key, common, condition)
    assert loaded.source_hashes == batch.source_hashes and loaded.img_shapes == batch.img_shapes
    for actual, expected in zip((loaded.target, loaded.references, loaded.prompt_embeds, loaded.prompt_mask, loaded.img_mask),
                                (batch.target, batch.references, batch.prompt_embeds, batch.prompt_mask, batch.img_mask)):
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="metadata"):
        load_feature_batch(path, key, {**common, "synthetic_seed": 9}, condition)


def test_training_pair_keeps_its_own_manifest_cache_binding(tmp_path):
    from src.pose_control.contact_hand_adapter.training import load_manifest, load_training_pair

    manifest = tmp_path / "pairs.jsonl"
    rows = [_manifest_row(tmp_path, name) for name in ("first", "second")]
    second_target = tmp_path / "second-target-red.png"
    Image.new("RGB", (32, 32), "red").save(second_target)
    from src.pose_edit.common import sha256_file
    rows[1]["target"] = {"path": second_target.name, "sha256": sha256_file(second_target)}
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    records = load_manifest(manifest)
    pairs = [load_training_pair(record) for record in records]
    assert [pair.cache_binding for pair in pairs] == [
        (record["target_sha"], record["context_sha"], record["synthetic_seed"]) for record in records
    ]
    assert pairs[0].cache_binding[0] != pairs[1].cache_binding[0]
    from scripts.train.train_contact_hand_adapter import feature_cache_metadata
    from src.pose_control.contact_hand_adapter.training import feature_cache_key
    metadata = feature_cache_metadata(pairs[0], base_sha="b" * 64, code_sha="c" * 64,
                                      transformer_sha="d" * 64, pipeline_sha="e" * 64,
                                      dtype="torch.bfloat16", device="cuda:0")
    assert metadata["target_sha"] == records[0]["target_sha"]
    assert metadata["canvas_sha"] == pairs[0].condition.canvas.fingerprint()
    assert len(feature_cache_key(**metadata)) == 64


def test_fixed_sigma_preflight_is_reproducible_and_bounded():
    from scripts.train.train_contact_hand_adapter import _sample_sigma

    generator = torch.Generator().manual_seed(3)
    assert _sample_sigma(generator, .25).item() == pytest.approx(.25)
    assert _sample_sigma(generator, None).item() >= .001
    with pytest.raises(ValueError, match="sigma"):
        _sample_sigma(generator, 0.)


def test_training_curve_and_module_gradient_summaries():
    from scripts.train.train_contact_hand_adapter import _diagnostic_summary, _gradient_norms
    from src.pose_control.contact_hand_adapter import AdapterConfig, ContactHandAdapter

    rows = [
        {"layer": 0, "sigma": .2, "gate_means": [.1, .2, .3, .4, .5], "injection": .6, "residual_rms": .01},
        {"layer": 0, "sigma": .4, "gate_means": [.3, .4, .5, .6, .7], "injection": .8, "residual_rms": .03},
    ]
    summary = _diagnostic_summary(rows)
    assert summary["calls"] == 2 and summary["sigma_mean"] == pytest.approx(.3)
    assert summary["layers"]["0"]["gate_means"][0] == pytest.approx(.2)
    assert summary["layers"]["0"]["injection"] == pytest.approx(.7)
    model = ContactHandAdapter(AdapterConfig(width=8, heads=2, base_width=16, base_heads=2,
                                            layers=(0,), intra_layers=1, inter_layers=1,
                                            surface_tokens=32, roi_size=32, rank=2))
    model.joint_graph.input.weight.grad = torch.ones_like(model.joint_graph.input.weight)
    norms = _gradient_norms(model)
    assert norms["joint_graph"] == pytest.approx(model.joint_graph.input.weight.numel() ** .5)
    assert norms["mesh_graph"] == 0.


def test_wrist_transition_adapts_to_large_hand_support():
    from src.pose_control.contact_hand_adapter.training import wrist_transition

    hands = torch.zeros(1, 160, 160)
    hands[0, 20:140, 20:140] = 1
    heatmaps = torch.zeros(1, 21, 160, 160)
    heatmaps[0, 0, 60:100, 60:100] = .5
    wrists = wrist_transition(heatmaps, hands)
    assert wrists.any()
    assert not (wrists.bool() & hands.bool()).any()


def test_wrist_coverage_gate_rejects_partial_preflight():
    from scripts.train.train_contact_hand_adapter import check_wrist_coverage

    assert check_wrist_coverage(9, 10, .9) == .9
    with pytest.raises(ValueError, match="wrist coverage"):
        check_wrist_coverage(8, 10, .9)


def test_epoch_order_visits_all_pairs_and_resumes_the_exact_suffix():
    from scripts.train.train_contact_hand_adapter import epoch_pair_indices

    order = list(epoch_pair_indices(7, 0, 17, 42))
    assert sorted(order[:7]) == sorted(order[7:14]) == list(range(7))
    assert list(epoch_pair_indices(7, 5, 12, 42)) == order[5:]


def test_training_pair_raster_device_keeps_cpu_supervision_and_labels(tmp_path):
    from src.pose_control.contact_hand_adapter.training import load_manifest, load_training_pair

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(_manifest_row(tmp_path, "pair")) + "\n", encoding="utf-8")
    row, = load_manifest(manifest)
    original = load_training_pair(row)
    placed = load_training_pair(row, raster_device="cpu")
    torch.testing.assert_close(placed.regions.hands, original.regions.hands)
    torch.testing.assert_close(placed.regions.wrists, original.regions.wrists)
    torch.testing.assert_close(placed.condition.joints, original.condition.joints)
    assert placed.regions.hands.device.type == "cpu"


def test_wrist_transition_survives_hand_priority_without_overlap():
    from src.pose_control.contact_hand_adapter.training import RegionSupervision, wrist_transition, token_regions

    hands = torch.zeros(4, 32, 32)
    hands[1, 8:20, 8:20] = 1
    heatmaps = torch.zeros(4, 21, 32, 32)
    heatmaps[1, 0, 12:20, 12:20] = .5
    wrists = wrist_transition(heatmaps, hands)
    assert wrists.any()
    assert not (wrists.bool() & hands.bool()).any()
    masks = token_regions(_pose_condition().canvas, RegionSupervision(hands, wrists), "cpu")
    assert masks["wrist"].any()


def test_region_weight_override_is_explicit_and_changes_objective():
    from scripts.train.train_contact_hand_adapter import parse_region_weights
    from src.pose_control.contact_hand_adapter.training import RegionSupervision, region_flow_objective

    assert parse_region_weights(["wrist=3", "hand=2"]) == {"wrist": 3., "hand": 2.}
    for options in (["bad=1"], ["wrist=-1"], ["wrist=1", "wrist=2"]):
        with pytest.raises(ValueError):
            parse_region_weights(options)
    condition = _pose_condition()
    hands = torch.zeros(4, 32, 32)
    hands[1, 4:12, 4:12] = 1
    wrists = torch.zeros_like(hands)
    wrists[1, 12:16, 4:12] = 1
    supervision = RegionSupervision(hands, wrists)
    predicted = torch.ones(1, 4, 64)
    target = torch.zeros_like(predicted)
    default, _ = region_flow_objective(predicted, target, condition.canvas, supervision)
    wrist_heavy, _ = region_flow_objective(predicted, target, condition.canvas, supervision,
                                           weights={"contact": 4., "hand": 3., "wrist": 3., "other": .5})
    assert wrist_heavy > default


def test_objective_weight_parser_rejects_invalid_duplicate_and_zero_flow():
    from src.pose_control.contact_hand_adapter.objectives import objective_weights

    assert objective_weights(["pose_3d=.2", "perceptual=.1"]) == {"flow": 1., "pose_3d": .2, "perceptual": .1}
    for options in (["bad=.1"], ["flow=0"], ["appearance=nan"], ["contact=1", "contact=0"]):
        with pytest.raises(ValueError):
            objective_weights(options)


def _manifest_row(root, name, *, appearance_sha=None):
    from src.pose_control.contact_hand_adapter.conditions import dino_crop_fingerprint
    from src.pose_control.contact_hand_adapter.runtime import condition_record
    from src.pose_edit.common import sha256_file

    source, target, geometry = (root / f"{name}-{suffix}" for suffix in ("source.png", "target.png", "geometry.pt"))
    Image.new("RGB", (32, 32), "black").save(source)
    Image.new("RGB", (32, 32), "white").save(target)

    def asset(path):
        return {"path": path.name, "sha256": sha256_file(path)}

    source_info = asset(source)
    condition = _pose_condition()
    if appearance_sha is not None:
        crop, mask = torch.zeros(4, 3, 8, 8), torch.zeros(4, 8, 8, dtype=torch.bool)
        valid, features = torch.tensor([False, True, False, False]), torch.zeros(4, 2, 256)
        crop[1] = .5
        mask[1] = True
        features[1] = 1.
        digest = dino_crop_fingerprint(source_info["sha256"], appearance_sha, crop[1], mask[1], features[1])
        condition = replace(condition, appearance=crop, appearance_mask=mask, appearance_valid=valid,
                            appearance_sources=(None, source_info["sha256"], None, None), appearance_dino=features,
                            appearance_dino_valid=valid, appearance_dino_model_sha=appearance_sha,
                            appearance_dino_crop_sha=(None, digest, None, None))
    torch.save(condition_record(condition), geometry)
    return {"id": name, "group": "clip", "split": "train", "mode": "global", "prompt": "Edit the hand.",
            "source_refs": [source_info], "target": asset(target), "condition": asset(geometry)}


def test_cli_preflight_detects_missing_independent_collision_labels(tmp_path, capsys):
    from scripts.train.train_contact_hand_adapter import main

    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text(json.dumps(_manifest_row(tmp_path, "pair")) + "\n", encoding="utf-8")
    evaluator = tmp_path / "head.ts"
    evaluator.write_bytes(b"Preflight only hashes the evaluator; training loads its TorchScript.")
    args = ["--manifest", str(manifest), "--check-data", "--rgb-evaluator", str(evaluator)]
    main([*args, "--objective-weight", "pose_2d=.1"])
    assert "'pose_2d': 1" in capsys.readouterr().err
    with pytest.raises(SystemExit) as status:
        main([*args, "--objective-weight", "collision=.1"])
    assert status.value.code == 2 and "No qualified reachable training rows for collision" in capsys.readouterr().err


def test_cli_preflight_locks_one_cached_appearance_model_sha(tmp_path, capsys):
    from scripts.train.train_contact_hand_adapter import main

    manifest = tmp_path / "pairs.jsonl"
    records = [_manifest_row(tmp_path, "first", appearance_sha="a" * 64),
               _manifest_row(tmp_path, "second", appearance_sha="b" * 64)]
    manifest.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    args = ["--manifest", str(manifest), "--check-data"]
    with pytest.raises(SystemExit) as status:
        main(args)
    assert status.value.code == 2 and "single frozen appearance DINO model SHA256" in capsys.readouterr().err
    main([*args, "--no-appearance-dino"])
    assert "appearance_dino_model_sha=None" in capsys.readouterr().err


def test_local_dino_loader_keeps_input_gradients(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from transformers import Dinov2Config, Dinov2Model
    from transformers import modeling_utils
    from src.pose_control.contact_hand_adapter.objectives import load_perceptual_features

    # The sg qwen21 environment has an optional DeepSpeed install that imports a
    # broken CUDA op builder even for CPU-only save_pretrained. This test exercises
    # the real local DINO loader, not Accelerate's distributed-model unwrapping.
    monkeypatch.setattr(modeling_utils, "unwrap_model", lambda model: model)

    config = Dinov2Config(image_size=224, patch_size=14, hidden_size=16,
                          num_hidden_layers=1, num_attention_heads=4, intermediate_size=32)
    Dinov2Model(config).save_pretrained(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps({"image_mean": [.485, .456, .406], "image_std": [.229, .224, .225]}), encoding="utf-8")
    extractor = load_perceptual_features(tmp_path, device="cpu")
    rgb = torch.rand(1, 3, 18, 18, requires_grad=True)
    features = extractor(rgb)
    features[0, 1, 0].backward()
    assert features.shape == (1, 257, 16)
    assert rgb.grad is not None and torch.isfinite(rgb.grad).all() and rgb.grad.any()
