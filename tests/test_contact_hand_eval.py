import torch
from PIL import Image

from src.data.canvas_contract import CanvasSpec, LETTERBOX
from src.pose_control.contact_hand_adapter.conditions import HandCondition


def test_evaluation_mode_and_strength_options_are_explicit():
    from types import SimpleNamespace
    from scripts.eval.evaluate_contact_hand_adapter import generation_options

    condition = HandCondition(CanvasSpec((32, 32), (32, 32), (32, 32)), ("A", None),
                              torch.zeros(4, 21, 3), torch.zeros(4, 21, dtype=torch.bool))
    source = Image.new("RGB", (32, 32), "red")
    args = SimpleNamespace(mode="global", adapter_strength=.5, hand_prior_strength=0.)
    options = generation_options(args, condition, source)
    assert options["strength"] == .5 and options["prior_strength"] == 0.
    assert options["local_context"] is None
    args.mode = "global-local"
    options = generation_options(args, condition, source)
    assert options["local_context"].size == (32, 32)
    args.hand_prior_mode = "global"
    args.hand_prior_strength = 1.
    assert generation_options(args, condition, source)["prior_strength"] == 0.
    args.hand_prior_mode = "local"
    assert generation_options(args, condition, source)["prior_strength"] == 1.


def test_generated_canvas_is_unpadded_before_eval_letterbox():
    from scripts.eval.evaluate_contact_hand_adapter import unpad_generated

    canvas = CanvasSpec((32, 64), (32, 64), (64, 96), (16, 32))
    joints = torch.zeros(4, 21, 3)
    condition = HandCondition(canvas, ("A", None), joints, torch.zeros(4, 21, dtype=torch.bool))
    generated = Image.new("RGB", (96, 64), "blue")
    generated.paste(Image.new("RGB", (64, 32), "red"), (16, 32))
    original = unpad_generated(condition, generated)
    assert original.size == (64, 32)
    assert original.getpixel((0, 0)) == (255, 0, 0)


def test_eval_foreground_unpads_before_letterbox():
    from scripts.eval.evaluate_contact_hand_adapter import original_foreground_mask

    canvas = CanvasSpec((32, 64), (32, 64), (64, 96), (16, 32))
    joints = torch.zeros(4, 21, 3)
    condition = HandCondition(canvas, ("A", None), joints, torch.zeros(4, 21, dtype=torch.bool))
    support = torch.ones(4, 64, 96)
    mask = original_foreground_mask(condition, support)
    assert mask.shape == (32, 64) and mask.all()


def test_local_edit_mask_is_union_of_joint_roi_and_dilation():
    from scripts.eval.evaluate_contact_hand_adapter import local_edit_mask
    from tests.test_contact_hand_adapter import condition

    sample = condition()
    tight = local_edit_mask(sample, dilation=0)
    expanded = local_edit_mask(sample, dilation=8)
    assert tight.size == expanded.size == (512, 512)
    assert tight.getbbox() is not None and expanded.getbbox() is not None
    assert sum(tight.getdata()) <= sum(expanded.getdata())


def test_injection_mask_override_changes_config_without_touching_weights():
    from scripts.eval.evaluate_contact_hand_adapter import apply_injection_mask_override
    from src.pose_control.contact_hand_adapter import AdapterConfig, ContactHandAdapter

    adapter = ContactHandAdapter(AdapterConfig(architecture_version=3, injection_mask_mode="independent"))
    before = {name: value.detach().clone() for name, value in adapter.state_dict().items()}
    result = apply_injection_mask_override(adapter, "routing")
    assert result is adapter and adapter.config.injection_mask_mode == "routing"
    assert all(value.equal(before[name]) for name, value in adapter.state_dict().items())
    assert apply_injection_mask_override(adapter, None) is adapter


def test_eval_letterbox_preserves_aspect_and_target_joints():
    from scripts.eval.evaluate_contact_hand_adapter import letterbox_image, target_joint_record

    canvas = CanvasSpec((32, 64), (32, 64), (32, 64))
    joints = torch.zeros(4, 21, 3)
    joints[1, 0] = torch.tensor([8., 16., 1.])
    visible = torch.zeros(4, 21, dtype=torch.bool)
    visible[1, 0] = True
    condition = HandCondition(canvas, ("A", None), joints, visible)
    image = Image.new("RGB", (64, 32), "red")
    padded = letterbox_image(image, 512)
    assert padded.size == (512, 512)
    assert padded.getpixel((256, 144)) == (255, 0, 0)
    record = target_joint_record(condition, 512)
    assert record[1][0] == [64.0, 256.0]
    assert record[0][0] is None and record[1][1] is None
