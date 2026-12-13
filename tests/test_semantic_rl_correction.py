from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.conditioning import encode_image
from src.pose_control.qwen21_semantic_rl.config import sha256_bytes


_PROMPT = "Keep the fictional subjects and follow the target pose."
_REGION = {
    "person_id": "p1", "body_part": "left_hand", "error_type": "fused_fingers",
    "visual_evidence": "Two fingertips meet abnormally.",
    "diagnosis": "The index and middle digits merge.",
    "correction_prompt": "Show separate fingers with distinct joints.",
    "preserve_constraints": ["Keep the green sleeve."],
}
_SHUFFLED = {
    "person_id": "p2", "body_part": "face", "error_type": "face_structure",
    "visual_evidence": "The left eyelid floats above the eye.",
    "diagnosis": "The upper eyelid does not attach.",
    "correction_prompt": "Keep the eye bounded by the eyelid.",
    "preserve_constraints": ["Keep the gray collar."],
}


def test_correction_names_and_approved_rows():
    from src.pose_control.qwen21_semantic_rl.correction import CORRECTION_NAMES
    from src.pose_control.qwen21_semantic_rl.single_sample import _approved_arms

    assert CORRECTION_NAMES["A0"] == "原始提示词重新生成"
    assert len(set(CORRECTION_NAMES.values())) == 8
    rows = [{"arm": arm, "training_eligible": False} for arm in CORRECTION_NAMES]
    assert _approved_arms(rows, 0) == []
    rows[4]["training_eligible"] = True
    assert _approved_arms(rows, 1) == ["A4"]
    with pytest.raises(ValueError, match="committed dataset"):
        _approved_arms(rows, 0)


def test_ablation_arms_add_only_their_own_feedback():
    assert find_spec("src.pose_control.qwen21_semantic_rl.correction") is not None
    from src.pose_control.qwen21_semantic_rl.correction import ablation_prompt

    modes, prompts = zip(
        *(ablation_prompt(f"A{i}", _PROMPT, _REGION, shuffled_region=_SHUFFLED) for i in range(7))
    )
    assert modes == ("prompt_only",) * 5 + ("image_conditioned", "prompt_only")
    assert prompts[0] == _PROMPT
    assert all(text.startswith(_PROMPT) for text in prompts[1:])
    assert "left hand" not in prompts[1] and prompts[1] != _PROMPT
    assert "Person 1" in prompts[2] and "left hand" in prompts[2]
    assert "fused_fingers" not in prompts[2] and _REGION["diagnosis"] not in prompts[2]
    assert "fused_fingers" in prompts[3] and _REGION["diagnosis"] not in prompts[3]
    assert prompts[4] == prompts[5]
    for key in ("visual_evidence", "diagnosis", "correction_prompt"):
        assert _REGION[key] in prompts[4]
        assert _SHUFFLED[key] in prompts[6]
        assert _REGION[key] not in prompts[6]
    assert _REGION["preserve_constraints"][0] in prompts[4]
    assert "Person 2" in prompts[6] and "face" in prompts[6]


def test_ablation_rejects_unknown_arm_and_absent_shuffle():
    from src.pose_control.qwen21_semantic_rl.correction import ablation_prompt

    with pytest.raises(ValueError, match="ablation"):
        ablation_prompt("A7", _PROMPT, _REGION)
    with pytest.raises(ValueError, match="shuffled"):
        ablation_prompt("A6", _PROMPT, _REGION)


class _Transformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))
        self.config = SimpleNamespace(causal_condition=True)
        self.inputs = []

    def cache_context(self, name):
        return nullcontext()

    def forward(self, **kwargs):
        self.inputs.append(kwargs)
        latent = kwargs["hidden_states"]
        text_count = int((~kwargs["img_mask"][0]).sum())
        return (latent.new_ones(1, text_count + latent.shape[1], 64) * self.weight,)


class _Euler:
    config = {"stochastic_sampling": False}

    def __init__(self, sigmas):
        self.sigmas = torch.tensor([*sigmas, 0.0])
        self.timesteps = self.sigmas[:-1] * 1000
        self.index = 0

    def step(self, velocity, time, latent, *, return_dict):
        assert time == self.timesteps[self.index]
        delta = self.sigmas[self.index + 1] - self.sigmas[self.index]
        self.index += 1
        return (latent + delta * velocity,)


class _FixturePipeline:
    vae_scale_factor = 16
    latent_channels = 64

    def __init__(self, *, reorder=False):
        self.transformer = _Transformer()
        self.text_encoder = torch.nn.Linear(1, 1)
        self.vae = torch.nn.Linear(1, 1)
        self.image_processor = self
        self.scheduler = _Euler([1.0])
        self.official_inputs = []
        self.reorder = reorder

    def encode_prompt(self, prompt, *, image, device):
        slots = [False]
        values = [0.0]
        for rgb in image:
            count = rgb.width * rgb.height // 1024
            slots += [True] * count + [False]
            values += [rgb.getpixel((0, 0))[0] / 255] * count + [0.0]
        return torch.tensor(values).view(1, -1, 1), None, torch.tensor([slots])

    def preprocess(self, image, *, height, width):
        assert image.size == (width, height) and image.mode == "RGBA"
        return torch.full((1, 4, height, width), image.getpixel((0, 0))[0] / 255)

    def _encode_vae_image(self, image, generator):
        height, width = image.shape[-2:]
        return image.mean().expand(1, 64, 1, height // 16, width // 16).contiguous()

    def _pack_latents(self, latents, batch_size, channels, height, width):
        return latents.reshape(batch_size, channels, height * width).transpose(1, 2)

    def __call__(self, **kwargs):
        self.official_inputs.append(kwargs)
        images = kwargs["image"]
        start = kwargs["latents"]
        height, width = kwargs["height"], kwargs["width"]
        self.scheduler = _Euler(kwargs["sigmas"])
        self.num_timesteps = len(self.scheduler.timesteps)
        text, prompt_mask, image_mask = self.encode_prompt(kwargs["prompt"], image=images, device="cpu")
        order = list(reversed(images)) if self.reorder else images
        refs = [encode_image(self, image) for image in order]
        for i, time in enumerate(self.scheduler.timesteps):
            inputs = torch.cat((*refs, start), dim=1)
            prediction = self.transformer(
                hidden_states=inputs, encoder_hidden_states=text, encoder_hidden_states_mask=prompt_mask,
                img_shapes=[[(1, img.height // 16, img.width // 16) for img in images]
                            + [(1, height // 16, width // 16)]],
                img_mask=torch.cat((image_mask, image_mask.new_ones(1, start.shape[1] // 4)), dim=1),
                kv_cache_mode="extract" if i == 0 else "cached",
            )[0]
            start = self.scheduler.step(prediction[:, -start.shape[1]:], time, start, return_dict=False)[0]
        return SimpleNamespace(images=[Image.new("RGBA", (width, height), (80, 90, 100, 255))])


def _paths(tmp_path, hw=(64, 64)):
    height, width = hw
    paths = {}
    for role, red in (("source", 50), ("pose", 100), ("interaction", 150), ("failed", 200)):
        path = tmp_path / f"{role}.png"
        Image.new("RGB", (width, height), (red, 0, 0)).save(path)
        paths[role] = path
    return paths


def _generate_args(paths, *, hw=(64, 64), mode="image_conditioned"):
    return dict(paths, hw=hw, mode=mode, seed=99, steps=3, prompt=_PROMPT,
                base_sha256="a" * 64, policy_version="fixed-policy")


def test_square_correction_verifies_order_and_records_official_schedule(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    paths = _paths(tmp_path)
    pipe = _FixturePipeline()
    image, trace = generate_correction(pipe, **_generate_args(paths))

    assert image.mode == "RGB" and image.size == (64, 64)
    request = pipe.official_inputs[0]
    assert [img.getpixel((0, 0))[0] for img in request["image"]] == [50, 100, 150, 200]
    assert request["use_kv_cache"] and request["generator"].initial_seed() == 99
    assert request["num_inference_steps"] == trace["steps"] == 3
    assert trace["use_kv_cache"] and trace["seed"] == 99 and trace["policy_version"] == "fixed-policy"
    assert trace["condition"]["prompt"] == _PROMPT
    assert trace["schedule"]["requested_sigmas"] == [1, 2 / 3, 1 / 3]
    assert trace["schedule"]["sigmas"][-1] == 0
    assert len(trace["initial_noise_sha256"]) == 64
    assert [ref["role"] for ref in trace["condition"]["references"]] == list(paths)
    assert [ref["sha256"] for ref in trace["condition"]["references"]] == [
        sha256_bytes(path.read_bytes()) for path in paths.values()
    ]
    assert len(trace["vision_slot_spans"]) == 4


def test_official_sampler_rejects_a_reordered_vae_prefix(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    pipe = _FixturePipeline(reorder=True)
    with pytest.raises(RuntimeError, match="reference.*order"):
        generate_correction(pipe, **_generate_args(_paths(tmp_path)))
    assert not pipe.transformer._forward_pre_hooks


def test_reference_sha_is_checked_again_before_official_sampling(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    paths = _paths(tmp_path)
    read_bytes = Path.read_bytes
    source_reads = 0

    def changed_source(path):
        nonlocal source_reads
        payload = read_bytes(path)
        if path == paths["source"]:
            source_reads += 1
            if source_reads == 2:
                return payload + b"synthetic changed file"
        return payload

    monkeypatch.setattr(Path, "read_bytes", changed_source)
    pipe = _FixturePipeline()
    with pytest.raises(ValueError, match="source reference changed"):
        generate_correction(pipe, **_generate_args(paths))
    assert not pipe.official_inputs


def test_prompt_only_and_image_conditioned_share_noise_not_condition(tmp_path):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    paths = _paths(tmp_path)
    first, second = _FixturePipeline(), _FixturePipeline()
    _, before = generate_correction(
        first, **_generate_args(dict(paths, failed=None, interaction=None), mode="prompt_only")
    )
    _, after = generate_correction(second, **_generate_args(dict(paths, interaction=None)))

    assert before["initial_noise_sha256"] == after["initial_noise_sha256"]
    assert before["schedule"] == after["schedule"]
    assert before["condition_sha256"] != after["condition_sha256"]
    assert [img.getpixel((0, 0))[0] for img in first.official_inputs[0]["image"]] == [50, 100]
    assert [img.getpixel((0, 0))[0] for img in second.official_inputs[0]["image"]] == [50, 100, 200]


@pytest.fixture
def _custom_ode(monkeypatch):
    from src.pose_control.qwen21_semantic_rl import correction, sampler

    finals = []

    def decode(pipe, latent, hw):
        finals.append(latent.detach().clone())
        return Image.new("RGBA", (hw[1], hw[0]), (12, 24, 36, 255))

    def schedule(pipe, tokens, steps, device, sigmas):
        return _Euler(sigmas), 0.5

    monkeypatch.setattr(sampler, "prepare_schedule", schedule)
    monkeypatch.setattr(correction, "decode_latent", decode)
    return finals


def test_rectangular_native_canvas_uses_custom_euler_without_resizing(tmp_path, _custom_ode):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    hw = (64, 96)
    pipe = _FixturePipeline()
    paths = dict(_paths(tmp_path, hw), interaction=None)
    image, trace = generate_correction(pipe, **_generate_args(paths, hw=hw))

    assert not pipe.official_inputs and not trace["use_kv_cache"]
    assert image.size == (96, 64) and image.mode == "RGB"
    assert trace["schedule"]["timesteps"] == pytest.approx([1000, 2000 / 3, 1000 / 3])
    assert pipe.transformer.inputs[0]["img_shapes"] == [[(1, 4, 6)] * 4]
    assert _custom_ode[-1].shape == (1, 24, 64)


def test_mask_guidance_blends_noised_y0_and_preserves_zero_mask_tokens(tmp_path, _custom_ode):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    hw = (64, 96)
    paths = dict(_paths(tmp_path, hw), interaction=None)
    pipe = _FixturePipeline()
    mask = torch.zeros(hw)
    mask[:, hw[1] // 2:] = 1.0
    image, trace = generate_correction(pipe, **_generate_args(paths, hw=hw, mode="mask_guided"), error_mask=mask)
    kept = torch.arange(24) % 6 < 3
    first = pipe.transformer.inputs[0]["hidden_states"]
    initial_noise = first[:, -24:]
    y0 = first[:, 48:72]
    step_two = pipe.transformer.inputs[1]["hidden_states"][:, -24:]
    sigma = torch.tensor(2 / 3)
    torch.testing.assert_close(
        step_two[:, kept], (1 - sigma) * y0[:, kept] + sigma * initial_noise[:, kept], atol=2e-7, rtol=1e-6,
    )
    assert torch.equal(_custom_ode[-1][:, kept], y0[:, kept])
    assert not torch.equal(_custom_ode[-1][:, ~kept], y0[:, ~kept])
    assert not pipe.official_inputs and image.mode == "RGB"
    assert trace["error_mask"]["preserved_tokens"] == 12
    assert trace["error_mask"]["max_preserved_latent_error"] == 0


def test_full_mask_matches_unmasked_custom_ode(tmp_path, _custom_ode):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    hw = (64, 96)
    paths = dict(_paths(tmp_path, hw), interaction=None)
    generate_correction(_FixturePipeline(), **_generate_args(paths, hw=hw))
    generate_correction(_FixturePipeline(), **_generate_args(paths, hw=hw, mode="mask_guided"),
                        error_mask=torch.ones(24))
    assert torch.equal(*_custom_ode)


def test_generation_rejects_mixed_arms_masks_and_unbound_canvases(tmp_path, _custom_ode):
    from src.pose_control.qwen21_semantic_rl.correction import generate_correction

    paths = _paths(tmp_path)
    pipe = _FixturePipeline()
    with pytest.raises(ValueError, match="prompt_only"):
        generate_correction(pipe, **_generate_args(paths, mode="prompt_only"))
    with pytest.raises(ValueError, match="failed"):
        generate_correction(pipe, **_generate_args(dict(paths, failed=None)))
    with pytest.raises(ValueError, match="mask"):
        generate_correction(pipe, **_generate_args(paths), error_mask=torch.zeros(16))
    with pytest.raises(ValueError, match="mask"):
        generate_correction(pipe, **_generate_args(paths, mode="mask_guided"), error_mask=torch.ones(15))
    with pytest.raises(ValueError, match="mask"):
        generate_correction(pipe, **_generate_args(paths, mode="mask_guided"), error_mask=torch.full((16,), float("nan")))
    with pytest.raises(ValueError, match="aligned"):
        generate_correction(pipe, **_generate_args(paths, hw=(64, 96)))
    assert not pipe.official_inputs and not _custom_ode
