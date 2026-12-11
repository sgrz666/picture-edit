"""Contract tests for the ordered canvas, sampler, and persisted replay."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

from PIL import Image
import pytest
import torch


class TinyTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.125))
        self.config = SimpleNamespace(in_channels=64)

    def cache_context(self, name):
        return nullcontext()

    def forward(self, **inputs):
        self.inputs = inputs
        latents = inputs["hidden_states"]
        text_tokens = int((~inputs["img_mask"][0]).sum())
        joint = torch.cat((latents.new_zeros(1, text_tokens, 64), latents), dim=1)
        self.prediction = joint * self.scale
        if self.prediction.requires_grad:
            self.prediction.retain_grad()
        return (self.prediction,)


class TinyPipeline:
    latent_channels = 64
    vae_scale_factor = 16

    def __init__(self):
        self.transformer = TinyTransformer()
        self.text_encoder = torch.nn.Linear(1, 1)
        self.vae = torch.nn.Linear(1, 1)
        self.image_processor = self

    def encode_prompt(self, prompt, *, image, device):
        slots = [False]
        for rgb in image:
            slots += [True] * (rgb.width * rgb.height // 1024) + [False]
        return torch.zeros(1, len(slots), 5), None, torch.tensor([slots])

    def preprocess(self, image, *, height, width):
        assert image.size == (width, height) and image.mode == "RGBA"
        return torch.full((1, 4, height, width), image.getpixel((0, 0))[0] / 255)

    def _encode_vae_image(self, image, generator):
        h, w = image.shape[-2:]
        return image.mean().expand(1, 64, 1, h // 16, w // 16).contiguous()

    def _pack_latents(self, latents, batch_size, num_channels_latents, height, width):
        return latents.reshape(batch_size, num_channels_latents, height * width).transpose(1, 2)


def _condition(pipe, tmp_path, *, prompt="Follow the red guide.", failed=False):
    from src.pose_control.qwen21_semantic_rl.conditioning import encode_condition

    images = {"source": Image.new("RGB", (32, 64), "white"),
              "pose": Image.new("RGB", (64, 64), "black")}
    if failed:
        images["failed"] = Image.new("RGB", (64, 64), "red")
    for role, image in images.items():
        image.save(tmp_path / f"{role}.png")
    return encode_condition(
        pipe, prompt, {role: tmp_path / f"{role}.png" for role in images},
        target_hw=(64, 64), base_sha256="a" * 64,
    )


def test_condition_order_and_scope_of_output_gradient(tmp_path):
    from src.pose_control.qwen21_semantic_rl.conditioning import predict_velocity

    pipe = TinyPipeline()
    condition = _condition(pipe, tmp_path, failed=True)
    assert condition.roles == ("source", "pose", "failed")
    assert condition.reference_token_hws == ((4, 2), (4, 4), (4, 4))
    assert condition.reference_latents.shape == (1, 40, 64)

    target = torch.ones(1, 16, 64, requires_grad=True)
    predicted = predict_velocity(pipe.transformer, condition, target, 500.0)
    assert pipe.transformer.inputs["img_shapes"] == [[(1, 4, 2), (1, 4, 4), (1, 4, 4), (1, 4, 4)]]
    assert pipe.transformer.inputs["img_mask"][0, -4:].all()
    assert pipe.transformer.inputs["timestep"].item() == 0.5
    assert predicted.shape == target.shape
    predicted.sum().backward()
    assert not pipe.transformer.prediction.grad[:, :-16].any()
    assert pipe.transformer.prediction.grad[:, -16:].eq(1).all()


def test_condition_hash_binds_exact_prompt_and_rejects_wrong_slots(tmp_path):
    pipe = TinyPipeline()
    original = _condition(pipe, tmp_path)
    assert original.condition_sha256 == _condition(pipe, tmp_path).condition_sha256
    assert original.condition_sha256 != _condition(pipe, tmp_path, prompt="Different text").condition_sha256
    pipe.encode_prompt = lambda *args, **kwargs: (torch.zeros(1, 7, 5), None, torch.zeros(1, 7).bool())
    with pytest.raises(ValueError, match="vision slots"):
        _condition(pipe, tmp_path)


def test_cycle_and_multi_sde_settings():
    from src.pose_control.qwen21_semantic_rl.sampler import choose_sde_steps

    assert choose_sde_steps([1, 2, 3], "cycle", 4) == (2,)
    assert choose_sde_steps([1, 2, 3], "multi", 4) == (1, 2, 3)
    with pytest.raises(ValueError):
        choose_sde_steps([1, 1], "multi", 0)


def test_sampler_replay_rejects_stale_or_changed_condition(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import sampler
    from src.pose_control.qwen21_semantic_rl.flow_sde import token_replay_parity_error

    class Euler:
        config = {"stochastic_sampling": False}
        timesteps = torch.tensor([1000., 600., 300.])
        sigmas = torch.tensor([1., .6, .3, 0.])

        def __init__(self):
            self.index = 0

        def step(self, velocity, t, latent, *, return_dict):
            assert self.timesteps[self.index] == t
            self.index += 1
            return (latent + velocity * (self.sigmas[self.index] - self.sigmas[self.index - 1]),)

    monkeypatch.setattr(sampler, "prepare_schedule", lambda *_a, **_kw: (Euler(), 0.5))
    pipe = TinyPipeline()
    condition = _condition(pipe, tmp_path)
    args = dict(seed=9, steps=3, policy_version="policy-0")
    ode = sampler.sample_candidate(pipe, condition, **args)
    sample = sampler.sample_candidate(pipe, condition, **args, sde_steps=(1,), save_all_step_latents=True)

    assert not ode.replay and len(sample.replay) == 1 and len(sample.step_latents) == 4
    assert ode.initial_noise_sha256 == sample.initial_noise_sha256
    assert not torch.equal(ode.final_latent, sample.final_latent)
    row = sample.replay[0]
    current, _, _ = sampler.replay_transition(pipe.transformer, condition, row, "policy-0", noise_level=0.7)
    assert token_replay_parity_error(current, row.old_log_prob_tokens) <= 1e-4
    with pytest.raises(ValueError, match="policy"):
        sampler.replay_transition(pipe.transformer, condition, row, "policy-1", noise_level=0.7)
    corrected = _condition(pipe, tmp_path, prompt="A correction")
    with pytest.raises(ValueError, match="condition"):
        sampler.replay_transition(pipe.transformer, corrected, row, "policy-0", noise_level=0.7)
    with pytest.raises(ValueError, match="noise"):
        sampler.replay_transition(pipe.transformer, condition, row, "policy-0", noise_level=1.0)

    sampler.save_rollout(tmp_path / "rollout", Image.new("RGB", (64, 64)), sample, condition)
    saved = json.loads((tmp_path / "rollout" / "rollout.json").read_text())
    assert saved["condition"]["condition_sha256"] == condition.condition_sha256
    assert len(saved["image"]["sha256"]) == len(saved["trajectory"]["sha256"]) == 64
    with pytest.raises(FileExistsError):
        sampler.save_rollout(tmp_path / "rollout", Image.new("RGB", (64, 64)), sample, condition)
    condition.reference_latents.zero_()
    with pytest.raises(ValueError, match="condition"):
        sampler.replay_transition(pipe.transformer, condition, row, "policy-0", noise_level=0.7)
