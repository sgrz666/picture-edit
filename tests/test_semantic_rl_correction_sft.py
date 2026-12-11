from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl.config import SFTConfigSpec, load_config, sha256_bytes
from tests.test_semantic_rl_correction_data import _row
from tests.test_semantic_rl_rollout import TinyPipeline


def test_flow_matching_loss_uses_only_y1_target_tokens(tmp_path):
    from src.pose_control.qwen21_semantic_rl.sft import prepare_sft_example, sft_training_loss

    row = _row(tmp_path)
    pipe = TinyPipeline()
    example = prepare_sft_example(pipe, row, base_sha256="a" * 64, mode="feedback_free")
    rng = torch.Generator().manual_seed(19)
    sigma = torch.rand((), generator=rng)
    noise = torch.randn(example.target_latent.shape, generator=rng)
    clean = example.target_latent.float()
    noisy = (1 - sigma) * clean + sigma * noise
    target_velocity = noise - clean
    loss = sft_training_loss(pipe.transformer, example, cfg=SFTConfigSpec(weighting="uniform"),
                             generator=torch.Generator().manual_seed(19))

    torch.testing.assert_close(pipe.transformer.inputs["hidden_states"][:, -8:], noisy)
    assert pipe.transformer.inputs["timestep"].item() == pytest.approx(sigma.item())
    torch.testing.assert_close(loss, (0.125 * noisy - target_velocity).square().mean())
    loss.backward()
    assert not pipe.transformer.prediction.grad[:, :-8].any()
    assert pipe.transformer.prediction.grad[:, -8:].abs().sum() > 0
    assert tuple(example.target_latent.shape) == (1, 8, 64) and not example.target_latent.requires_grad


def test_feedback_condition_uses_y0_only_in_mode_a(tmp_path):
    from src.pose_control.qwen21_semantic_rl.sft import prepare_sft_example

    row = _row(tmp_path)
    pipe = TinyPipeline()
    a = prepare_sft_example(pipe, row, base_sha256="a" * 64, mode="feedback_conditioned")
    b = prepare_sft_example(pipe, row, base_sha256="a" * 64, mode="feedback_free")

    assert a.condition.roles == ("source", "pose", "failed")
    assert a.condition.prompt == row["original_prompt"] + "\n\n" + row["correction_prompt"]
    assert b.condition.roles == ("source", "pose")
    assert b.condition.prompt == row["original_prompt"]
    assert a.condition.condition_sha256 != b.condition.condition_sha256
    assert torch.equal(a.target_latent, b.target_latent)
    assert torch.equal(a.region_masks["hands"], a.error_mask)


@pytest.mark.parametrize("weighting, expected", [
    ("uniform", 15 / 4),
    ("pixel_weight", 16 / 5),
    ("error_adaptive", 16.75 / 5.75),
    ("region_balanced_v1", (0.1 * (14 / 3) + 0.35 * 1 + 0.2 * 9) / 0.65),
])
def test_weighting_uses_independent_regions_and_global_non_error(weighting, expected):
    from src.pose_control.qwen21_semantic_rl.sft import _weighted_loss

    example = SimpleNamespace(error_mask=torch.tensor([1., 0., 0., 0.]), severity=0.75,
                              region_masks={"hands": torch.tensor([1., 0., 0., 0.]),
                                            "face": torch.tensor([0., 0., 0., 1.])})
    loss = _weighted_loss(torch.tensor([1., 2., 3., 9.]), example, SFTConfigSpec(weighting=weighting))
    assert loss.item() == pytest.approx(expected)


def test_prepare_sft_rejects_unpassed_gate_and_changed_y1(tmp_path):
    from src.pose_control.qwen21_semantic_rl.sft import prepare_sft_example

    row = _row(tmp_path)
    pipe = TinyPipeline()
    with pytest.raises(ValueError, match="gate"):
        prepare_sft_example(pipe, {**row, "gate": {"passed": False}}, base_sha256="a" * 64, mode="feedback_free")
    Image.new("RGB", (64, 32), "red").save(row["corrected"]["path"])
    with pytest.raises(ValueError, match="corrected.*SHA256"):
        prepare_sft_example(pipe, row, base_sha256="a" * 64, mode="feedback_free")


def test_sft_runner_reloads_checkpoint_before_feedback_free_smoke(tmp_path, monkeypatch):
    from src.pose_control.qwen21_semantic_rl import sft
    from src.pose_control.qwen21_semantic_rl.correction_data import write_correction_data
    from tests.test_semantic_rl_rollout import TinyTransformer

    class Policy(TinyTransformer):
        def __init__(self):
            super().__init__()
            self.scale.requires_grad_(False)
            self.projection = torch.nn.Module()
            self.projection.lora_A = torch.nn.ModuleDict({"semantic_rl": torch.nn.Linear(64, 2, bias=False)})
            self.projection.lora_B = torch.nn.ModuleDict({"semantic_rl": torch.nn.Linear(2, 64, bias=False)})

        def forward(self, **inputs):
            base = super().forward(**inputs)[0]
            features = torch.cat((base.new_zeros(1, base.size(1) - inputs["hidden_states"].size(1), 64),
                                  inputs["hidden_states"]), dim=1)
            return (base + self.projection.lora_B["semantic_rl"](self.projection.lora_A["semantic_rl"](features)),)

    pipe = TinyPipeline()
    pipe.transformer = Policy()
    pipe.text_encoder.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    cfg = load_config()
    cfg.rl.gradient_checkpointing = False
    parent = tmp_path / "parent.safetensors"
    parent.write_bytes(b"test parent")
    cfg.lora.init_from, cfg.lora.init_sha256 = str(parent), sha256_bytes(parent.read_bytes())
    monkeypatch.setattr(sft, "load_pipeline", lambda cfg, device, train_lora: (pipe, cfg.base_manifest_sha256, "init", {}))
    reloaded = []
    restore = sft.load_checkpoint

    def checked_reload(*args, **kwargs):
        record = restore(*args, **kwargs)
        reloaded.append(record["policy_version"])
        return record

    def smoke(pipe, condition, *, seed, steps, policy_version):
        assert policy_version in reloaded and not pipe.transformer.training
        assert condition.roles == ("source", "pose") and steps == 6
        return SimpleNamespace(replay=(), final_latent=None, schedule={"steps": steps}, initial_noise_sha256="f" * 64)

    monkeypatch.setattr(sft, "load_checkpoint", checked_reload)
    monkeypatch.setattr(sft, "sample_candidate", smoke)
    monkeypatch.setattr(sft, "decode_latent", lambda pipe, latent, hw: Image.new("RGB", hw[::-1]))
    dataset = tmp_path / "corrections.jsonl"
    write_correction_data(dataset, [_row(tmp_path)])
    output = tmp_path / "sft"

    report = sft.run_correction_sft(cfg, dataset=dataset, output=output, device="cpu", steps=1)

    assert report["checkpoint"]["reloaded"] and report["frozen_unchanged"]
    assert report["parent"]["sha256"] == cfg.lora.init_sha256
    assert report["initial_lora_digest"] != report["final_lora_digest"]
    assert report["optimizer_updates"][0]["gradient_norm"] > 0
    assert (output / report["checkpoint"]["path"] / ".commit.json").is_file()
    assert sha256_bytes((output / "smoke.png").read_bytes()) == report["smoke"]["image"]["sha256"]
