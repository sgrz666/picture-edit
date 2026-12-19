"""Unit tests for native PyTorch LanPaint and Interaction-aware Local Refiner."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.pose_control.qwen21_semantic_rl import lanpaint as lp
from src.pose_control.qwen21_semantic_rl import local_refiner as lr


class _MockScheduler:
    def __init__(self, steps: int):
        sigmas = np.linspace(1.0, 1.0 / steps, steps, dtype=np.float32)
        self.sigmas = torch.tensor([*sigmas.tolist(), 0.0], dtype=torch.float32)
        self.timesteps = torch.tensor((sigmas * 1000.0).tolist(), dtype=torch.float32)
        self.config = {"stochastic_sampling": False}


class _MockTransformer(torch.nn.Module):
    """Deterministic linear velocity model recording call counts for CFG & BiG checks."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.calls: list[tuple[float, float]] = []

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask=None,
        img_shapes=None,
        img_mask=None,
        return_dict: bool = False,
    ):
        prompt_bias = float(encoder_hidden_states.float().mean().item())
        self.calls.append((float(timestep.item()), prompt_bias))
        # Velocity drives toward prompt_bias * 0.25 with simple shrinkage.
        out = hidden_states * 0.5 - prompt_bias * 0.25
        return (out,)


class _MockVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(
            latents_mean=[0.0] * 64,
            latents_std=[1.0] * 64,
        )

    def decode(self, latents: torch.Tensor, return_dict: bool = False):
        # Map [1, 64, 1, H/16, W/16] -> [1, 3, 1, H, W] in [-1, 1]
        _, _, _, th, tw = latents.shape
        rgb = latents[:, :3, 0].clamp(-1.0, 1.0)
        up = torch.nn.functional.interpolate(rgb, size=(th * 16, tw * 16), mode="nearest")
        return (up.unsqueeze(2),)


class _MockImageProcessor:
    def preprocess(self, image: Image.Image, width: int, height: int) -> torch.Tensor:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    def postprocess(self, pixels: torch.Tensor, output_type: str = "pil"):
        arr = ((pixels[0].detach().cpu().clamp(-1, 1) + 1.0) * 127.5).round().byte().permute(1, 2, 0).numpy()
        return [Image.fromarray(arr, mode="RGB")]


class _MockPipe:
    def __init__(self):
        self.vae_scale_factor = 16
        self.latent_channels = 64
        self.transformer = _MockTransformer()
        self.text_encoder = torch.nn.Linear(1, 1)
        self.vae = _MockVAE()
        self.image_processor = _MockImageProcessor()

    def encode_prompt(self, prompt: str, image: list[Image.Image], device):
        val = 1.0 if prompt.strip() else 0.0
        spans = [im.height // 16 * im.width // 16 // 4 for im in image]
        total_slots = sum(spans)
        # Interleave 1 text token between each image span so image_slot_spans detects distinct spans.
        mask_parts = [torch.zeros(2, dtype=torch.bool)]
        for s in spans:
            mask_parts.append(torch.ones(s, dtype=torch.bool))
            mask_parts.append(torch.zeros(1, dtype=torch.bool))
        ref_mask = torch.cat(mask_parts).unsqueeze(0).to(device)
        embeds = torch.full((1, ref_mask.size(1), 8), val, dtype=torch.float32, device=device)
        prompt_mask = torch.ones((1, ref_mask.size(1)), dtype=torch.bool, device=device)
        return embeds, prompt_mask, ref_mask

    def _encode_vae_image(self, value: torch.Tensor, generator):
        # value: [1, 3, 1, H, W] -> [1, 64, 1, H/16, W/16]
        pooled = torch.nn.functional.avg_pool2d(value[:, :, 0], kernel_size=16)
        _, _, th, tw = pooled.shape
        out = torch.zeros((1, 64, 1, th, tw), dtype=value.dtype, device=value.device)
        out[:, :3, 0] = pooled
        return out

    def _pack_latents(self, latents: torch.Tensor, batch: int, channels: int, th: int, tw: int):
        # [1, 1, 64, th, tw] or [1, 64, 1, th, tw] -> [1, th*tw, 64]
        if latents.shape == (batch, 1, channels, th, tw):
            x = latents[:, 0]
        else:
            x = latents[:, :, 0]
        return x.permute(0, 2, 3, 1).reshape(batch, th * tw, channels).contiguous()

    def _unpack_latents(self, latents: torch.Tensor, h: int, w: int, scale: int):
        th, tw = h // scale, w // scale
        return latents.reshape(1, th, tw, 64).permute(0, 3, 1, 2).unsqueeze(2).contiguous()


def _make_synthetic_person(offset_x: float, offset_y: float) -> dict:
    pts = np.zeros((134, 2), dtype=float)
    scores = np.zeros((134,), dtype=float)
    # Body: shoulders(2,5), elbows(3,6), wrists(4,7), neck(1), nose(0)
    body = {
        0: (offset_x, offset_y - 90),
        1: (offset_x, offset_y - 60),
        2: (offset_x - 30, offset_y - 55),
        3: (offset_x - 45, offset_y - 10),
        4: (offset_x - 20, offset_y + 20),  # right wrist
        5: (offset_x + 30, offset_y - 55),
        6: (offset_x + 45, offset_y - 10),
        7: (offset_x + 20, offset_y + 20),  # left wrist
    }
    for idx, (x, y) in body.items():
        pts[idx] = (x, y)
        scores[idx] = 0.9
    # Left hand (92..112) around left wrist; Right hand (113..133) around right wrist
    for start, (wx, wy) in ((92, body[7]), (113, body[4])):
        for j in range(21):
            pts[start + j] = (wx + (j % 5) * 4 - 8, wy + (j // 5) * 5)
            scores[start + j] = 0.9
    return {
        "points": pts.tolist(),
        "scores": scores.tolist(),
        "box_xyxy": [offset_x - 60, offset_y - 110, offset_x + 60, offset_y + 120],
    }


def test_flow_sigma_to_vp_and_effective_steps():
    abt1, scale1 = lp.flow_sigma_to_vp(1.0)
    assert abt1 == pytest.approx(0.0)
    assert scale1 == pytest.approx(1.0)
    assert lp.effective_langevin_steps(5, abt1, steps_remaining=20, early_stop=1, min_step_frac=1.0) == 0

    abt_mid, scale_mid = lp.flow_sigma_to_vp(0.5)
    assert abt_mid == pytest.approx(0.5)
    assert scale_mid == pytest.approx(np.sqrt(2.0))
    assert lp.effective_langevin_steps(5, abt_mid, steps_remaining=10, early_stop=1, min_step_frac=1.0) in (2, 3)

    # Early stop skips inner Langevin on final step.
    assert lp.effective_langevin_steps(5, 0.2, steps_remaining=1, early_stop=1, min_step_frac=1.0) == 0


def test_lanpaint_preserves_known_region_and_edits_masked_region(monkeypatch):
    pipe = _MockPipe()
    monkeypatch.setattr(lp, "prepare_schedule", lambda _p, _t, steps, _d, sigmas=None: (_MockScheduler(steps), 0.5))

    y0 = Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8), mode="RGB")
    pose = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8), mode="RGB")

    cond = lp.encode_local_refiner_condition(
        pipe,
        "Refine the hand.",
        {"canvas": y0, "pose": pose},
        canvas_role="canvas",
        target_hw=(64, 64),
        base_sha256="0" * 64,
        need_negative=True,
        negative_prompt="",
    )

    # Case 1: edit_mask = all zeros -> known_mask = all ones -> latent exact match to y_latent.
    zero_mask = torch.zeros((64, 64), dtype=torch.float32)
    cfg_no_cfg = lp.LanPaintConfig(steps=4, lanpaint_steps=2, true_cfg_scale=1.0, prompt_mode="image_first")
    _, trace_keep = lp.sample_lanpaint(pipe, cond, zero_mask, seed=42, cfg=cfg_no_cfg)
    assert trace_keep["edit_tokens"] == 0
    assert trace_keep["known_tokens"] == 16
    assert trace_keep["max_known_latent_error"] == 0.0

    # Case 2: half-edited mask with CFG=4.0 -> known tokens strictly preserved, uncond calls invoked.
    pipe.transformer.calls.clear()
    half_mask = torch.zeros((64, 64), dtype=torch.float32)
    half_mask[:32, :32] = 1.0  # 4 of 16 tokens edited
    cfg_4 = lp.LanPaintConfig(steps=4, lanpaint_steps=2, true_cfg_scale=4.0, prompt_mode="image_first")
    out_img, trace_half = lp.sample_lanpaint(pipe, cond, half_mask, seed=42, cfg=cfg_4)
    assert out_img.size == (64, 64)
    assert trace_half["edit_tokens"] == 4
    assert trace_half["known_tokens"] == 12
    assert trace_half["max_known_latent_error"] == 0.0
    assert trace_half["total_inner_steps"] > 0
    # Verify both cond (bias=1.0) and uncond (bias=0.0) were evaluated.
    biases = {b for _, b in pipe.transformer.calls}
    assert biases == {0.0, 1.0}


def test_sdpose_regions_crop_render_and_zero_outside_stitch_drift():
    canvas_hw = (512, 512)
    p1 = _make_synthetic_person(200.0, 260.0)
    p2 = _make_synthetic_person(270.0, 260.0)  # p1 left wrist (220,280) near p2 right wrist (250,280)

    single_spec, joint_spec = lr.build_regions_from_sdpose([p2, p1], canvas_hw)
    assert not single_spec.joint_refinement
    assert joint_spec.joint_refinement
    assert len(joint_spec.participants) == 2
    assert joint_spec.interaction_type == "hand_contact"

    # Joint edit box must be at least as wide as single edit box and enclosed by its context box.
    je = joint_spec.edit_bbox_xyxy
    jc = joint_spec.context_bbox_xyxy
    assert jc[0] <= je[0] and jc[1] <= je[1] and jc[2] >= je[2] and jc[3] >= je[3]

    # Crop & upscale + local high-res pose render.
    rng = np.random.default_rng(7)
    y0_arr = rng.integers(20, 230, size=(512, 512, 3), dtype=np.uint8)
    y0 = Image.fromarray(y0_arr, mode="RGB")
    edit_mask = lr.make_box_mask(canvas_hw, joint_spec.edit_bbox_xyxy)
    bundle = lr.crop_and_upscale(y0, joint_spec.context_bbox_xyxy, edit_mask, target_hw=(768, 768))
    assert bundle.local_y0.size == (768, 768)
    assert bundle.upscaled_edit_token_area > bundle.orig_edit_token_area

    local_pose = lr.render_local_pose_crop([p1, p2], canvas_hw, bundle.context_bbox_xyxy, (768, 768))
    assert local_pose.size == (768, 768)
    assert np.asarray(local_pose).sum() > 0  # non-empty rendered skeleton

    # Stitch back a completely distinct local patch and verify strict 0 outside-mask drift.
    fake_y1 = Image.fromarray(np.full((768, 768, 3), 255, dtype=np.uint8), mode="RGB")
    stitched, soft_mask, stats = lr.stitch_back(
        y0, fake_y1, bundle.context_bbox_xyxy, edit_mask, blend_overlap=13
    )
    assert stitched.size == (512, 512)
    assert stats["max_outside_abs_diff"] == 0
    assert stats["mean_inside_abs_diff"] > 10.0
    out_arr = np.asarray(stitched)
    outside = soft_mask.numpy() == 0.0
    assert np.array_equal(out_arr[outside], y0_arr[outside])


def test_refine_region_end_to_end_arms_abcd(monkeypatch):
    pipe = _MockPipe()
    monkeypatch.setattr(lp, "prepare_schedule", lambda _p, _t, steps, _d, sigmas=None: (_MockScheduler(steps), 0.5))

    canvas_hw = (256, 256)
    p1 = _make_synthetic_person(100.0, 130.0)
    p2 = _make_synthetic_person(155.0, 130.0)
    single_spec, joint_spec = lr.build_regions_from_sdpose([p1, p2], canvas_hw, min_context_px=96)

    y0 = Image.fromarray(np.full((256, 256, 3), 120, dtype=np.uint8), mode="RGB")
    pose = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8), mode="RGB")
    cfg = lp.LanPaintConfig(steps=3, lanpaint_steps=1, true_cfg_scale=1.0)

    for full_mode, spec in ((True, single_spec), (True, joint_spec), (False, single_spec), (False, joint_spec)):
        img, meta = lr.refine_region(
            pipe,
            y0_image=y0,
            full_pose_image=pose,
            target_people=[p1, p2],
            original_prompt="Two people holding hands.",
            region_spec=spec,
            base_sha256="0" * 64,
            seed=123,
            full_canvas_mode=full_mode,
            target_crop_hw=(128, 128),
            lanpaint_cfg=cfg,
        )
        assert img.size == (256, 256)
        assert meta["stitch"]["max_outside_abs_diff"] == 0
        assert meta["sampler_trace"]["max_known_latent_error"] == 0.0
