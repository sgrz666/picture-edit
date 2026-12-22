"""Static V2, one single_2ref sample per forward. No Native control runtime."""

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from assets import DATA, MODEL, ARC, PINS, read, verify, require, digest
from src.data.canvas_contract import CanvasSpec
from src.pose_control.contact_hand_adapter.integration import _target_positions
from src.pose_control.faceid_v2.adapter import StaticFaceID, StaticWriter
from src.pose_control.native_faceid.contracts import FaceIDConfig
from src.pose_control.native_faceid.routing import build_faceid_routing_from_native
from src.pose_control.qwen21_full.native_full_assets import read_record
from src.pose_control.qwen21_full.native_local_condition import LOCAL_SCHEMA
from src.pose_control.qwen21_full.native_v5.conditioning import reference_inputs
from src.pose_control.qwen21_full.native_v5.losses import decode_qwen64, frozen_evaluators, _feature
from src.pose_control.qwen21_full.face_loss_alignment import build_arcface_alignment_grid, align_face_rgb
from third_party.faceid_v2.schedule import keep_step

INIT_SHA = "211b00f7ccd5612d5005a2255364ac3d6cc386614ab0ce16d80ef460433bdb0d"


def frame(index, ref):
    entry = index[Path(ref["path"]).stem]
    require(entry["valid"] and entry["rgb_sha256"] == ref["sha256"], ref)
    return entry


def sample(row, train=True):
    v = read(verify(row["v4_manifest"]))
    spec = read(verify(row["qwen_condition"]))
    can = CanvasSpec.from_record(spec["images"][1]["canvas"])
    from src.pose_control.qwen21_full.native_v6.conditioning import bind_pair_provenance
    for image in spec["images"]:
        canvas = CanvasSpec.from_record(image["canvas"])
        require(canvas.policy == "native_pad" and canvas.resized_hw == canvas.original_hw, "Rebuild resized caches")
    pair = torch.load(verify(row["qwen_cache"]), map_location="cpu", weights_only=False)
    require(
        pair["qwen_condition_profile"] == "single_2ref"
        and spec["pair_id"] == v["pair_id"] == row["pair_id"]
        and spec["images"][1]["role"] == "target_pose"
        and spec["target_canvas_id"] == can.fingerprint()
        and spec["images"][0]["file"]["sha256"] == v["source_rgb"]["sha256"]
        and list(pair["reference_sha256s"]) == [im["file"]["sha256"] for im in spec["images"]]
        and pair["prompt_sha256"] == spec["prompt"]["sha256"],
        row["pair_id"],
    )
    pair = bind_pair_provenance(pair, spec, condition_sha256=row["qwen_condition"]["sha256"])
    if not train:
        pair.pop("target_latent", None)
    hw = tuple(pair["target_token_hw"])
    require(hw == tuple(can.token_hw), hw)
    local = read_record(v["local"], schema=LOCAL_SCHEMA).validate()
    require(local.metadata[0]["target_canvas_id"] == can.fingerprint(), "wrong face canvas")
    cov = can.token_valid_coverage().reshape(1, -1)
    cfg = FaceIDConfig()

    def mask(config):
        return build_faceid_routing_from_native(
            local, token_hw=hw, valid_mask=cov, config=config
        ).person_weights[:, 0]

    fid = torch.load(verify(row["faceid_cache"]), map_location="cpu", weights_only=True)
    require(
        fid["valid"] and fid.get("rgb_sha256", fid.get("source_sha256")) == v["source_rgb"]["sha256"],
        "source identity cache",
    )
    data = dict(
        pair=pair,
        v=v,
        hw=hw,
        can=can,
        cov=cov,
        roi=mask(cfg),
        identity=fid["global_id"].reshape(1, 512),
        local=fid["local_features"].reshape(1, 49, 512),
        key=row["pair_id"],
        note=row["note_id"],
        box=local.face_boxes[0, 0].tolist(),
    )
    if train:
        data["loss_roi"] = mask(replace(cfg, mask_feather_kernel=1))
        require(data["loss_roi"].sum() > 0, data["key"])
    return data


def to_device(data, device):
    def move(x):
        return x.to(device) if torch.is_tensor(x) else x

    result = {k: move(v) for k, v in data.items()}
    result["pair"] = {k: move(v) for k, v in data["pair"].items()}
    return result


def init_adapter(root):
    path = root / "init.pt"
    require(digest(path) == INIT_SHA, path)
    adapter = StaticFaceID()
    state = torch.load(path, weights_only=True, map_location="cpu")
    adapter.load_state_dict(state, strict=True)
    require(all(torch.equal(t, state[k]) for k, t in adapter.state_dict().items()), "readback")
    return adapter


class Engine:
    def __init__(self, root, device="cuda", training=True):
        from diffusers import QwenImage21Pipeline

        self.device = device
        self.adapter = init_adapter(root).to(device)
        self.pipe = QwenImage21Pipeline.from_pretrained(
            str(MODEL), text_encoder=None, dtype=torch.bfloat16, local_files_only=True
        )
        self.model = self.pipe.transformer.requires_grad_(False).eval().to(device)
        self.vae = self.pipe.vae.requires_grad_(False).eval().to(device)
        self.writer = None
        if training:
            self.arc = frozen_evaluators(ARC, None, device=device, sha=(PINS[ARC], None))[0]
            self.frames = read(DATA / "frame_faceid_index.json")
            self.source_cache = {}

    def install(self):
        self.writer = StaticWriter(self.model, self.adapter.config)
        self.model.enable_gradient_checkpointing(gradient_checkpointing_func=self.writer.checkpoint)

    def writes(self, d):
        return self.adapter(d["identity"], d["local"], d["roi"], d["hw"])

    def predict(self, d, x, sigma, writes, gain=1.0):
        from contextlib import nullcontext

        t = x.new_tensor([sigma])
        values = reference_inputs(d["pair"], x, t)
        scope = nullcontext()
        if writes is not None:
            pos = _target_positions(self.model, values, d["hw"])
            scope = self.writer.bind(writes, pos, sigma, gain)
        with scope, torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            return self.model(**values)[0][:, -math.prod(d["hw"]) :]

    @torch.no_grad()
    def source(self, ref):
        key = ref["sha256"]
        if key not in self.source_cache:
            meta = frame(self.frames, ref)
            with Image.open(verify(ref)) as im:
                rgb = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None]
            require(list(rgb.shape[-2:]) == meta["original_hw"], key)
            grid = build_arcface_alignment_grid(
                torch.tensor([meta["landmarks5"]], dtype=torch.float32), rgb.shape[-2:]
            )
            crop = align_face_rgb(rgb.float() / 255, grid=grid).to(self.device)
            self.source_cache[key] = _feature(self.arc, crop * 2 - 1).detach()
        return self.source_cache[key]

    def id_loss(self, d, clean):
        can = d["can"]
        target = frame(self.frames, d["v"]["target_rgb"])
        require(tuple(target["original_hw"]) == tuple(can.original_hw), d["key"])
        points = torch.tensor([target["landmarks5"]], dtype=torch.float32) * torch.tensor(
            can.scale_xy
        ) + torch.tensor(can.offset_xy)
        grid = build_arcface_alignment_grid(points, can.canvas_hw, device=self.device)
        rgb = decode_qwen64(self.pipe, clean, can.canvas_hw)
        pred = _feature(self.arc, align_face_rgb(rgb, grid=grid) * 2 - 1)
        ref = self.source(d["v"]["source_rgb"])
        return (1 - F.cosine_similarity(pred, ref)).mean()

    def objective(self, d, sigma, noise, use_id):
        pair = d["pair"]
        target = pair["target_latent"].float()
        mixed = (1 - sigma) * target + sigma * noise
        writes = self.writes(d)
        pred = self.predict(d, mixed.to(pair["prompt_embeds"].dtype), sigma, writes).float()
        error = (pred - (noise - target)).square().mean(-1)

        def avg(mask):
            return (error * mask).sum() / mask.sum().clamp_min(1.0e-6)

        global_fm, face_fm = avg(d["cov"]), avg(d["loss_roi"])
        identity = self.id_loss(d, mixed - sigma * pred) if use_id else None
        return global_fm, face_fm, identity

    @torch.no_grad()
    def generate(self, d, gain, seed=42, steps=40, trace=None):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

        th, tw = d["hw"]
        dtype = d["pair"]["prompt_embeds"].dtype
        generator = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn((1, 1, 64, th, tw), device=self.device, dtype=dtype, generator=generator)
        latent = self.pipe._pack_latents(noise, 1, 64, th, tw)
        sched = FlowMatchEulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        cfg = sched.config
        mu = calculate_shift(
            th * tw,
            cfg.get("base_image_seq_len", 256),
            cfg.get("max_image_seq_len", 4096),
            cfg.get("base_shift", 0.5),
            cfg.get("max_shift", 1.15),
        )
        ts, _ = retrieve_timesteps(
            sched, steps, self.device, sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=mu
        )
        sched.set_begin_index(0)
        writes = self.writes(d) if gain and d["roi"].sum() > 0 else None
        for i, t in enumerate(ts):
            sigma = float(t) / 1000
            vel = self.predict(d, latent, sigma, writes, gain * keep_step(i, steps))
            if trace is not None:
                trace.append(vel.cpu())
            latent = sched.step(vel, t, latent, return_dict=False)[0].to(dtype)
        pixels = decode_qwen64(self.pipe, latent, d["can"].canvas_hw)
        image = Image.fromarray((pixels[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        return d["can"].unpad(image)
