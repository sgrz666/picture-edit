"""Standalone rectified-flow training and optional differentiable RGB supervision."""

from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch
from PIL import Image
from torch.nn import functional as F

from src.pose_edit.common import sha256_file

from .augmentation import distort_source_context, swap_condition_people, swap_hand_slots
from .conditions import HandCondition, verify_appearance_sources
from .geometry import pixel_geometry
from .integration import bind_hand_condition
from .objectives import (IMAGE_OBJECTIVES, POSE_OBJECTIVES, RGB_OBJECTIVES, check_output_gradients, eligible_output_labels,
                         image_objective_data, output_supervision, pose_output_labels)
from .runtime import load_condition, make_local_plan, qwen_reference_resolution, qwen_reference_size


REGION_WEIGHTS = {"contact": 4., "hand": 3., "wrist": 1.5, "other": .5}
LOCAL_CONTEXT_KINDS = ("source", "coarse", "synthetic")


@dataclass(frozen=True)
class FlowBatch:
    condition: HandCondition
    target: torch.Tensor  # [1,N_target,64], supervision only
    references: torch.Tensor  # [1,N_reference,64]
    prompt_embeds: torch.Tensor
    prompt_mask: torch.Tensor | None
    img_mask: torch.Tensor
    img_shapes: tuple[tuple[int, int, int], ...]
    source_hashes: tuple[str, ...] = ()


FEATURE_CACHE_SCHEMA = "contact_hand_feature_cache_v1"


def feature_cache_key(*, base_sha, source_hashes, context_sha, target_sha, prompt, canvas_sha, synthetic_seed,
                      code_sha, transformer_sha, pipeline_sha, dtype, device):
    metadata = dict(base_sha=base_sha, source_hashes=tuple(source_hashes), context_sha=context_sha,
                    target_sha=target_sha, prompt=prompt, canvas_sha=canvas_sha, synthetic_seed=synthetic_seed,
                    code_sha=code_sha, transformer_sha=transformer_sha, pipeline_sha=pipeline_sha,
                    dtype=dtype, device=device)
    payload = json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def save_feature_batch(root, key, batch, metadata):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.pt"
    if path.exists():
        raise FileExistsError(path)
    record = {"schema": FEATURE_CACHE_SCHEMA, "key": key, "metadata": metadata, "batch": {
        "target": batch.target.detach().cpu(), "references": batch.references.detach().cpu(),
        "prompt_embeds": batch.prompt_embeds.detach().cpu(),
        "prompt_mask": None if batch.prompt_mask is None else batch.prompt_mask.detach().cpu(),
        "img_mask": batch.img_mask.detach().cpu(), "img_shapes": tuple(batch.img_shapes),
        "source_hashes": tuple(batch.source_hashes),
    }}
    with tempfile.NamedTemporaryFile(dir=root, prefix=".hand-feature-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(record, handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink()
            raise
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()
    return path


def load_feature_batch(path, key, metadata, condition):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(record, dict) or record.get("schema") != FEATURE_CACHE_SCHEMA
            or record.get("key") != key or record.get("metadata") != metadata):
        raise ValueError("Feature cache metadata does not match the requested batch")
    data = record["batch"]
    return FlowBatch(condition, data["target"], data["references"], data["prompt_embeds"],
                     data["prompt_mask"], data["img_mask"], tuple(data["img_shapes"]),
                     tuple(data["source_hashes"]))


@dataclass(frozen=True)
class RegionSupervision:
    hands: torch.Tensor  # [4,H,W], target hand instances
    wrists: torch.Tensor | None = None  # [4,H,W]
    contacts: torch.Tensor | None = None  # [num_contact_pairs,H,W], only confirmed positives


@dataclass(frozen=True)
class TrainingPair:
    condition: HandCondition
    references: tuple[Image.Image, ...]
    target: Image.Image
    prompt: str
    regions: RegionSupervision
    rgb_labels: dict | None
    source_hashes: tuple[str, ...]
    context_kind: str | None = None
    cache_binding: tuple[str, str | None, int | None] | None = None
    person_swap_status: str = "not_requested"


def swap_training_pair(pair, *, prompt_safe=None, swapped_prompt=None):
    """Swap actor slots and ordered identities, keeping uncertain supervision intact."""
    if pair.rgb_labels:
        return replace(pair, person_swap_status="rgb_labels")
    if prompt_safe is False:
        return replace(pair, person_swap_status="ordered_prompt")
    condition = pair.condition
    people = sum(actor is not None for actor in condition.person_ids)
    if not people:
        return replace(pair, person_swap_status="no_actor")
    independent = not condition.shared_appearance_source and len(pair.source_hashes) >= 2
    # An existing B-only pack can explicitly bind its crop to reference two.
    sole_b_uses_second = (people == 1 and condition.person_ids[0] is None
                          and condition.appearance_valid is not None and condition.appearance_valid[2:].any())
    reorder = independent and (people == 2 or sole_b_uses_second)
    if reorder and prompt_safe is not True and swapped_prompt is None:
        return replace(pair, person_swap_status="ordered_prompt")
    if any(value is not None and value.shape[0] != 4 for value in (pair.regions.hands, pair.regions.wrists)):
        return replace(pair, person_swap_status="region_layout")
    references, source_hashes = pair.references, pair.source_hashes
    if reorder:
        references = (references[1], references[0], *references[2:])
        source_hashes = (source_hashes[1], source_hashes[0], *source_hashes[2:])
    condition = swap_condition_people(condition, shared_appearance_source=people == 1 or not independent)
    verify_appearance_sources(condition, source_hashes)
    regions = replace(pair.regions, hands=swap_hand_slots(pair.regions.hands),
                      wrists=swap_hand_slots(pair.regions.wrists))
    return replace(pair, condition=condition, references=references, source_hashes=source_hashes,
                   prompt=pair.prompt if swapped_prompt is None else swapped_prompt, regions=regions,
                   person_swap_status="swapped")


class LocalContextMixture:
    """Draw an explicit context kind, then a uniform row of that kind."""

    def __init__(self, local_rows, weights):
        self.weights = torch.as_tensor(weights, dtype=torch.float64)
        if (self.weights.shape != (len(LOCAL_CONTEXT_KINDS),) or not torch.isfinite(self.weights).all()
                or (self.weights < 0).any() or not (self.weights > 0).any()):
            raise ValueError("Local context mixing requires three nonnegative weights with a positive total")
        self.weights = self.weights / self.weights.max()
        self.pools = tuple(tuple(row for row in local_rows if row["context_kind"] == kind)
                           for kind in LOCAL_CONTEXT_KINDS)
        for kind, weight, pool in zip(LOCAL_CONTEXT_KINDS, self.weights, self.pools):
            if weight and not pool:
                raise ValueError(f"Local context mix has positive weight but no {kind} rows")

    def sample(self, rng):
        pool = self.pools[int(torch.multinomial(self.weights, 1, generator=rng))]
        return pool[int(torch.randint(len(pool), (), generator=rng))]


def load_manifest(path):
    """Resolve and check every asset before launching a hand training run."""
    path = Path(path).resolve(strict=True)
    records = []
    ids, groups, images, hashes = set(), {}, {}, {}

    def asset(entry):
        location = (path.parent / entry["path"]).resolve(strict=True)
        if location not in hashes:
            hashes[location] = sha256_file(location)
        if hashes[location] != entry["sha256"]:
            raise ValueError(f"Asset SHA256 differs from the hand manifest: {location}")
        return location

    for line_no, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        row = json.loads(text)
        pair_id, group, split, mode = (row[key] for key in ("id", "group", "split", "mode"))
        if (not pair_id or pair_id in ids or not group or split not in ("train", "val", "test")
                or mode not in ("global", "local") or not row["prompt"].strip()):
            raise ValueError(f"Invalid hand manifest row {line_no}")
        ids.add(pair_id)
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Training group crosses splits: {group}")
        refs = row["source_refs"]
        if not refs or len(refs) + (row.get("context") is not None) > 10:
            raise ValueError("Expected 1 to 10 ordered Qwen source/context references")
        if (row.get("context") is not None) != (mode == "local"):
            raise ValueError("Local training requires target-canvas context; global training omits context")
        context_kind = row.get("context_kind")
        support = row.get("current_support")
        legacy_local_crop = mode == "local" and context_kind is None and support is None
        if ((context_kind is not None and context_kind not in LOCAL_CONTEXT_KINDS)
                or (mode == "global" and (context_kind is not None or support is not None))):
            raise ValueError("Local context_kind must be source, coarse or synthetic and applies only to local rows")
        source_hashes = tuple(entry["sha256"] for entry in refs)
        if mode == "local":
            source_context = row["context"]["sha256"] in source_hashes
            if context_kind == "synthetic" and (support is None or not source_context):
                raise ValueError("Synthetic local context requires current_support and context bound to a source reference")
            if context_kind is None:
                context_kind = "source" if source_context else "unspecified"
        prompt_safe, swapped_prompt = row.get("person_swap_safe"), row.get("prompt_on_person_swap")
        if ((prompt_safe is not None and type(prompt_safe) is not bool)
                or (swapped_prompt is not None and
                    (not isinstance(swapped_prompt, str) or not swapped_prompt.strip() or prompt_safe is False))):
            raise ValueError("Invalid person_swap_safe or prompt_on_person_swap in hand manifest")
        inputs = [*refs] if row.get("context") is None else [*refs, row["context"]]
        target_sha = row["target"]["sha256"]
        if any(entry["sha256"] == target_sha for entry in inputs):
            raise ValueError("The target RGB must be separate from all source and context references")
        for entry in [*inputs, row["target"]]:
            if images.setdefault(entry["sha256"], split) != split:
                raise ValueError("A source or target image crosses training splits")
        synthetic_seed = row.get("synthetic_seed")
        if synthetic_seed is not None and type(synthetic_seed) is not int:
            raise ValueError("Synthetic local seed must be an integer")
        record = {**row, "source_refs": tuple(asset(entry) for entry in refs),
                  "source_hashes": source_hashes, "context_kind": context_kind, "legacy_local_crop": legacy_local_crop,
                  "context_sha": row["context"]["sha256"] if row.get("context") is not None else None,
                  "target_sha": target_sha, "synthetic_seed": synthetic_seed}
        for key in ("target", "condition", "source_condition", "context", "current_support", "regions", "rgb_labels"):
            record[key] = asset(row[key]) if row.get(key) is not None else None
        if record["condition"] is None:
            raise ValueError("Every hand pair requires a target geometry pack")
        records.append(record)
    if not records:
        raise ValueError("Hand training manifest is empty")
    return records


def open_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def load_training_pair(record, *, local_size=512, swap_people=False, rng=None, raster_device=None):
    condition = load_condition(record["condition"])
    verify_appearance_sources(condition, record["source_hashes"])
    references = tuple(open_rgb(path) for path in record["source_refs"])
    target = open_rgb(record["target"])
    canvas = condition.canvas
    if target.size != tuple(reversed(canvas.canvas_hw)):
        target = canvas.image(target)
    context_kind = record.get("context_kind")
    if record["mode"] == "local":
        current_support = None
        if record.get("current_support") is not None:
            support_record = torch.load(record["current_support"], map_location="cpu", weights_only=True)
            if (not isinstance(support_record, dict) or support_record.get("canvas_sha") != canvas.fingerprint()
                    or not torch.is_tensor(support_record.get("support"))):
                raise ValueError("Current hand support must be authored in the full target canvas")
            current_support = support_record["support"]
        # Legacy authored masks were fingerprinted before edit-mask dilation changed the crop.
        dilation = record.get("local_dilation", 8)
        if type(dilation) is not int or dilation < 0:
            raise ValueError("Local dilation must be a nonnegative integer")
        crop_options = {"dilation": 0} if record.get("legacy_local_crop") else {"dilation": dilation}
        plan = make_local_plan(condition, size=local_size, slots=record.get("slots"),
                               current_support=current_support, **crop_options)
        condition, target = plan.condition, plan.image(target)
        if record["context"] is not None:
            context = open_rgb(record["context"])
            if context.size != tuple(reversed(canvas.canvas_hw)):
                context = canvas.image(context)
            context = plan.image(context)
            if context_kind == "synthetic":
                if current_support is None:
                    raise ValueError("Synthetic local context requires declared current hand support")
                context = distort_source_context(
                    context, plan, current_support,
                    torch.Generator().manual_seed(record["synthetic_seed"])
                    if record.get("synthetic_seed") is not None
                    else (rng if rng is not None else torch.Generator().manual_seed(0)))
            references += (context,)
    raster_condition = condition if raster_device is None else condition.to(raster_device)
    heatmaps, hands = pixel_geometry(raster_condition)
    if raster_device is not None:
        heatmaps, hands = heatmaps.cpu(), hands.cpu()
    if not hands.any():
        raise ValueError("A hand training row requires usable target hand geometry")
    if record["regions"] is None:
        wrists = wrist_transition(heatmaps, hands)
        regions = RegionSupervision(hands, wrists)
    else:
        region = torch.load(record["regions"], map_location="cpu", weights_only=True)
        if region.pop("canvas_sha", None) != condition.canvas.fingerprint():
            raise ValueError("Loss regions must be authored in the final target canvas")
        regions = RegionSupervision(**region)
    masks = token_regions(condition.canvas, regions, "cpu")
    if not masks["hand"].any() and not masks["contact"].any():
        raise ValueError("A hand training row needs eligible target hand or contact supervision")
    labels = None
    if record["rgb_labels"] is not None:
        labels = torch.load(record["rgb_labels"], map_location="cpu", weights_only=True)
        if not isinstance(labels, dict) or labels.pop("canvas_sha", None) != condition.canvas.fingerprint():
            raise ValueError("RGB supervision must be authored in the final target canvas")
        eligible_output_labels(labels)
    pair = TrainingPair(condition, references, target, record["prompt"], regions, labels, record["source_hashes"],
                        context_kind=context_kind,
                        cache_binding=(record["target_sha"], record.get("context_sha"), record.get("synthetic_seed")))
    if swap_people:
        pair = swap_training_pair(pair, prompt_safe=record.get("person_swap_safe"),
                                  swapped_prompt=record.get("prompt_on_person_swap"))
    return pair


def training_output_data(pair, names):
    """Prepare output losses after any person swap and local crop."""
    derived = pose_output_labels(pair.condition) if any(name in POSE_OBJECTIVES for name in names) else {}
    available = {**derived, **(pair.rgb_labels or {})}
    labels = {name: available[name] for name in names if name in available}
    labels = {name: labels[name] for name in eligible_output_labels(labels)}
    image_data = image_objective_data(pair, names)
    active = (*labels, *(name for name in IMAGE_OBJECTIVES if getattr(image_data, name)))
    return active, labels, image_data


def predict_flow(transformer, batch, sigma, noise, *, prior_strength=None):
    if (sigma.shape != (1,) or not torch.isfinite(sigma).all() or not ((sigma >= 0) & (sigma <= 1)).all()
            or noise.shape != batch.target.shape):
        raise ValueError("Flow step requires a normalized sigma and noise on the target grid")
    time = sigma[:, None, None].float()
    target = batch.target.float()
    noisy = (1 - time) * target + time * noise.float()
    hidden = torch.cat((batch.references, noisy.to(batch.references.dtype)), 1)
    prior_options = {} if prior_strength is None else {"prior_strength": prior_strength}
    with bind_hand_condition(transformer, batch.condition, source_hashes=batch.source_hashes, **prior_options):
        output = transformer(
            hidden_states=hidden, timestep=sigma, encoder_hidden_states=batch.prompt_embeds,
            encoder_hidden_states_mask=batch.prompt_mask, img_shapes=[list(batch.img_shapes)],
            img_mask=batch.img_mask, return_dict=False,
        )[0]
    predicted = output[:, -target.shape[1]:].float()
    return predicted, noise.float() - target, noisy - time * predicted


def wrist_transition(heatmaps, hands):
    """Use one EDT to find the thin ring where a wrist band first exits the hand."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    core = (heatmaps[:, 0] > .16) & (hands > 0)
    result = torch.zeros_like(hands)
    for slot in range(hands.shape[0]):
        if not core[slot].any():
            continue
        core_np = core[slot].cpu().numpy()
        outside = (hands[slot] <= 0).cpu().numpy()
        if not outside.any():
            continue
        distance = distance_transform_edt(~core_np)
        radius = float(distance[outside].min())
        ring = outside & (distance <= radius + 16.)
        result[slot] = torch.from_numpy(ring).to(device=hands.device, dtype=hands.dtype)
    return result


def token_regions(canvas, supervision, device):
    """Clip and resolve pixel ownership before pooling to the target grid."""
    valid = canvas.valid_mask(device=device)
    remaining = valid
    regions = []
    for masks in (supervision.contacts, supervision.hands, supervision.wrists):
        value = remaining[:0] if masks is None else masks.to(device=device, dtype=torch.float32)
        if (value.ndim != 3 or value.shape[-2:] != remaining.shape[-2:] or not torch.isfinite(value).all()
                or ((value < 0) | (value > 1)).any()):
            raise ValueError("Region supervision must be finite canvas masks in [0,1]")
        value = value / value.sum(0).clamp_min(1) * remaining
        remaining = remaining - value.sum(0, keepdim=True)
        regions.append(value)
    regions.append(remaining.clamp_min(0))
    return {name: F.avg_pool2d(value[:, None].clamp_min(0), canvas.stride).flatten(1)
            for name, value in zip(REGION_WEIGHTS, regions)}


def region_flow_objective(predicted, target, canvas, supervision, *, denominators=None, weights=None):
    if (predicted.ndim != 3 or predicted.shape != target.shape
            or predicted.shape[:2] != (1, canvas.token_count)):
        raise ValueError("Flow velocity shapes must match the target canvas")
    weights = REGION_WEIGHTS if weights is None else weights
    if set(weights) != set(REGION_WEIGHTS) or any(not math.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError("Region weights must be finite nonnegative values for all four regions")
    error = (predicted.float() - target.float()).square().mean(-1).squeeze(0)
    masks = token_regions(canvas, supervision, error.device)
    terms = {}
    for name, mask in masks.items():
        area = mask.sum(1)
        eligible = area > 0
        per_region = (mask * error).sum(1) / area.clamp_min(.5)
        term = per_region.sum() / eligible.sum().clamp_min(1)
        terms[name] = term if denominators is None else term / max(1, denominators[name])
    loss = sum(terms[name] * weight for name, weight in weights.items())
    return loss, terms


def decode_clean_latent(pipe, clean, canvas):
    """Decode with the frozen VAE while keeping gradients to the velocity prediction."""
    h, w = canvas.token_hw
    if clean.ndim != 3 or clean.shape[1] != h * w or clean.shape[2] != pipe.vae.config.z_dim:
        raise ValueError("Clean latent shape must match the Qwen VAE and target canvas")
    latent = clean.transpose(1, 2).reshape(clean.shape[0], clean.shape[2], 1, h, w).to(pipe.vae.dtype)
    mean = latent.new_tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = latent.new_tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1)
    decoded = pipe.vae.decode(latent * std + mean, return_dict=False)[0]
    return (decoded[:, :3, 0].float() * .5 + .5).clamp(0, 1)


@torch.no_grad()
def encode_pair(pipe, *, condition, references, target, prompt, source_hashes=()):
    """Build Qwen VLM and VAE inputs using the same resize and packing as inference."""
    canvas = condition.canvas
    h, w = canvas.canvas_hw
    if not references or target.size != (w, h):
        raise ValueError("Expected ordered source RGB and a target on the declared canvas")
    device = pipe._execution_device
    generator = torch.Generator(device=device).manual_seed(0)

    def encode(image, width, height):
        pixels = pipe.image_processor.preprocess(image.convert("RGBA"), width=width, height=height).unsqueeze(2)
        latent = pipe._encode_vae_image(pixels.to(device=device, dtype=pipe.vae.dtype), generator)
        return pipe._pack_latents(latent, 1, latent.shape[1], latent.shape[-2], latent.shape[-1])

    resolution = qwen_reference_resolution(pipe, references, (h, w))
    resized, ref_latents, grids = [], [], []
    for image in references:
        ref_width, ref_height = qwen_reference_size(image, resolution)
        resized.append(pipe.image_processor.resize(image.convert("RGBA"), width=ref_width, height=ref_height))
        ref_latents.append(encode(image, ref_width, ref_height))
        grids.append((1, ref_height // canvas.stride, ref_width // canvas.stride))
    prompt_embeds, prompt_mask, prefix_mask = pipe.encode_prompt(prompt=prompt, image=resized, device=device)
    target_slots = prefix_mask.new_ones(1, canvas.token_count // 4)
    return FlowBatch(condition, encode(target, w, h), torch.cat(ref_latents, 1).to(prompt_embeds.dtype),
                     prompt_embeds, prompt_mask, torch.cat((prefix_mask, target_slots), 1),
                     (*grids, (1, *canvas.token_hw)), source_hashes)
