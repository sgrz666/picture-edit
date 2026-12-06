"""Build person-bound FaceIDCondition from Native 2/4/5-ref batches & Source Bank (V9.1.1).

Improvements in V9.1.1:
- Joint one-to-one Hungarian face matching per shared Source image (no duplicate detection binding).
- V2 FaceIDFeatureCache keyed by source_person_index, roi_fingerprint, matching_version, detector_config_sha256.
- Explicit single-sample preparation + multi-sample batch collation (forbids silent batch[0] dropping).
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any, Sequence

from PIL import Image
import torch

from ...native_faceid.contracts import (
    FaceIDCondition,
    FaceIDConfig,
    SourceFaceFeatures,
    collate_faceid_conditions,
)
from ...native_faceid.encoder import (
    MATCHING_VERSION,
    FaceIDFeatureCache,
    FrozenMultiLevelFaceIDEncoder,
    roi_fingerprint,
)
from ...native_faceid.routing import build_faceid_routing_from_native
from ..native_v5.conditioning import SOURCE_ROLES, reference_images


def _detail_face_box_px(detail, person_slot: int, image_wh: tuple[int, int]) -> tuple[float, float, float, float] | None:
    if detail is None or not bool(detail.valid[0, person_slot].item()):
        return None
    w, h = image_wh
    box = detail.boxes[0, person_slot].detach().cpu().float().tolist()
    if max(box) <= 1.5:
        return (box[0] * w, box[1] * h, box[2] * w, box[3] * h)
    return (box[0], box[1], box[2], box[3])


def _slice_dataclass_row(obj: Any, row_idx: int) -> Any:
    """Slice a batched Native dataclass record along dim=0 -> single-sample [1, ...] record."""
    if obj is None or not is_dataclass(obj):
        return obj
    kwargs = {}
    for f in fields(obj):
        val = getattr(obj, f.name)
        if torch.is_tensor(val) and val.ndim >= 1:
            kwargs[f.name] = val[row_idx : row_idx + 1]
        elif f.name in ('metadata', 'target_person_ids', 'canvas_ids') and isinstance(val, tuple) and len(val) > row_idx:
            kwargs[f.name] = (val[row_idx],)
        else:
            kwargs[f.name] = val
    return type(obj)(**kwargs)


def _slice_batch_row(batch: dict, row_idx: int) -> dict:
    """Extract a single-sample [1, ...] batch view from a B>1 collated Native batch."""
    out = dict(batch)
    if 'local_condition_v4' in batch and batch['local_condition_v4'] is not None:
        out['local_condition_v4'] = _slice_dataclass_row(batch['local_condition_v4'], row_idx)
    if 'detail_references_v5' in batch and batch['detail_references_v5'] is not None:
        out['detail_references_v5'] = _slice_dataclass_row(batch['detail_references_v5'], row_idx)
    bank = batch.get('source_bank_v5')
    if bank is not None:
        if isinstance(bank, Sequence):
            out['source_bank_v5'] = bank[row_idx]
        else:
            out['source_bank_v5'] = _slice_dataclass_row(bank, row_idx)
    return out


def prepare_single_faceid_condition(
    batch: dict,
    spec: dict,
    *,
    encoder: FrozenMultiLevelFaceIDEncoder,
    token_hw: tuple[int, int],
    valid_mask: torch.Tensor | None = None,
    config: FaceIDConfig | None = None,
    cache: FaceIDFeatureCache | None = None,
    quality_mode: str | None = None,
) -> FaceIDCondition:
    """Prepare a single-sample (B=1) FaceIDCondition with joint per-Source Hungarian matching.

    Strictly forbids reading Target RGB, Target Landmarks, or Target Expression into FaceID features.
    """
    cfg = config or FaceIDConfig()
    local = batch['local_condition_v4']
    if local.person_valid.shape[0] != 1:
        raise ValueError(
            f'prepare_single_faceid_condition requires B=1, got B={local.person_valid.shape[0]}; '
            'use prepare_faceid_condition with a list of B specs or collate_faceid_conditions'
        )
    meta = local.metadata[0]
    routing = build_faceid_routing_from_native(local, token_hw=token_hw, valid_mask=valid_mask, config=cfg)

    entries = tuple(row for row in spec['images'] if row['role'] in SOURCE_ROLES)
    bank = batch.get('source_bank_v5')
    if bank is None:
        if (
            tuple(row['role'] for row in entries) != ('source',)
            or entries[0]['file']['sha256'] != meta['source_rgb_sha256']
            or entries[0]['canvas_id'] != meta['source_canvas_id']
        ):
            raise ValueError('FaceID shared Source RGB or Canvas differs from Native local provenance')
        detail = batch.get('detail_references_v5')
        assignments = [(0, int(src_idx), detail) for src_idx in local.source_indices[0].tolist()]
    else:
        bank.validate_target(batch, require_latent=False)
        if tuple(row['role'] for row in entries) != ('source_a', 'source_b'):
            raise ValueError('FaceID independent dual-source requires ordered source_a and source_b references')
        assignments = [
            (int(qwen_idx), 0, bank.sources[int(qwen_idx)].detail)
            for qwen_idx in bank.target_qwen_image_indices[0].tolist()
        ]

    source_hashes_all = tuple(row['file']['sha256'] for row in entries)
    if meta.get('driver_rgb_sha256') in source_hashes_all:
        raise ValueError('FaceID appearance/identity must come from Source RGB, never Target/Driver RGB')

    p_count = len(routing.person_ids[0])
    prov = encoder.provenance()
    active_q_mode = quality_mode or cfg.quality_mode or prov.get('quality_mode', 'detector_only')
    prov_eff = {**prov, 'quality_mode': active_q_mode}
    matching_ver = str(prov_eff.get('matching_version', MATCHING_VERSION))
    det_cfg_sha = str(prov_eff.get('detector_config_sha256', ''))

    global_list: list[torch.Tensor] = [torch.zeros(cfg.global_id_dim, dtype=torch.float32) for _ in range(p_count)]
    local_list: list[torch.Tensor] = [
        torch.zeros(cfg.local_feature_tokens, cfg.local_feature_dim, dtype=torch.float32) for _ in range(p_count)
    ]
    valid_list: list[bool] = [False] * p_count
    qual_list: list[float] = [0.0] * p_count
    person_shas: list[str | None] = [None] * p_count
    statuses: list[str] = ['inactive_person'] * p_count
    matching_records: list[dict[str, Any] | None] = [None] * p_count
    quality_records: list[dict[str, Any] | None] = [None] * p_count

    # Group active actors by shared Source image index so persons in the same Source image
    # are ALWAYS jointly matched one-to-one via Hungarian matching!
    grouped_actors: dict[int, list[tuple[int, str, int, Any, str]]] = {}
    for actor in range(p_count):
        pid = routing.person_ids[0][actor]
        if pid is None:
            continue
        entry_idx, src_person_slot, detail = assignments[actor]
        src_sha = str(entries[entry_idx]['file']['sha256'])
        person_shas[actor] = src_sha
        grouped_actors.setdefault(entry_idx, []).append((actor, pid, src_person_slot, detail, src_sha))

    loaded_images: dict[int, Image.Image] = {}
    for entry_idx, group in grouped_actors.items():
        entry = entries[entry_idx]
        img = loaded_images.get(entry_idx)
        if img is None:
            img = reference_images({'images': (entry,)})[0]
            loaded_images[entry_idx] = img

        boxes_px = [_detail_face_box_px(detail, src_slot, img.size) for _, _, src_slot, detail, _ in group]
        roi_fps = [roi_fingerprint(box, img.size) for box in boxes_px]

        # Check V2 cache for every actor in this Source group; only skip encoder if ALL hit!
        cached_group = []
        all_cached = cache is not None
        if cache is not None:
            for (actor, pid, src_slot, _, src_sha), rfp in zip(group, roi_fps):
                hit = cache.load(
                    source_sha256=src_sha,
                    person_id=pid,
                    backbone_sha256=prov_eff['backbone_sha256'],
                    preprocessing_version=prov_eff['preprocessing_version'],
                    source_person_index=src_slot,
                    roi_fingerprint_val=rfp,
                    matching_version=matching_ver,
                    detector_config_sha256=det_cfg_sha,
                    quality_mode=active_q_mode,
                )
                cached_group.append(hit)
                if hit is None:
                    all_cached = False

        if all_cached:
            for (actor, _, _, _, _), hit in zip(group, cached_group):
                global_list[actor] = hit['global_id'].float()
                local_list[actor] = hit['local_features'].float()
                valid_list[actor] = bool(hit['valid'])
                qual_list[actor] = float(hit['quality'])
                statuses[actor] = f"cached:{hit.get('reason', 'ok')}"
                matching_records[actor] = hit.get('matching')
                quality_records[actor] = hit.get('quality_breakdown')
            continue

        # Run joint matching & encoding for ALL persons in this Source image together.
        dets = encoder.detect_faces(img)
        is_single_in_source = (len(group) == 1)
        if hasattr(encoder, 'encode_persons_from_source'):
            encoded_group = encoder.encode_persons_from_source(
                img,
                person_boxes_px=boxes_px,
                single_person_scene=is_single_in_source,
                detections=dets,
                quality_mode=active_q_mode,
            )
        else:
            # Backwards compatibility for minimal dummy encoders in legacy unit tests.
            encoded_group = [
                encoder.encode_person_from_source(
                    img,
                    person_box_px=box,
                    single_person_scene=is_single_in_source,
                    detections=dets,
                )
                for box in boxes_px
            ]

        for (actor, pid, src_slot, _, src_sha), rfp, res in zip(group, roi_fps, encoded_group):
            if cache is not None:
                cache.save(
                    source_sha256=src_sha,
                    person_id=pid,
                    provenance=prov_eff,
                    result=res,
                    source_person_index=src_slot,
                    roi_fingerprint_val=rfp,
                )
            global_list[actor] = torch.as_tensor(res['global_id'], dtype=torch.float32)
            local_list[actor] = torch.as_tensor(res['local_features'], dtype=torch.float32)
            valid_list[actor] = bool(res['valid'])
            qual_list[actor] = float(res['quality'])
            statuses[actor] = str(res.get('reason', 'ok'))
            matching_records[actor] = res.get('matching')
            quality_records[actor] = res.get('quality_breakdown')

    features = SourceFaceFeatures(
        global_id=torch.stack(global_list, dim=0).unsqueeze(0),
        local_features=torch.stack(local_list, dim=0).unsqueeze(0),
        valid=torch.tensor([valid_list], dtype=torch.bool),
        quality=torch.tensor([qual_list], dtype=torch.float32),
        person_ids=routing.person_ids,
        source_sha256s=(tuple(person_shas),),
        metadata=({
            **prov_eff,
            'person_status': statuses,
            'person_matching': matching_records,
            'person_quality': quality_records,
            'shared_source': bank is None,
        },),
    ).validate()
    return FaceIDCondition(features=features, routing=routing).validate()


def prepare_faceid_condition(
    batch: dict,
    spec: dict | Sequence[dict],
    *,
    encoder: FrozenMultiLevelFaceIDEncoder,
    token_hw: tuple[int, int],
    valid_mask: torch.Tensor | None = None,
    config: FaceIDConfig | None = None,
    cache: FaceIDFeatureCache | None = None,
    quality_mode: str | None = None,
) -> FaceIDCondition:
    """Prepare single-sample or multi-sample FaceIDCondition without ever silently dropping batch[1:]."""
    local = batch['local_condition_v4']
    batch_size = int(local.person_valid.shape[0])

    if batch_size == 1:
        single_spec = spec if isinstance(spec, dict) else (spec[0] if len(spec) == 1 else None)
        if single_spec is None:
            raise ValueError(f'Expected 1 spec for B=1 batch, got {len(spec)}')
        return prepare_single_faceid_condition(
            batch,
            single_spec,
            encoder=encoder,
            token_hw=token_hw,
            valid_mask=valid_mask,
            config=config,
            cache=cache,
            quality_mode=quality_mode,
        )

    # Multi-sample batch (B > 1): strictly require B specs and collate all B items!
    if isinstance(spec, dict) or len(spec) != batch_size:
        raise ValueError(
            f'Multi-sample batch (B={batch_size}) requires a sequence of {batch_size} specs; '
            'silent batch[0] truncation is forbidden'
        )
    per_sample: list[FaceIDCondition] = []
    for row_idx in range(batch_size):
        row_batch = _slice_batch_row(batch, row_idx)
        row_valid_mask = None if valid_mask is None else valid_mask[row_idx : row_idx + 1]
        per_sample.append(
            prepare_single_faceid_condition(
                row_batch,
                spec[row_idx],
                encoder=encoder,
                token_hw=token_hw,
                valid_mask=row_valid_mask,
                config=config,
                cache=cache,
                quality_mode=quality_mode,
            )
        )
    return collate_faceid_conditions(per_sample)
