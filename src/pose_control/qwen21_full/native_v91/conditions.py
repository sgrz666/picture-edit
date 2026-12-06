"""Build person-bound FaceIDCondition from Native 2/4/5-ref batches & Source Bank."""
from __future__ import annotations

from PIL import Image
import torch

from ...native_faceid.contracts import FaceIDCondition, FaceIDConfig, SourceFaceFeatures
from ...native_faceid.encoder import FaceIDFeatureCache, FrozenMultiLevelFaceIDEncoder
from ...native_faceid.routing import build_faceid_routing_from_native
from ..native_v5.conditioning import SOURCE_ROLES, reference_images


def _detail_face_box_px(detail, person_slot: int, image_wh: tuple[int, int]) -> tuple[float, float, float, float] | None:
    if detail is None or not bool(detail.valid[0, person_slot].item()):
        return None
    w, h = image_wh
    box = detail.boxes[0, person_slot].detach().cpu().float().tolist()
    # detail.boxes may be normalized [0,1] or pixel coordinates; handle explicitly.
    if max(box) <= 1.5:
        return (box[0] * w, box[1] * h, box[2] * w, box[3] * h)
    return (box[0], box[1], box[2], box[3])


def prepare_faceid_condition(
    batch: dict,
    spec: dict,
    *,
    encoder: FrozenMultiLevelFaceIDEncoder,
    token_hw: tuple[int, int],
    valid_mask: torch.Tensor | None = None,
    config: FaceIDConfig | None = None,
    cache: FaceIDFeatureCache | None = None,
) -> FaceIDCondition:
    """Bind Source-only RGB face features (single-source or independent dual-source) + Target routing.

    Strictly forbids reading Target RGB, Target Landmarks, or Target Expression into FaceID features.
    """
    cfg = config or FaceIDConfig()
    local = batch['local_condition_v4']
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
    source_imgs: list[Image.Image | None] = [None] * p_count
    person_boxes: list[tuple[float, float, float, float] | None] = [None] * p_count
    person_shas: list[str | None] = [None] * p_count
    loaded_images: dict[int, Image.Image] = {}

    global_list = []
    local_list = []
    valid_list = []
    qual_list = []
    statuses = []
    prov = encoder.provenance()
    det_cache: dict[int, list[dict]] = {}

    active_persons = sum(1 for pid in routing.person_ids[0] if pid is not None)
    for actor in range(p_count):
        pid = routing.person_ids[0][actor]
        if pid is None:
            global_list.append(torch.zeros(cfg.global_id_dim, dtype=torch.float32))
            local_list.append(torch.zeros(cfg.local_feature_tokens, cfg.local_feature_dim, dtype=torch.float32))
            valid_list.append(False)
            qual_list.append(0.0)
            statuses.append('inactive_person')
            continue

        entry_idx, src_person_slot, detail = assignments[actor]
        entry = entries[entry_idx]
        src_sha = str(entry['file']['sha256'])
        person_shas[actor] = src_sha

        cached = None
        if cache is not None:
            cached = cache.load(
                source_sha256=src_sha,
                person_id=pid,
                backbone_sha256=prov['backbone_sha256'],
                preprocessing_version=prov['preprocessing_version'],
            )
        if cached is not None:
            global_list.append(cached['global_id'].float())
            local_list.append(cached['local_features'].float())
            valid_list.append(bool(cached['valid']))
            qual_list.append(float(cached['quality']))
            statuses.append(f"cached:{cached.get('reason', 'ok')}")
            continue

        if entry_idx not in loaded_images:
            loaded_images[entry_idx] = reference_images({'images': (entry,)})[0]
        img = loaded_images[entry_idx]
        source_imgs[actor] = img
        box_px = _detail_face_box_px(detail, src_person_slot, img.size)
        person_boxes[actor] = box_px
        if entry_idx not in det_cache:
            det_cache[entry_idx] = encoder.detect_faces(img)
        res = encoder.encode_person_from_source(
            img,
            person_box_px=box_px,
            single_person_scene=(active_persons == 1 and bank is None) or (bank is not None),
            detections=det_cache[entry_idx],
        )
        if cache is not None:
            cache.save(source_sha256=src_sha, person_id=pid, provenance=prov, result=res)
        global_list.append(torch.as_tensor(res['global_id'], dtype=torch.float32))
        local_list.append(torch.as_tensor(res['local_features'], dtype=torch.float32))
        valid_list.append(bool(res['valid']))
        qual_list.append(float(res['quality']))
        statuses.append(res['reason'])

    features = SourceFaceFeatures(
        global_id=torch.stack(global_list, dim=0).unsqueeze(0),
        local_features=torch.stack(local_list, dim=0).unsqueeze(0),
        valid=torch.tensor([valid_list], dtype=torch.bool),
        quality=torch.tensor([qual_list], dtype=torch.float32),
        person_ids=routing.person_ids,
        source_sha256s=(tuple(person_shas),),
        metadata=({**prov, 'person_status': statuses, 'shared_source': bank is None},),
    ).validate()
    return FaceIDCondition(features=features, routing=routing).validate()
