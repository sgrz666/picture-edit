"""Immutable V9.1/V9.1.1 task conditioning and strict cache/leakage fingerprints."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch.nn import functional as F

from src.data.canvas_contract import CanvasSpec
from ....native_faceid.contracts import FACEID_SCHEMA, FACEID_SCHEMA_V1, FaceIDCondition, FaceIDConfig
from ....native_faceid.encoder import FaceIDFeatureCache, FrozenMultiLevelFaceIDEncoder
from ...native_rl.backend_protocol import PreparedCondition
from ...native_v5.contracts import NativeControlOptionsV5
from ...native_v62.training.config import digest
from ...native_v62.training.data import route_options
from ...native_v8.conditions import prepare_hand_condition
from ..conditions import prepare_faceid_condition
from ..contracts import ControlConfigV91


def strip_target_supervision(sample: dict[str, Any], batch: dict[str, Any], pair: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strip Target RGB and Target RGB Latent from policy inputs to prevent leakage."""
    clean_batch = {
        k: v
        for k, v in batch.items()
        if k not in ('tgt_image', 'training_supervision_v5', 'source_preservation_v7')
    }
    clean_pair = {k: v for k, v in pair.items() if k != 'target_latent'}
    return clean_batch, clean_pair


def _v91_options(route: Any, scene_kind: str) -> tuple[NativeControlOptionsV5, Any]:
    options, base = route_options(route, scene_kind)
    # V9.1/V9.1.1 strictly retires legacy Face, Detail, and Hand block branches.
    clean_options = replace(
        options,
        face=False,
        hand=False,
        detail=False,
        face_strength=0.0,
        detail_strength=0.0,
        hand_strength=0.0,
        face_identity_gain=0.0,
        face_texture_gain=0.0,
        face_geometry_gain=0.0,
        hand_geometry_gain=0.0,
        hand_texture_gain=0.0,
    )
    return clean_options, base


def _hand_identity(hand_condition: Any, hand_hashes: tuple[str, ...]) -> dict[str, Any] | None:
    if hand_condition is None:
        return None
    return {
        'schema': 'contact_hand_v3',
        'canvas_id': hand_condition.canvas.fingerprint(),
        'token_hw': list(hand_condition.canvas.token_hw),
        'person_ids': list(hand_condition.person_ids),
        'hand_present': hand_condition.hand_present.detach().cpu().tolist(),
        'source_hashes': list(hand_hashes),
        'has_mesh': hand_condition.mesh is not None,
        'has_appearance': hand_condition.appearance is not None,
    }


def _faceid_identity(faceid_condition: FaceIDCondition | None, faceid_config: FaceIDConfig) -> dict[str, Any] | None:
    if faceid_condition is None:
        return None
    feats = faceid_condition.features
    meta = feats.metadata[0] if feats.metadata else {}
    return {
        'faceid_schema': FACEID_SCHEMA_V1 if faceid_config.semantic_query_mode == 'head_mean' else FACEID_SCHEMA,
        'quality_mode': meta.get('quality_mode', faceid_config.quality_mode),
        'matching_version': meta.get('matching_version'),
        'preprocessing_version': meta.get('preprocessing_version'),
        'backbone_sha256': meta.get('backbone_sha256'),
        'detector_config_sha256': meta.get('detector_config_sha256'),
        'person_ids': list(feats.person_ids[0]),
        'source_sha256s': list(feats.source_sha256s[0]),
        'valid': feats.valid[0].detach().cpu().tolist(),
        'person_matching': meta.get('person_matching'),
        'token_hw': list(faceid_condition.routing.token_hw),
        'canvas_ids': list(faceid_condition.routing.canvas_ids),
    }


def prepare_v91_condition(
    *,
    key: tuple[str, int],
    pair_id: str,
    sample: dict[str, Any],
    batch: dict[str, Any],
    pair: dict[str, Any],
    spec: dict[str, Any],
    route: Any,
    faceid_config: FaceIDConfig,
    control_config: ControlConfigV91,
    faceid_encoder: FrozenMultiLevelFaceIDEncoder | None,
    faceid_cache: FaceIDFeatureCache | None,
    qwen_base_sha: str,
    hand_strength: float,
    faceid_strength: float,
) -> PreparedCondition:
    """Build immutable V9.1/V9.1.1 policy condition with complete integrity fingerprints."""
    clean_batch, clean_pair = strip_target_supervision(sample, batch, pair)
    clean_batch.setdefault('native_scene_kind', sample['native_scene_kind'])
    local = clean_batch['local_condition_v4']
    meta = local.metadata[0]
    scene_kind = sample['native_scene_kind']
    profile = spec.get('profile') or clean_pair.get('qwen_condition_profile')
    if profile not in ('single_2ref', 'dual_4ref', 'dual_source_5ref'):
        raise ValueError(f'Unsupported V9.1 RL condition profile: {profile!r}')

    target_canvas = CanvasSpec.from_record(sample['target_canvas'])
    if tuple(clean_pair['target_token_hw']) != tuple(target_canvas.token_hw):
        raise ValueError('Pair target_token_hw disagrees with target CanvasSpec')

    options, base_options = _v91_options(route, scene_kind)

    hand_cond, hand_hashes, hand_support = prepare_hand_condition(clean_batch, target_canvas, spec)

    faceid_cond: FaceIDCondition | None = None
    if faceid_strength > 0.0:
        if faceid_encoder is None:
            raise ValueError('Positive faceid_strength requires a FrozenMultiLevelFaceIDEncoder')
        coverage = F.avg_pool2d(clean_batch['valid_image_mask'].float(), 16).flatten(1)
        faceid_cond = prepare_faceid_condition(
            clean_batch,
            spec,
            encoder=faceid_encoder,
            token_hw=tuple(target_canvas.token_hw),
            valid_mask=coverage,
            config=faceid_config,
            cache=faceid_cache,
        )

    # Double-check zero Target RGB leakage into source references or FaceID/Hand conditions
    driver_sha = meta.get('driver_rgb_sha256')
    ref_shas = [im['file']['sha256'] for im in spec.get('images', ()) if im.get('role') in ('source', 'source_a', 'source_b')]
    if driver_sha and driver_sha in ref_shas:
        raise ValueError('Target RGB SHA256 leaked into Source references')
    if faceid_cond is not None and driver_sha and driver_sha in faceid_cond.features.source_sha256s[0]:
        raise ValueError('Target RGB SHA256 leaked into FaceID condition')

    person_binding = tuple(
        (slot, pid if active else None, int(local.source_indices[0, slot]))
        for slot, (pid, active) in enumerate(zip(meta['target_person_ids'], local.person_valid[0].tolist()))
    )
    hand_id = _hand_identity(hand_cond, hand_hashes)
    faceid_id = _faceid_identity(faceid_cond, faceid_config)
    ctrl_dict = control_config.to_dict()

    cond_fp = digest({
        'pair_id': pair_id,
        'profile': profile,
        'scene_kind': scene_kind,
        'qwen_base_sha256': qwen_base_sha,
        'condition_sha256': clean_pair.get('condition_sha256'),
        'source_rgb_sha256': meta.get('source_rgb_sha256'),
        'driver_record_sha256': meta.get('driver_record_sha256'),
        'target_canvas_id': target_canvas.fingerprint(),
        'reference_roles': list(clean_pair.get('reference_roles', ())),
        'reference_canvas_ids': list(clean_pair.get('reference_canvas_ids', ())),
        'person_binding': person_binding,
        'hand_condition_identity': hand_id,
        'faceid_cache_identity': faceid_id,
    })
    ctrl_fp = digest({
        'control_config_v91': ctrl_dict,
        'poselink_strength': float(route.poselink_strength),
        'contact_hand_strength': float(hand_strength),
        'faceid_strength': float(faceid_strength),
        'body_strength': float(options.body_strength),
        'interaction_strength': float(options.interaction_strength),
    })

    return PreparedCondition(
        key=key,
        pair_id=pair_id,
        profile=profile,
        scene_kind=scene_kind,
        sample={k: v for k, v in sample.items() if k not in ('tgt_image', 'training_supervision_v5')},
        batch=clean_batch,
        pair=clean_pair,
        options=options,
        base_options=base_options,
        poselink_strength=float(route.poselink_strength),
        condition_fingerprint=cond_fp,
        control_config_fingerprint=ctrl_fp,
        person_binding=person_binding,
        hand_condition=hand_cond,
        hand_hashes=hand_hashes,
        hand_support=hand_support,
        hand_strength=float(hand_strength),
        hand_condition_identity=hand_id,
        faceid_condition=faceid_cond,
        faceid_strength=float(faceid_strength),
        faceid_cache_identity=faceid_id,
        control_config=control_config,
    )
