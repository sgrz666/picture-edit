"""Tests for V9.1.1 RL conditioning across 2/4/5-ref, target isolation, fingerprints, and stratification."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PIL import Image
import pytest
import torch

from src.data.canvas_contract import CanvasSpec, native_pad
from src.pose_control.native_faceid.contracts import FaceIDConfig
from src.pose_control.qwen21_full.native_local_condition import NativeLocalReferencesV4, REFERENCE_SCHEMA
from src.pose_control.qwen21_full.native_v5.source_bank import NativeAppearanceSourceV5, NativeSourceBankV5
from src.pose_control.qwen21_full.native_v62.training.config import RouteSpec
from src.pose_control.qwen21_full.native_v91.contracts import ControlConfigV91
from src.pose_control.qwen21_full.native_v91.training import (
    prepare_v91_condition,
    sample_stratification_tags,
    strip_target_supervision,
)
from tests.test_native_v62_conditions import local_for
from tests.test_native_v911 import _det


class _DummyEncoder:
    def provenance(self):
        return {
            'backbone_sha256': 'b' * 64,
            'preprocessing_version': 'antelopev2_normcrop_112_rgb_pm1_v1',
            'matching_version': 'hungarian_roi_joint_v1',
            'detector_config_sha256': 'd' * 64,
            'quality_mode': 'detector_only',
        }

    def detect_faces(self, img):
        w, h = img.size
        return [_det((0.1 * w, 0.1 * h, 0.4 * w, 0.4 * h), 0.95),
                _det((0.6 * w, 0.1 * h, 0.9 * w, 0.4 * h), 0.92)]

    def encode_persons_from_source(self, img, *, person_boxes_px, single_person_scene, detections, quality_mode='detector_only'):
        out = []
        for idx, _ in enumerate(person_boxes_px):
            vec = torch.zeros(512)
            vec[idx] = 1.0
            out.append({
                'global_id': vec,
                'local_features': torch.ones(49, 512) * (idx + 1) * 0.1,
                'valid': True,
                'quality': 0.9,
                'reason': 'ok',
                'matching': {'matched': True, 'detection_index': idx},
                'quality_breakdown': {'score': 0.9},
            })
        return out


def _make_asset(tmp_path: Path, name: str, size=(64, 64), color=(100, 120, 140)):
    from src.pose_control.qwen21_full.native_v62.training.io import file_sha

    path = tmp_path / f'{name}.png'
    Image.new('RGB', size, color).save(path)
    canvas = native_pad(size[::-1])
    return {
        'file': {'path': str(path), 'sha256': file_sha(path)},
        'canvas': canvas.metadata(),
        'canvas_id': canvas.fingerprint(),
    }, canvas


@pytest.mark.parametrize('profile', ['single_2ref', 'dual_4ref', 'dual_source_5ref'])
def test_v911_conditioning_supports_all_three_profiles_and_strips_target_rgb(tmp_path, profile):
    canvas_hw = (32, 64)
    token_hw = (2, 4)
    scene = 'single' if profile == 'single_2ref' else 'dual'
    local = local_for(people=(True, False) if scene == 'single' else (True, True))
    src_a, src_canvas = _make_asset(tmp_path, 'source_a', size=(64, 32))
    tgt_pose, tgt_canvas = _make_asset(tmp_path, 'target_pose', size=(64, 32), color=(0, 0, 0))

    meta0 = dict(local.metadata[0])
    meta0['source_rgb_sha256'] = src_a['file']['sha256']
    meta0['source_canvas_id'] = src_a['canvas_id']
    meta0['target_canvas_id'] = tgt_canvas.fingerprint()
    meta0['driver_rgb_sha256'] = 'f' * 64
    local = replace(local, metadata=(meta0,))

    if profile == 'single_2ref':
        images = [{'role': 'source', 'space': 'canvas', **src_a},
                  {'role': 'target_pose', 'space': 'canvas', **tgt_pose}]
        roles = ('source', 'target_pose')
        bank = None
    elif profile == 'dual_4ref':
        p0, _ = _make_asset(tmp_path, 'p0', size=(64, 32), color=(10, 10, 10))
        p1, _ = _make_asset(tmp_path, 'p1', size=(64, 32), color=(20, 20, 20))
        images = [
            {'role': 'source', 'space': 'canvas', **src_a},
            {'role': 'combined_pose', 'space': 'canvas', **tgt_pose},
            {'role': 'person_0_pose', 'space': 'canvas', **p0},
            {'role': 'person_1_pose', 'space': 'canvas', **p1},
        ]
        roles = ('source', 'combined_pose', 'person_0_pose', 'person_1_pose')
        bank = None
    else:
        src_b, _ = _make_asset(tmp_path, 'source_b', size=(64, 32), color=(150, 80, 90))
        p0, _ = _make_asset(tmp_path, 'p0', size=(64, 32), color=(10, 10, 10))
        p1, _ = _make_asset(tmp_path, 'p1', size=(64, 32), color=(20, 20, 20))
        images = [
            {'role': 'source_a', 'space': 'canvas', **src_a},
            {'role': 'source_b', 'space': 'canvas', **src_b},
            {'role': 'person_0_pose', 'space': 'canvas', **p0},
            {'role': 'person_1_pose', 'space': 'canvas', **p1},
            {'role': 'combined_pose', 'space': 'canvas', **tgt_pose},
        ]
        roles = ('source_a', 'source_b', 'person_0_pose', 'person_1_pose', 'combined_pose')
        def _make_bank_source(idx: int, src_rec, canvas_spec):
            h, w = canvas_hw
            cid = canvas_spec.fingerprint()
            meta = {
                'source_rgb_sha256': src_rec['file']['sha256'],
                'source_canvas_id': cid,
                'source_person_ids': [f'person{idx}', '__inactive__'],
            }
            refs = NativeLocalReferencesV4(
                torch.full((1, 2, 1, 512), float(idx + 1)),
                torch.tensor([[[True], [False]]]),
                torch.full((1, 2, 1, 256, 1536), float(idx + 1)),
                torch.tensor([[[True], [False]]]),
                torch.full((1, 2, 2, 1, 256, 1536), float(idx + 1)),
                torch.tensor([[[[True], [True]], [[False], [False]]]]),
                torch.tensor([[[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]]),
                torch.tensor([[[[0.0, 0.0, 1.0, 1.0]] * 2, [[0.0, 0.0, 0.0, 0.0]] * 2]]),
                ({
                    **meta,
                    'schema': REFERENCE_SCHEMA,
                    'role': 'source_only',
                    'reference_count': 1,
                    'reference_sources': [{
                        'rgb': {'sha256': src_rec['file']['sha256']},
                        'canvas_id': cid,
                        'geometry_sha256': f'geo{idx}',
                        'person_ids': meta['source_person_ids'],
                    }],
                },),
            ).validate()
            return NativeAppearanceSourceV5(
                qwen_image_index=idx,
                person_ids=(f'person{idx}',),
                source_slot_id=idx,
                canvas=canvas_spec.metadata(),
                rgb_sha256=src_rec['file']['sha256'],
                geometry_sha256=f'geo{idx}',
                person_mask=torch.ones(1, 1, 1, h, w, dtype=torch.bool),
                head_mask=torch.ones(1, 1, 1, h, w, dtype=torch.bool),
                references=refs,
                detail=None,
                latent=torch.zeros(1, token_hw[0] * token_hw[1], 64),
            )

        rec_a = _make_bank_source(0, src_a, src_canvas)
        rec_b = _make_bank_source(1, src_b, src_canvas)
        bank = NativeSourceBankV5(
            sources=(rec_a, rec_b),
            target_qwen_image_indices=torch.tensor([[0, 1]]),
            target_person_indices=torch.tensor([[0, 0]]),
            target_person_ids=(('person0', 'person1'),),
        ).validate(require_latent=True)

        local = replace(
            local,
            source_indices=torch.tensor([[0, 1]]),
            source_slot_ids=torch.tensor([[0, 1]]),
            metadata=({
                **meta0,
                'source_rgb_sha256': src_a['file']['sha256'],
                'source_canvas_id': src_a['canvas_id'],
                'target_canvas_id': tgt_canvas.fingerprint(),
                'source_person_ids': ['person0', 'person1'],
                'target_person_ids': ['person0', 'person1'],
            },),
        )
        batch_extra = {
            'source_bank_v5': bank,
            'pose_provenance': [{'person_id': 'person0', 'record_sha256': 'driver-sha', 'canvas_id': 'canvas'}],
            'pose_provenance_b': [{'person_id': 'person1', 'record_sha256': 'driver-sha', 'canvas_id': 'canvas'}],
        }

    spec = {'profile': profile, 'primary_source_index': 0, 'images': images, 'target_canvas_id': tgt_canvas.fingerprint()}
    sample = {
        'native_scene_kind': scene,
        'target_canvas': tgt_canvas.metadata(),
        'tgt_image': torch.zeros(1, 3, *canvas_hw),
        'training_supervision_v5': object(),
    }
    batch = {
        'local_condition_v4': local,
        'valid_image_mask': torch.ones(1, 1, *canvas_hw),
        'tgt_image': torch.zeros(1, 3, *canvas_hw),
        'training_supervision_v5': object(),
        **(batch_extra if profile == 'dual_source_5ref' else {}),
    }
    pair = {
        'qwen_condition_profile': profile,
        'reference_roles': roles,
        'reference_canvas_ids': tuple(im['canvas_id'] for im in images),
        'target_canvas_id': tgt_canvas.fingerprint(),
        'target_token_hw': token_hw,
        'source_token_hw': token_hw,
        'target_latent': torch.ones(1, 16, 64),
        'condition_sha256': 'e' * 64,
    }
    route = RouteSpec(name='joint', branch='joint', poselink_strength=1.0)
    cond = prepare_v91_condition(
        key=('train', 0),
        pair_id=f'p_{profile}',
        sample=sample,
        batch=batch,
        pair=pair,
        spec=spec,
        route=route,
        faceid_config=FaceIDConfig(),
        control_config=ControlConfigV91.v91_default(),
        faceid_encoder=_DummyEncoder(),
        faceid_cache=None,
        qwen_base_sha='a' * 64,
        hand_strength=0.25,
        faceid_strength=1.0,
    )
    assert cond.profile == profile
    assert 'tgt_image' not in cond.batch and 'training_supervision_v5' not in cond.batch
    assert 'tgt_image' not in cond.sample and 'training_supervision_v5' not in cond.sample
    assert 'target_latent' not in cond.pair
    assert cond.hand_condition_identity['schema'] == 'contact_hand_v3'
    assert cond.faceid_cache_identity['faceid_schema'] == 'native_faceid_v1_1'
    assert len(cond.condition_fingerprint) == 64 and len(cond.control_config_fingerprint) == 64

    # Target RGB SHA leaking into source references must fail immediately
    leaked_meta = {**meta0, 'driver_rgb_sha256': src_a['file']['sha256']}
    leaked_batch = {**batch, 'local_condition_v4': replace(local, metadata=(leaked_meta,))}
    with pytest.raises(ValueError, match='Source RGB|person mapping|Target RGB'):
        prepare_v91_condition(
            key=('train', 0), pair_id='leak', sample=sample, batch=leaked_batch, pair=pair,
            spec=spec, route=route, faceid_config=FaceIDConfig(),
            control_config=ControlConfigV91.v91_default(),
            faceid_encoder=_DummyEncoder(), faceid_cache=None,
            qwen_base_sha='a' * 64, hand_strength=0.25, faceid_strength=1.0,
        )


def test_stratification_tags_detect_occlusion_small_regions_and_normal():
    local = local_for(people=(True, True))
    face_boxes = local.face_boxes.clone()
    face_boxes[0, 0] = torch.tensor([0.1, 0.1, 0.2, 0.2])  # 12.8 px -> small_face on (128,128)
    hand_boxes = local.hand_boxes.clone()
    hand_boxes[0, 0, 0] = torch.tensor([0.5, 0.5, 0.6, 0.6])  # ~18 px diag -> small_hand on (128,128)
    local_small = replace(
        local,
        face_boxes=face_boxes,
        hand_boxes=hand_boxes,
        face_roi_valid=torch.tensor([[True, False]]),
        hand_roi_valid=torch.tensor([[[True, False], [False, False]]]),
    )
    mask_a = torch.zeros(128, 128, dtype=torch.bool)
    mask_b = torch.zeros(128, 128, dtype=torch.bool)
    mask_a[20:80, 20:80] = True
    mask_b[30:90, 30:90] = True
    sample = {
        'local_condition_v4': local_small,
        'target_canvas': {'canvas_hw': (128, 128)},
        'human_mask': mask_a,
        'human_mask_b': mask_b,
    }
    tags = sample_stratification_tags(sample)
    assert 'heavy_occlusion' in tags
    assert 'small_face' in tags
    assert 'small_hand' in tags
    assert 'normal' not in tags

    normal_sample = {
        'local_condition_v4': replace(
            local,
            face_roi_valid=torch.tensor([[False, False]]),
            hand_roi_valid=torch.tensor([[[False, False], [False, False]]]),
        ),
        'target_canvas': {'canvas_hw': (128, 128)},
    }
    assert sample_stratification_tags(normal_sample) == ('normal',)
