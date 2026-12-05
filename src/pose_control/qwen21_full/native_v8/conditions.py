"""Adapt exact Native target-canvas records to the four Contact Hand V3 slots."""

from dataclasses import replace

import numpy as np
import torch
from PIL import Image

from ...contact_hand_adapter.conditions import HandCondition
from ...contact_hand_adapter.geometry import pixel_geometry, support_box
from ..body_pose import axis_angle_to_matrix, matrix_to_rotation_6d
from ..depth_condition_v2 import DepthConditionV2
from ..native_local_control import resolve_local_ownership
from ..native_v5.conditioning import SOURCE_ROLES, reference_images


# SMPL-X stores index, middle, pinky, ring, thumb. Hand21 starts with the wrist
# and reserves every fourth slot for a fingertip that has no FK rotation.
_SMPLX_TO_HAND21 = (12, 13, 14, 0, 1, 2, 3, 4, 5, 9, 10, 11, 6, 7, 8)
_ARTICULATED_SLOTS = (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)


def _writable_hand_pixels(local):
    owners = local.person_owner[0]
    foreign = ((owners == 0) & (owners.flip(0) > 0)).repeat_interleave(2, dim=0)
    depth_valid = local.local_z_valid[0, 2:]
    tolerance = local.body_height[0].repeat_interleave(2)[:, None, None] * 1e-4
    behind = depth_valid & local.scene_z_valid[0] & (local.local_z[0, 2:] > local.scene_z[0] + tolerance)
    writable = ~(foreign | behind)
    fully_hidden = depth_valid.flatten(1).any(-1) & ~(depth_valid & writable).flatten(1).any(-1)
    return writable & ~fully_hidden[:, None, None]


def _metric_surfaces(condition, local, person_depths):
    if not person_depths or condition.support is None or not local.local_z_valid[0, 2:].any():
        return condition
    maps = condition.joints.new_zeros(4, 5, *condition.canvas.canvas_hw)
    valid = torch.zeros_like(maps, dtype=torch.bool)
    meta = local.metadata[0]
    for actor, depth in enumerate(person_depths):
        slots = slice(2 * actor, 2 * actor + 2)
        depth_valid = local.local_z_valid[0, 2:][slots] & (condition.support[slots] > 0)
        if depth is None or not depth_valid.any() or not depth.context.metric_available[0]:
            continue
        depth.validate(target_token_hw=condition.canvas.token_hw)
        expected = (meta['target_canvas_id'], meta['driver_record_sha256'], meta['camera_id'],
                    meta['scale_group_id'], condition.person_ids[actor])
        actual = tuple(depth.metadata[0].get(key) for key in
                       ('pose_canvas_id', 'pose_record_sha256', 'camera_id', 'scale_group_id', 'person_id'))
        if actual != expected:
            raise ValueError('Contact Hand metric surface differs in Canvas, driver, camera, scale or person')
        z = local.local_z[0, 2:][slots]
        maps[slots, 0] = torch.where(depth_valid, z, 0.)
        valid[slots, 0] = depth_valid
        if depth.camera_z is not None and depth.context.metadata[0]['normal_basis'] == 'camera_cv':
            depth = depth.to(z.device)
            # The full-person normal belongs to the hand only on the same visible surface.
            same_surface = (depth.camera_z[0] - z).abs() <= local.body_height[0, actor] * 1e-4
            normal_valid = depth_valid & depth.camera_z_valid[0] & depth.context.normal_valid[0] & same_surface
            maps[slots, 1:4] = torch.where(normal_valid[:, None], depth.context.normal_cam[0], 0.)
            valid[slots, 1:4] = normal_valid[:, None]
    return replace(condition, geometry_maps=maps, map_valid=valid) if valid.any() else condition


def hand_from_native(local, canvas, *, person_depths=(), support_mask=None):
    local.validate()
    h, w = canvas.canvas_hw
    if (len(local.metadata) != 1 or local.region_masks.shape[-2:] != (h, w)
            or local.metadata[0]['target_canvas_id'] != canvas.fingerprint()):
        raise ValueError('Contact Hand requires the exact Native target Canvas for one sample')
    ids = tuple(person if valid else None for person, valid in
                zip(local.metadata[0]['target_person_ids'], local.person_valid[0].tolist()))
    joints = local.hand_keypoints[0].reshape(4, 21, 3).float() * local.hand_keypoints.new_tensor([w, h, 1])
    projected = local.hand_point_valid[0].reshape(4, 21)
    x0, y0, x1, y1 = canvas.valid_rect
    x, y = joints[..., :2].unbind(-1)
    in_canvas = projected & (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    support_mask = _writable_hand_pixels(local) if support_mask is None else support_mask
    slots = torch.arange(4, device=joints.device)[:, None]
    occluded = in_canvas & ~support_mask[slots, y.long().clamp(0, h - 1), x.long().clamp(0, w - 1)]
    roi_valid = local.hand_roi_valid[0].flatten()
    rotation_valid = local.hand_pose_valid[0].flatten()
    present = projected.any(-1) | roi_valid | rotation_valid
    condition = HandCondition(canvas, ids, joints, in_canvas & ~occluded, joint_2d_valid=projected,
                              joint_occluded=occluded, hand_present=present)
    if rotation_valid.any():
        pose = local.hand_pose[0].reshape(4, 15, 3)[:, _SMPLX_TO_HAND21].float()
        rotation = torch.where(rotation_valid[:, None, None], matrix_to_rotation_6d(axis_angle_to_matrix(pose)), 0.)
        rotations = joints.new_zeros(4, 21, 6)
        rotations[:, _ARTICULATED_SLOTS] = rotation
        validity = torch.zeros_like(projected)
        validity[:, _ARTICULATED_SLOTS] = rotation_valid[:, None]
        condition = replace(condition, joint_rotation_6d=rotations, joint_rotation_valid=validity)
    if roi_valid.any():
        owned = resolve_local_ownership(local, face=False)[0, 2:]
        _, fallback = pixel_geometry(condition)
        condition = replace(condition, support=torch.where(roi_valid[:, None, None], owned, fallback))
    return _metric_surfaces(condition, local, person_depths).validate()


def _crop_source_hand(image, mask, *, size=128):
    if not mask.any():
        return None
    x0, y0, x1, y1 = support_box(mask)
    side = max(1, int(max(x1 - x0, y1 - y0) * 1.2 + .5))
    left, top = (x0 + x1 - side) // 2, (y0 + y1 - side) // 2
    crop_box = (left, top, left + side, top + side)
    crop = image.crop(crop_box).resize((size, size), Image.Resampling.BILINEAR)
    support = Image.fromarray(mask.cpu().byte().numpy() * 255).crop(crop_box)
    support = torch.from_numpy(np.array(support.resize((size, size), Image.Resampling.NEAREST)) > 0)
    if not support.any():
        return None
    rgb = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255.
    return rgb, support


def prepare_hand_condition(batch, canvas, spec, *, condition=None, driver_record_sha256=None):
    """Bind a Native pair and only its ordered Source images to Contact Hand V3."""
    local = batch['local_condition_v4']
    meta = local.metadata[0]
    if condition is not None:
        if driver_record_sha256 != meta['driver_record_sha256']:
            raise ValueError('Explicit Contact Hand geometry must match the Native Driver SHA256')
        if condition.appearance is not None:
            raise ValueError('Source hand crops require the verified Native Source Detail records')
    dual_depth = batch.get('dual_depth')
    single_depth = batch.get('depth_condition_v2')
    if isinstance(single_depth, list):
        single_depth = DepthConditionV2.stack(single_depth)
    depths = (single_depth,) if dual_depth is None else (dual_depth.person_a, dual_depth.person_b)
    support_mask = _writable_hand_pixels(local)
    native = hand_from_native(local, canvas, person_depths=depths if condition is None else (), support_mask=support_mask)
    hand = native if condition is None else condition.validate()
    if hand.canvas != canvas or spec['target_canvas_id'] != canvas.fingerprint():
        raise ValueError('Contact Hand condition, Qwen references and Native target Canvas differ')
    if hand.person_ids != native.person_ids:
        raise ValueError('Contact Hand condition does not match Native A/B person order')
    if hand.mesh is not None and any(valid and camera != local.metadata[0]['camera_id']
                                     for valid, camera in zip(hand.mesh.valid.tolist(), hand.mesh.camera_ids)):
        raise ValueError('Contact Hand MANO mesh camera differs from the Native target camera')
    entries = tuple(row for row in spec['images'] if row['role'] in SOURCE_ROLES)
    bank = batch.get('source_bank_v5')
    if bank is None:
        if (tuple(row['role'] for row in entries) != ('source',)
                or entries[0]['file']['sha256'] != meta['source_rgb_sha256']
                or entries[0]['canvas_id'] != meta['source_canvas_id']):
            raise ValueError('Contact Hand shared Source RGB or Canvas differs')
        detail = batch.get('detail_references_v5')
        if detail is not None and not torch.equal(detail.source_indices, local.source_indices):
            raise ValueError('Contact Hand shared Source person mapping differs')
        assignments = [(0, int(person), detail) for person in local.source_indices[0]]
    else:
        bank.validate_target(batch, require_latent=False)
        if tuple(row['role'] for row in entries) != ('source_a', 'source_b'):
            raise ValueError('Contact Hand requires the two ordered Qwen Source references')
        assignments = [(int(index), 0, bank.sources[int(index)].detail)
                       for index in bank.target_qwen_image_indices[0]]
    hashes = tuple(row['file']['sha256'] for row in entries)
    if meta.get('driver_rgb_sha256') in hashes:
        raise ValueError('Contact Hand appearance must come from Source RGB')
    if bank is not None:
        if any((source.rgb_sha256, source.record()['canvas_id']) != (digest, entry['canvas_id'])
               for source, digest, entry in zip(bank.sources, hashes, entries)):
            raise ValueError('Contact Hand independent Source RGB or Canvas differs')
        hashes = tuple(hashes[index] for index, _, _ in assignments)
    valid = torch.zeros(4, dtype=torch.bool)
    crops = torch.zeros(4, 3, 128, 128)
    masks = torch.zeros(4, 128, 128, dtype=torch.bool)
    appearance_hashes = [None] * 4
    source_images = {}
    for actor, (index, person, detail) in enumerate(assignments):
        if hand.person_ids[actor] is None or detail is None:
            continue
        entry = entries[index]
        detail.validate()
        source = detail.metadata[0]
        if ((source['source_rgb_sha256'], source['source_canvas_id'], source['source_person_ids'][person])
                != (entry['file']['sha256'], entry['canvas_id'], hand.person_ids[actor])):
            raise ValueError('Contact Hand Source crop provenance differs')
        for side in range(2):
            region = 2 + 2 * person + side
            if not detail.valid[0, region]:
                continue
            if index not in source_images:
                source_images[index] = reference_images({'images': (entry,)})[0]
            mask = detail.support[0, region]
            image = source_images[index]
            if tuple(mask.shape) != (image.height, image.width):
                raise ValueError('Contact Hand Source crop mask and RGB Canvas differ')
            cropped = _crop_source_hand(image, mask)
            if cropped is not None:
                slot = 2 * actor + side
                crops[slot], masks[slot] = cropped
                valid[slot] = True
                appearance_hashes[slot] = entry['file']['sha256']
    if valid.any():
        hand = replace(hand, appearance=crops, appearance_valid=valid, appearance_mask=masks,
                       appearance_sources=tuple(appearance_hashes), shared_appearance_source=bank is None)
    return hand.validate(), hashes, support_mask
