#!/usr/bin/env python3
"""Dual-person extension of Qwen21BodyAdapter.

The shipped Qwen21BodyAdapter.encode_geometry only forwards the PERSON-A condition set,
so the person-B / relative / contact branches of SMPLXConditionInjector are loaded but never
exercised. This subclass forwards the full dual-person contract.

Everything downstream of condition_injector (reasoner -> condition_bridge -> geometry_scene
-> geometry_in -> tokens) is unchanged, so V6 weights transfer as-is.

Note: the base adapter is constructed with use_depth=False, so depth is intentionally NOT
forwarded here either.
"""
from __future__ import annotations

import torch

from src.pose_control.qwen21.body_adapter import Qwen21BodyAdapter

_A_KEYS = ('normal_a', 'pose_heatmap_a', 'part_onehot_a', 'smplx_global_a', 'human_mask_a')
_B_KEYS = ('normal_b', 'pose_heatmap_b', 'part_onehot_b', 'smplx_global_b', 'human_mask_b')


class Qwen21BodyAdapterDual(Qwen21BodyAdapter):
    """Same parameters as the single-person adapter; forwards the dual-person conditions."""

    def encode_geometry(self, batch: dict, target_hw: tuple[int, int]) -> torch.Tensor:
        parameter = next(self.parameters())
        device, dtype = parameter.device, parameter.dtype

        missing = [k for k in _A_KEYS + _B_KEYS if k not in batch]
        if missing:
            raise KeyError(f'dual-person batch is missing {missing}')
        inputs = {k: batch[k].to(device=device, dtype=dtype) for k in _A_KEYS + _B_KEYS}

        task_id = batch['task_id'].to(device=device, dtype=torch.long)
        person_b_valid = batch.get('person_b_valid')
        if person_b_valid is None:
            person_b_valid = torch.ones(inputs['normal_a'].shape[0], dtype=torch.bool, device=device)
        else:
            person_b_valid = person_b_valid.to(device=device, dtype=torch.bool)
        relative_geometry = batch['relative_geometry'].to(device=device, dtype=dtype)
        contact_raster = batch['contact_raster'].to(device=device, dtype=dtype)

        bundle = self.condition_injector(
            normal_a=inputs['normal_a'],
            pose_heatmap_a=inputs['pose_heatmap_a'],
            part_onehot_a=inputs['part_onehot_a'],
            smplx_global_a=inputs['smplx_global_a'],
            human_mask_a=inputs['human_mask_a'],
            normal_b=inputs['normal_b'],
            pose_heatmap_b=inputs['pose_heatmap_b'],
            part_onehot_b=inputs['part_onehot_b'],
            smplx_global_b=inputs['smplx_global_b'],
            human_mask_b=inputs['human_mask_b'],
            person_b_valid=person_b_valid,
            relative_geometry=relative_geometry,
            contact_raster=contact_raster,
            task_id=task_id,
        )
        geometry = self.condition_bridge(self.reasoner(bundle)).geometry_scene
        geometry = torch.nn.functional.interpolate(
            geometry, size=target_hw, mode='bilinear', align_corners=False)
        return self.geometry_in(geometry).flatten(2).transpose(1, 2)
