#!/usr/bin/env python3
"""Run one fixed sample shard through the nine V9.1.1 inference arms."""

from argparse import ArgumentParser
from dataclasses import asdict
from functools import partial
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = Path('/home/shangguanrz/project/pic-edit')
SOURCE = ROOT / 'source'
sys.path.insert(0, str(SOURCE if (SOURCE / 'src').is_dir() else ROOT.parents[1]))

from src.data.canvas_contract import CanvasSpec
from src.pose_control.contact_hand_adapter.runtime import base_fingerprint
from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder
from src.pose_control.qwen21_full.native_dual_depth import DualControlOptions
from src.pose_control.qwen21_full.native_full_data import NativeFullDatasetV4
from src.pose_control.qwen21_full.native_v5.contracts import NativeControlOptionsV5
from src.pose_control.qwen21_full.native_v5.data import read_sidecar, verified
from src.pose_control.qwen21_full.native_v5.contracts import DETAIL_SCHEMA, NativeDetailReferencesV5
from src.pose_control.qwen21_full.native_v6.conditioning import encode_pair, read_condition
from src.pose_control.qwen21_full.native_v62.data import collate_native_full_v62
from src.pose_control.qwen21_full.native_v62.generation import generate_native
from src.pose_control.qwen21_full.native_v8.conditions import prepare_hand_condition
from src.pose_control.qwen21_full.native_v91 import (
    NativeFullRuntimeV91, bind_native_full_v91, install_native_full_v91, prepare_faceid_condition,
)
from src.pose_control.residual_ablation import ResidualScales, residual_ablation
from src.pose_edit.common import sha256_file

ARMS = {
    'e-1-原生Qwen': None,
    'e0-Adapter全旁路': ResidualScales(0, hand_scale=0, face_scale=0),
    'e1-完整架构': ResidualScales(),
    'e2-global only': ResidualScales(hand_scale=0, face_scale=0),
    'e3-仅Hand': ResidualScales(0, face_scale=0),
    'e4-仅Face': ResidualScales(0, hand_scale=0),
    'e5-Hand和Face': ResidualScales(0),
    'e6-关闭face': ResidualScales(face_scale=0),
    'e7-关闭hand': ResidualScales(hand_scale=0),
}


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def tensor_sha(value):
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def load_row(row):
    reader = NativeFullDatasetV4(verified(row['v4_manifest']), load_target=False)
    idx = next(i for i, entry in enumerate(reader.rows) if entry['pair_id'] == row['pair_id'])
    sample = reader[idx]
    detail = read_sidecar(row['detail'], NativeDetailReferencesV5, DETAIL_SCHEMA)
    local = sample['local_condition_v4']
    for key in ('source_canvas_id', 'source_rgb_sha256', 'source_person_ids'):
        if detail.metadata[0][key] != local.metadata[0][key]:
            raise ValueError(f'Detail and Source conditions differ: {key}')
    if not torch.equal(detail.source_indices, local.source_indices):
        raise ValueError('Detail and Source person mapping differ')
    sample['detail_references_v5'] = detail
    spec = read_condition(row['qwen_condition'], sample)
    return sample, spec


class ResidualTrace:
    def __init__(self, hw, ref_tokens):
        self.hw = tuple(hw)
        self.ref_tokens = ref_tokens
        self.steps = []
        self.sites = []
        self.values = []
        self.maps = []

    def record(self, branch, layer, raw, actual, hidden, positions):
        raw_power = raw.detach().float().square().mean(-1)
        actual_power = actual.detach().float().square().mean(-1)
        hidden_power = hidden.detach().float().square().mean(-1)
        self.sites.append({'step': len(self.steps), 'layer': layer, 'branch': branch,
                           'measured_tokens': raw_power.numel()})
        self.values.append(torch.stack([raw_power.mean(), actual_power.mean(), hidden_power.mean()]).sqrt())
        powers = torch.stack([raw_power, actual_power]).flatten(1)
        if positions is not None:
            # Attention positions include the packed reference prefix.
            grid = powers.new_zeros((2, self.hw[0] * self.hw[1]))
            powers = grid.index_copy(1, positions - self.ref_tokens, powers)
        self.maps.append(powers.sqrt())

    def end_step(self, index, timestep, latent, velocity, sigma, next_sigma):
        if index != len(self.steps):
            raise ValueError('Unexpected diffusion step order')
        self.steps.append({'sigma': float(timestep) / 1000.0, 'velocity_sha256': tensor_sha(velocity)})

    def save(self, path):
        if self.sites:
            means = torch.stack(self.values).cpu().tolist()
            maps = torch.stack(self.maps).cpu().numpy().reshape(-1, 2, *self.hw)
            np.savez_compressed(path / '残差空间图.npz', rms=maps)
            for site, (raw, actual, hidden) in zip(self.sites, means):
                site.update(raw_rms=raw, injected_rms=actual, hidden_rms=hidden,
                            residual_hidden_ratio=actual / (hidden + 1e-6))
        return {'steps': self.steps, 'sites': self.sites, 'token_hw': self.hw,
                'map_channels': ['raw_rms', 'injected_rms']}


def generate_cell(pipe, runtime, item, arm, settings, binder=None):
    from contextlib import nullcontext

    index, row, sample, batch, spec, pair = item
    dest = ROOT / 'output' / arm / f'{index:02d}-{row["pair_id"]}'
    request_path = dest / 'request.json'
    if request_path.is_file():
        recorded = json.loads(request_path.read_text(encoding='utf-8'))
        if recorded['run_config_sha256'] != settings['run_config_sha256']:
            raise ValueError(f'Mismatched existing configuration: {dest}')
        if sha256_file(dest / 'image.png') != recorded['image_sha256']:
            raise ValueError(f'Image differs from completed request: {dest}')
        print(f'[已有] {arm} {index:02d}', flush=True)
        return recorded
    if dest.exists():
        raise FileExistsError(f'Incomplete cell preserved at {dest}')

    scales = ARMS[arm]
    if scales is None and settings.get('baseline_reuse'):
        reference = settings['baseline_reuse']
        original = Path(reference['root']) / 'output' / arm / dest.name
        recorded = json.loads((original / 'request.json').read_text(encoding='utf-8'))
        if (recorded['run_config_sha256'] != reference['config_sha256']
                or recorded['checkpoint_sha256'] is not None
                or recorded['qwen_base_sha256'] != settings['qwen_base_sha256']
                or recorded['condition_sha256'] != row['qwen_condition']['sha256']
                or recorded['sampling']['seed'] != settings['seed']
                or len(recorded['velocity_sha256s']) != settings['steps']
                or recorded['image_sha256'] != sha256_file(original / 'image.png')):
            raise ValueError(f'Locked clean baseline differs: {original}')
        dest.mkdir(parents=True)
        for name in ('image.png', 'diagnostics.json'):
            with (original / name).open('rb') as source, (dest / name).open('xb') as output:
                copyfileobj(source, output)
        recorded.update(run_config_sha256=settings['run_config_sha256'], reused_from=str(original))
        write_json(request_path, recorded)
        print(f'[已复用原生基线] {index:02d}', flush=True)
        return recorded

    dual = sample['native_scene_kind'] == 'dual'
    options = NativeControlOptionsV5(face=False, hand=False, detail=False, interaction=dual)
    base = DualControlOptions(depth_mode='full_geometry', detail=settings['depth_detail'], raster=dual,
                              interaction=dual, part_contact=dual, identity=True)
    references = pair['reference_latents'].shape[1]
    # Four image tokens replace each condition-image slot in the prompt.
    trace = ResidualTrace(pair['target_token_hw'], pair['prompt_embeds'].shape[1] + 3 * (references // 4))
    sampling = {}
    start = time.monotonic()
    with nullcontext() if scales is None else residual_ablation(scales, trace.record):
        image = generate_native(
            pipe, runtime, batch, pair, options=options, base_options=base,
            seed=settings['seed'], steps=settings['steps'], enabled=scales is not None,
            sampling_report=sampling, step_override=trace.end_step,
            **({'bind_control': binder, 'poselink_strength': settings['poselink_strength']} if binder else {}),
        )
    if image.size[::-1] != tuple(sample['target_canvas']['canvas_hw']):
        raise ValueError('Output Canvas differs from the verified sample')
    dest.mkdir(parents=True)
    image.save(dest / 'image.png')
    write_json(dest / 'diagnostics.json', trace.save(dest))
    record = {
        'arm': arm, 'pair_id': row['pair_id'], 'stratum': row['stratum'], 'index': index,
        'scene': sample['native_scene_kind'], 'config': None if scales is None else asdict(scales),
        'checkpoint_sha256': None if scales is None else settings['checkpoint']['sha256'],
        'qwen_base_sha256': settings['qwen_base_sha256'], 'run_config_sha256': settings['run_config_sha256'],
        'native_controls': None if scales is None else asdict(options),
        'base_controls': None if scales is None else asdict(base),
        'condition_sha256': row['qwen_condition']['sha256'], 'prompt_sha256': spec['prompt']['sha256'],
        'reference_sha256s': pair['reference_sha256s'], 'canvas_hw': sample['target_canvas']['canvas_hw'],
        'image_sha256': sha256_file(dest / 'image.png'),
        'velocity_sha256s': [step['velocity_sha256'] for step in trace.steps],
        'sampling': sampling, 'elapsed_s': round(time.monotonic() - start, 2),
    }
    write_json(request_path, record)
    print(f'[完成] {arm} {index:02d} {record["elapsed_s"]:.1f}s', flush=True)
    return record


def verify_parity(baseline, bypass, path):
    keys = ('velocity_sha256s', 'image_sha256')
    matched = (
        all(baseline[key] == bypass[key] for key in keys)
        and baseline['sampling']['initial_noise_sha256'] == bypass['sampling']['initial_noise_sha256']
    )
    if not path.exists():
        write_json(path, {'equal': matched, 'baseline_image_sha256': baseline['image_sha256'],
                          'bypass_image_sha256': bypass['image_sha256']})
    if not matched:
        raise RuntimeError(f'E-1 and E0 differ on pair {bypass["pair_id"]}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int, choices=(0, 1), required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    config_path = ROOT / 'configs' / 'stage1.json'
    settings = json.loads(config_path.read_text(encoding='utf-8'))
    settings['run_config_sha256'] = sha256_file(config_path)
    rows = json.loads(verified(settings['samples']).read_text(encoding='utf-8'))
    candidates = [(i, row, *load_row(row)) for i, row in enumerate(rows) if i % 2 == args.shard]
    print(f'[样本] 验证 {len(candidates)} 对', flush=True)
    model_path = Path(settings['model'])
    if base_fingerprint(model_path) != settings['qwen_base_sha256']:
        raise ValueError('Qwen fingerprint differs from the locked base')
    if args.preflight:
        checkpoint = torch.load(verified(settings['checkpoint']), map_location='cpu', mmap=True, weights_only=True)
        runtime = NativeFullRuntimeV91.from_checkpoint(checkpoint)
        print(f'[预检] qwen={runtime.qwen_base_sha} coordinator={runtime.control_config.to_dict()}', flush=True)
        return

    from diffusers import QwenImage21Pipeline

    if torch.cuda.device_count() != 1:
        raise ValueError('Each worker must see exactly one assigned GPU')
    print(f'[GPU] {torch.cuda.get_device_name()} memory={torch.cuda.mem_get_info()}', flush=True)
    pipe = QwenImage21Pipeline.from_pretrained(str(model_path), dtype=torch.bfloat16, local_files_only=True).to('cuda')
    for name in ('transformer', 'text_encoder', 'vae'):
        getattr(pipe, name).eval().requires_grad_(False)
    print('[Qwen] 冻结基座已加载，开始原生基线', flush=True)

    baseline, items = {}, []
    for index, row, sample, spec in candidates:
        with torch.no_grad():
            pair = encode_pair(pipe, sample, spec, include_target=False)
            pair = {key: value.cpu() if torch.is_tensor(value) else value for key, value in pair.items()}
        item = (index, row, sample, collate_native_full_v62([sample]), spec, pair)
        baseline[index] = generate_cell(pipe, None, item, next(iter(ARMS)), settings)
        items.append(item)
    pipe.text_encoder.to('cpu')

    checkpoint = torch.load(verified(settings['checkpoint']), map_location='cpu', mmap=True, weights_only=True)
    runtime = NativeFullRuntimeV91.from_checkpoint(checkpoint).eval().requires_grad_(False).to('cuda')
    del checkpoint
    if runtime.qwen_base_sha != settings['qwen_base_sha256'] or runtime.config.verification_only:
        raise ValueError('Checkpoint is incompatible with the locked production Qwen')
    install_native_full_v91(pipe.transformer, runtime)
    encoder = FrozenMultiLevelFaceIDEncoder(antelope_dir=Path(settings['antelope_dir']))
    print('[Adapter] 已严格加载固定权重', flush=True)

    for item in items:
        index, row, sample, batch, spec, pair = item
        canvas = CanvasSpec.from_record(sample['target_canvas'])
        hand, source_hashes, support = prepare_hand_condition(batch, canvas, spec)
        face = prepare_faceid_condition(batch, spec, encoder=encoder, token_hw=canvas.token_hw,
                                        config=runtime.faceid_config)
        binder = partial(bind_native_full_v91, hand_condition=hand, faceid_condition=face,
                         source_hashes=source_hashes, support_mask=support,
                         hand_strength=settings['hand_strength'], faceid_strength=settings['face_strength'])
        for arm in list(ARMS)[1:]:
            record = generate_cell(pipe, runtime, item, arm, settings, binder)
            if arm.startswith('e0-'):
                path = ROOT / 'output' / arm / f'{index:02d}-{row["pair_id"]}' / 'parity.json'
                verify_parity(baseline[index], record, path)
            elif record['sampling']['initial_noise_sha256'] != baseline[index]['sampling']['initial_noise_sha256']:
                raise RuntimeError(f'Noise differs on {arm} {index}')
    print(f'[结束] GPU 分片 {args.shard}，{len(items) * len(ARMS)} 个配置样本', flush=True)


if __name__ == '__main__':
    main()
