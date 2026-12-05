#!/usr/bin/env python3
"""Supplement consumer audit with raw/512 alignment and live CLI default scope."""
import importlib.util
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('consumer_probe_helpers', HERE / 'consumer_recheck.py')
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
sys.path.insert(0, str(h.REPO))


def main():
    import cv2
    import numpy as np
    from PIL import Image, ImageChops
    from src.pose_control.qwen21_full.native_v5.person_order import measure_source_order
    report = h.read(HERE / 'consumer.json')
    selection = h.read(h.CONSUMER / 'data/selection.json')
    cases = {r['pair_id']: r for r in selection['pairs']}
    live = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-fixedpair-v5_20261025_v1')
    drows = {r['pair_id']: r for r in h.rows(live / 'data/geometry_v3_v3/pairs.jsonl')}
    alignments = []
    for typed in report['positive_typed_conditions']:
        pid = typed['pair_id']
        condition = h.read(typed['condition']['path'])
        case = cases[pid]['bank_record']
        drow = drows[pid]
        g = case['grounding']
        seq = h.read(condition['geometry_provenance']['sequence_meta']['path'])
        affine = np.asarray(seq['A_original_to_512'], dtype=np.float64)[:2]
        source_raw = cv2.imread(drow['source_rgb']['path'])
        source_512 = cv2.imread(g['source_rgb']['path'])
        image_modes = {}
        for name, mode in [('linear', cv2.INTER_LINEAR), ('cubic', cv2.INTER_CUBIC), ('nearest', cv2.INTER_NEAREST)]:
            rendered = cv2.warpAffine(source_raw, affine, (source_512.shape[1], source_512.shape[0]), flags=mode)
            delta = np.abs(rendered.astype(np.int16) - source_512.astype(np.int16))
            image_modes[name] = {'mean_absolute_pixel_error': float(delta.mean()), 'max_absolute_pixel_error': int(delta.max()),
                                 'exact_equal': bool((delta == 0).all())}
        mask_modes = {}
        for index, identity in enumerate(('A','B')):
            raw = cv2.imread(drow['source_masks'][index]['path'], cv2.IMREAD_GRAYSCALE)
            processed = cv2.imread(g['source_masks'][identity]['path'], cv2.IMREAD_GRAYSCALE)
            expected = cv2.warpAffine(raw, affine, (processed.shape[1], processed.shape[0]), flags=cv2.INTER_NEAREST)
            mask_modes[identity] = {'raw_ref': drow['source_masks'][index], 'processed_ref': g['source_masks'][identity],
                'raw_sha_matches': h.ref(drow['source_masks'][index]['path']) == drow['source_masks'][index],
                'processed_sha_matches': h.ref(g['source_masks'][identity]['path']) == g['source_masks'][identity],
                'affine_nearest_exact_equal': bool(np.array_equal(expected, processed)),
                'affine_nearest_binary_iou': float(np.logical_and(expected>10, processed>10).sum()/np.logical_or(expected>10,processed>10).sum())}
        with Image.open(condition['guide_identity_files']['A']['path']) as a, Image.open(condition['guide_identity_files']['B']['path']) as b, Image.open(condition['images'][1]['file']['path']) as combined:
            combined_equal = ImageChops.difference(ImageChops.lighter(a.convert('RGB'), b.convert('RGB')), combined.convert('RGB')).getbbox() is None
        alignments.append({'pair_id': pid, 'source_frame': case['source_frame_id'], 'target_frame': case['target_frame_id'],
            'raw_source': drow['source_rgb'], 'raw_target': drow['target_rgb'],
            'raw_source_sha_matches': h.ref(drow['source_rgb']['path']) == drow['source_rgb'],
            'raw_target_sha_matches': h.ref(drow['target_rgb']['path']) == drow['target_rgb'],
            'typed_image1_equals_raw_source': condition['images'][0]['file'] == drow['source_rgb'],
            'raw_source_frame_stem_matches_bank': int(Path(drow['source_rgb']['path']).stem) == case['source_frame_id'],
            'raw_target_frame_stem_matches_bank': int(Path(drow['target_rgb']['path']).stem) == case['target_frame_id'],
            'raw_source_order': measure_source_order(*drow['source_masks']), 'processed_source_order': g['source_order_measured'],
            'source_rgb_affine_pixel_checks': image_modes, 'source_mask_affine_checks': mask_modes,
            'combined_typed_guide_equal_lighter_A_B': combined_equal,
            'source_person_ids': drow['source_person_ids'], 'target_person_ids': drow['target_person_ids'],
            'source_indices': drow['source_indices'], 'pairing': drow['pairing']})
    old_config = h.read(live / 'configs/S0_prepare.json')
    old_conditions = []
    for source in old_config['sources']:
        for row in h.rows(source['manifest']['path']):
            condition = h.read(row['qwen_condition']['path'])
            old_conditions.append({'role': source['role'], 'pair_id': row['pair_id'], 'qwen_condition': row['qwen_condition'],
                                   'bank': condition['prompt']['bank'], 'prompt_schema': condition['prompt'].get('schema'),
                                   'prompt_sha256': condition['prompt']['sha256']})
    result = {'schema': 'hi4d_v5_consumer_source_and_entrypoint_recheck_v1', 'parent_consumer_report': h.ref(HERE/'consumer.json'),
        'typed_raw_vs_processed_alignment': alignments,
        'entrypoint_scope': {'prepare_lock_default': report['defaults'],
            'fixedpair_orchestrator': h.ref(h.REPO/'scripts/train/run_qwen21_v5_fixedpair.py'),
            'fixedpair_orchestrator_hroot': str(live), 'old_live_s0_config': h.ref(live/'configs/S0_prepare.json'),
            'old_live_frozen_cache_index': h.ref(live/'data/qwen_frozen_v2/index.json'),
            'old_live_conditions': old_conditions,
            'fixedpair_orchestrator_uses_new_consumer': False,
            'generic_training_cli': h.ref(h.REPO/'src/pose_control/qwen21_full/native_v5/training/cli.py'),
            'generic_training_cli_has_automatic_bank_default': False,
            'generic_training_cli_condition_profile_without_explicit_config': 'legacy_single',
            'interpretation': 'Only new lock/builder defaults point to r3. Existing fixedpair trainer remains on old HROOT; generic trainer consumes explicit config/manifests. Fresh consumer is not train-ready.'},
        'image_files_created_or_modified': False, 'models_loaded': False, 'training_started': False}
    bound = h.write('consumer_source_entrypoints.json', result)
    print(json.dumps({'report': bound, 'source_alignment': alignments}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
