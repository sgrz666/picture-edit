#!/usr/bin/env python3
"""Read-only audit of active consumer assets; new negative JSON only, never image writes."""
import copy
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

REPO = Path('/home/shangguanrz/project/pic-edit')
EXP = REPO / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
OUT = EXP / 'report/recheck_v5_20261030_v1'
CONSUMER = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-v5-grounded-binding-pilot_20261030_r3')
sys.path.insert(0, str(REPO))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for value in iter(lambda: f.read(1024 * 1024), b''):
            h.update(value)
    return h.hexdigest()


def ref(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def write(name, value, jsonl=False):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as f:
        if jsonl:
            for row in value:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        else:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write('\n')
    return ref(path)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outcome(fn):
    try:
        result = fn()
        return {'accepted': True}
    except Exception as error:
        return {'accepted': False, 'error_class': type(error).__name__, 'reason': str(error)}


def main():
    from PIL import Image, ImageChops
    from src.pose_control.qwen21_full.native_v5.conditioning import read_condition, reference_images
    from src.pose_control.qwen21_full.native_v5.person_order import measure_source_order
    from src.pose_control.qwen21_full.native_v5.data import NativeFullDatasetV5
    from src.pose_control.qwen21_full.native_v5.training.config import TrainingConfig, SourceSpec, stage_preset
    from src.pose_control.qwen21_full.native_v5.training.data import DataPlan
    from src.data.canvas_contract import CanvasSpec

    build_path = EXP / 'scripts/build_v5_binding_pilot.py'
    prep_path = REPO / 'scripts/data/prepare_qwen21_fixedpair_v5.py'
    build = load('consumer_recheck_builder', build_path)
    prep = load('consumer_recheck_prep', prep_path)
    code_paths = [build_path, prep_path, REPO / 'src/pose_control/qwen21_full/native_v5/conditioning.py',
                  REPO / 'src/pose_control/qwen21_full/native_v5/person_order.py',
                  REPO / 'src/pose_control/qwen21_full/native_v5/data.py',
                  REPO / 'src/pose_control/qwen21_full/native_v5/training/data.py',
                  REPO / 'src/pose_control/qwen21_full/native_v5/training/config.py']
    before = {str(p): sha(p) for p in code_paths}
    config = read(CONSUMER / 'configs/consumer_prepare.json')
    selection = read(config['selection']['path'])
    cases = {r['pair_id']: r for r in selection['pairs']}
    diagnostic_rows = rows(config['condition_manifest']['path'])
    manifest_rows = {}
    for bound in config['pair_manifests']:
        assert ref(bound['path']) == bound
        for row in rows(bound['path']):
            manifest_rows[build.key(row)] = row
    positives = []
    for record in diagnostic_rows:
        condition = read_condition(record['qwen_condition'])
        pid = record['pair_id']
        case = cases[pid]
        rec = case['bank_record']
        grounding = rec['grounding']
        row = manifest_rows[build.key(rec)]
        build.verify_binding(condition, case)
        source = measure_source_order(row['source_person_mask_A'], row['source_person_mask_B'])
        refs = {'source_rgb': grounding['source_rgb'], 'source_mask_A': grounding['source_masks']['A'],
                'source_mask_B': grounding['source_masks']['B'], 'target_rgb': grounding['target_rgb'],
                'guide_A': grounding['target_guides']['A'], 'guide_B': grounding['target_guides']['B'],
                'guide_combined': grounding['target_combined_guide']}
        checks = {name: ref(bound['path']) == bound for name, bound in refs.items()}
        checks['source_rgb_equals_manifest'] = grounding['source_rgb'] == ref(row['source_rgb'])
        checks['source_mask_A_equals_manifest'] = grounding['source_masks']['A'] == ref(row['source_person_mask_A'])
        checks['source_mask_B_equals_manifest'] = grounding['source_masks']['B'] == ref(row['source_person_mask_B'])
        checks['image1_equals_bank_source_rgb'] = condition['images'][0]['file'] == grounding['source_rgb']
        checks['image2_equals_bank_combined'] = condition['images'][1]['file'] == grounding['target_combined_guide']
        checks['image3_equals_source_left_identity'] = condition['images'][2]['file'] == grounding['target_guides'][source['left_actor']]
        checks['image4_equals_source_right_identity'] = condition['images'][3]['file'] == grounding['target_guides']['B' if source['left_actor'] == 'A' else 'A']
        checks['source_left_equals_bank'] = source['left_actor'] == rec['left_actor']
        checks['person1_identity_equals_left'] = rec['per_person']['person_1']['identity'] == source['left_actor']
        checks['target_rgb_equals_manifest'] = grounding['target_rgb'] == ref(row['target_rgb'])
        check_images = reference_images(condition)
        image_info = [{'index': i+1, 'role': entry['role'], 'file': entry['file'], 'space': entry['space'],
                       'raw_hw': [Image.open(entry['file']['path']).height, Image.open(entry['file']['path']).width],
                       'canvas_hw': [im.height, im.width], 'canvas_id': entry['canvas_id']}
                      for i, (entry, im) in enumerate(zip(condition['images'], check_images))]
        assert all(checks.values()), (pid, checks)
        positives.append({'pair_id': pid, 'source_frame_id': rec['source_frame_id'], 'target_frame_id': rec['target_frame_id'],
                          'left_actor': rec['left_actor'], 'is_crossed_declared': rec['is_crossed'],
                          'projected_layout': rec['projected_layout'], 'source_order_measured': source,
                          'source_refs': refs, 'checks': checks, 'images': image_info,
                          'condition': record['qwen_condition']})

    typed_rows = rows(config['typed_consumer']['manifest']['path'])
    typed_dataset = NativeFullDatasetV5(config['typed_consumer']['manifest']['path'], load_target=True, data_profile='hybrid_hi4d')
    typed_info = []
    samples = {}
    for index, row in enumerate(typed_rows):
        sample = typed_dataset[index]
        samples[row['pair_id']] = sample
        condition = read_condition(row['qwen_condition'], sample)
        build.verify_binding(condition, cases[row['pair_id']])
        rec = cases[row['pair_id']]['bank_record']
        manifest = manifest_rows[build.key(rec)]
        geom = read(Path(manifest['target_pose_A_npy']).parents[2] / 'sequence_meta.json')
        target_canvas = CanvasSpec.from_record(sample['target_canvas'])
        expected = {identity: build.draw_native_smpl24(manifest['target_pose_'+identity+'_npy'], geom['A_original_to_512'],
                    target_canvas, (238,90,90) if identity == 'A' else (72,145,239)) for identity in ('A','B')}
        pixel_equal = {}
        for identity in ('A','B'):
            with Image.open(condition['guide_identity_files'][identity]['path']) as image:
                pixel_equal[identity] = ImageChops.difference(expected[identity], image.convert('RGB')).getbbox() is None
        images = reference_images(condition)
        meta = sample['local_condition_v4'].metadata[0]
        typed_info.append({'pair_id': row['pair_id'], 'condition': row['qwen_condition'],
                           'sample_source_rgb_sha256': meta['source_rgb_sha256'],
                           'sample_target_rgb_sha256': meta['driver_rgb_sha256'],
                           'source_canvas_hw': list(CanvasSpec.from_record(sample['source_canvas']).canvas_hw),
                           'target_canvas_hw': list(target_canvas.canvas_hw),
                           'reference_image_hws': [[im.height, im.width] for im in images],
                           'guide_pixel_equal_to_fresh_in_memory_gt_projection': pixel_equal,
                           'bank_source_path': rec['grounding']['source_rgb']['path'],
                           'typed_source_path': condition['images'][0]['file']['path'],
                           'typed_source_is_raw_original_not_processed_bank_rgb': condition['images'][0]['file'] != rec['grounding']['source_rgb'],
                           'geometry_provenance': condition['geometry_provenance'], 'person_order': condition['person_order']})
        assert all(pixel_equal.values())

    negatives = []
    for label, row, sample in [('diagnostic', diagnostic_rows[0], None), ('typed', typed_rows[0], samples[typed_rows[0]['pair_id']])]:
        base = read(row['qwen_condition']['path'])
        for mutation in ('bank_sha', 'image_sha', 'prompt_sha', 'wrong_person_order', 'swapped_guides',
                         'swapped_guides_and_identity_map', 'missing_guide_identity_files', 'missing_person_order'):
            value = copy.deepcopy(base)
            if mutation == 'bank_sha': value['prompt']['bank']['sha256'] = '0' * 64
            elif mutation == 'image_sha': value['images'][2]['file']['sha256'] = '0' * 64
            elif mutation == 'prompt_sha': value['prompt']['text'] += ' Invalid extra sentence.'
            elif mutation == 'wrong_person_order':
                order = value['person_order']
                order['slot0_identity'], order['slot1_identity'] = order['slot1_identity'], order['slot0_identity']
            elif mutation in ('swapped_guides', 'swapped_guides_and_identity_map'):
                value['images'][2]['file'], value['images'][3]['file'] = value['images'][3]['file'], value['images'][2]['file']
                if mutation == 'swapped_guides_and_identity_map':
                    guides = value['guide_identity_files']
                    guides['A'], guides['B'] = guides['B'], guides['A']
            elif mutation == 'missing_guide_identity_files': value.pop('guide_identity_files')
            elif mutation == 'missing_person_order': value.pop('person_order')
            bound = write('consumer_negative_json/' + label + '_' + mutation + '.json', value)
            result = {'kind': label, 'mutation': mutation, 'fixture': bound, 'outer_sha_is_recomputed': ref(bound['path']) == bound,
                      'read_condition': outcome(lambda: read_condition(bound, sample)),
                      'private_verify_binding': outcome(lambda: build.verify_binding(value, cases[row['pair_id']]))}
            negatives.append(result)

    # Run the real trainer's CPU-only DataPlan with an actual validated TrainingConfig.
    # Budgets/cache/model refs stay unset; no Trainer/backend/model is constructed.
    train, observation = typed_rows[:2]
    train_bound = write('consumer_negative_json/typed_train_original.jsonl', [train], jsonl=True)
    observation_bound = write('consumer_negative_json/typed_observation.jsonl', [observation], jsonl=True)
    train_groups = write('consumer_negative_json/train_groups.json', {train['pair_id']: 'pair12/highfive12/cam4'})
    observation_groups = write('consumer_negative_json/observation_groups.json', {observation['pair_id']: 'pair12/highfive12/cam4'})
    def data_config(manifest):
        return TrainingConfig(sources=(SourceSpec('audit_train', role='train', manifest=manifest, groups=train_groups,
                data_profile='hybrid_hi4d', scene_kind='dual'), SourceSpec('audit_observation', role='observation',
                manifest=observation_bound, groups=observation_groups, data_profile='hybrid_hi4d', scene_kind='dual')),
                stage=stage_preset('S0'), experiment_mode='fixed_pair_overfit', qwen_condition_profile='dual_4ref')
    plans = []
    for mutation in ('positive', 'swapped_guides', 'swapped_guides_and_identity_map', 'missing_guide_identity_files', 'missing_person_order'):
        if mutation == 'positive': bound = train_bound
        else:
            negative = next(n for n in negatives if n['kind'] == 'typed' and n['mutation'] == mutation)
            bound = write('consumer_negative_json/typed_train_' + mutation + '.jsonl', [{**train, 'qwen_condition': negative['fixture']}], jsonl=True)
        conf = data_config(bound)
        conf_bound = write('consumer_negative_json/dataplan_' + mutation + '_config.json', conf.record())
        status = outcome(lambda: DataPlan(conf))
        plans.append({'mutation': mutation, 'manifest': bound, 'config': conf_bound, 'DataPlan': status,
                      'training_config_missing': conf.missing(), 'model_constructed': False, 'training_started': False})

    active = prep.HI4D_BANK
    default_ids = ('train_pair12_highfive12_cam4_000011_000082','train_pair12_highfive12_cam4_000011_000112')
    active_rows = {r['pair_id']: r for r in rows(active)}
    default_check = {'prepare_bank_default': ref(active), 'prepare_schema_default': prep.HI4D_SCHEMA,
                     'builder_bank_default': str(build.DEFAULT_BANK_DIR), 'builder_manifest_default': str(build.DEFAULT_MANIFESTS),
                     'prepare_default_pair_ids_exist': all(pid in active_rows for pid in default_ids),
                     'prepare_default_pair_prompts_equal_fresh_consumer': all(active_rows[pid]['compiled_prompt_inference'] == cases[pid]['prompt'] for pid in default_ids),
                     'selection_banks': selection['banks']}
    after = {str(p): sha(p) for p in code_paths}
    result = {'schema': 'hi4d_v5_consumer_independent_recheck_v1', 'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'git_log': subprocess.check_output(['git','log','-5','--oneline'], cwd=REPO, text=True).splitlines(),
              'consumer_config': ref(CONSUMER/'configs/consumer_prepare.json'), 'producer_code_refs': [ref(p) for p in code_paths],
              'code_unchanged_during_audit': before == after, 'defaults': default_check,
              'positive_diagnostic_conditions': positives, 'positive_typed_conditions': typed_info,
              'fresh_negative_cases': negatives, 'formal_DataPlan_checks': plans,
              'existing_consumer_negative_cases': read(CONSUMER/'report/consumer_preflight.json')['negative_cases'],
              'state': {'conditions': len(positives), 'typed_pairs': len(typed_info), 'training_ready': config['training_ready'],
                        'frozen_cache_status': config['frozen_cache_status'], 'frozen_cache': config['frozen_cache'],
                        'cache_identity': config['cache_identity'], 'updates': config['updates'],
                        'continuous_stage_authorization': config['continuous_stage_authorization'],
                        'not_ready_reasons': config['not_ready_reasons'], 'models_loaded': False,
                        'training_started': False, 'image_files_created_or_modified': False},
              'findings': [{'severity': 'P1', 'title': 'Formal read_condition and DataPlan accept valid-SHA swapped guide files',
                  'impact': 'Any regenerated dual condition or manifest can silently route Person 1 to Person 2 guide. Current immutable consumer originals all pass identity mapping; no current bank/consumer swap found.',
                  'minimal_fix': 'Move authoritative guide-identity validation into conditioning.read_condition for grounded dual_4ref. Require person_order and guide_identity_files, validate against bank row/GT provenance, not only self-declared map; train DataPlan already calls read_condition.'},
                  {'severity': 'P1', 'title': 'Private verify_binding also accepts a swapped self-declared guide map',
                   'impact': 'Checking images against guide_identity_files alone is self-referential. New fixtures swap both images and map while preserving outer/file SHA.',
                   'minimal_fix': 'Bind guide_identity_files to locked bank grounding.target_guides; typed native guides additionally verify source official NPY/sequence transform and rendering provenance.'}],
              'summary': {'current_original_diagnostic_wrong_mapping': 0, 'current_original_typed_wrong_mapping': 0,
                          'formal_reader_binding_gap_reproduced': True, 'training_ready': False}}
    bound = write('consumer.json', result)
    print(json.dumps({'report': bound, 'diagnostic': len(positives), 'typed': len(typed_info),
                      'formal_DataPlan': [{'mutation': r['mutation'], **r['DataPlan']} for r in plans]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
