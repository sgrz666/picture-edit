#!/usr/bin/env python3
"""Persist formal r4 reader/DataPlan regressions without models or training."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = Path('/home/shangguanrz/project/pic-edit')
EXP = REPO/'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
ROOT = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-v5-grounded-binding-pilot_20261030_r4')
sys.path.insert(0, str(REPO))


def ref(path):
    return {'path': str(Path(path).resolve()), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def write(name, value, jsonl=False):
    path = HERE/'consumer_r4'/name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as f:
        if jsonl:
            for row in value: f.write(json.dumps(row)+'\n')
        else: json.dump(value, f, ensure_ascii=False, indent=2)
    return ref(path)


def attempt(fn):
    try: fn(); return {'accepted': True}
    except ValueError as error: return {'accepted': False, 'reason': str(error)}


def main():
    from src.pose_control.qwen21_full.native_v5.conditioning import read_condition, reference_images
    from src.pose_control.qwen21_full.native_v5.data import NativeFullDatasetV5
    from src.pose_control.qwen21_full.native_v5.training.config import TrainingConfig, SourceSpec, stage_preset
    from src.pose_control.qwen21_full.native_v5.training.data import DataPlan
    spec = importlib.util.spec_from_file_location('binding_mutations', REPO/'tests/test_hi4d_v5_formal_binding.py')
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    config = read(ROOT/'configs/consumer_prepare.json')
    diagnostics = rows(config['condition_manifest']['path'])
    typed = rows(config['typed_consumer']['manifest']['path'])
    ds = NativeFullDatasetV5(config['typed_consumer']['manifest']['path'], load_target=True, data_profile='hybrid_hi4d')
    samples = [ds[i] for i in range(len(ds))]
    positives = []
    for kind, records in [('diagnostic', diagnostics), ('typed', typed)]:
        for index, row in enumerate(records):
            condition = read_condition(row['qwen_condition'], samples[index] if kind=='typed' else None)
            images = reference_images(condition)
            positives.append({'kind': kind, 'pair_id': row['pair_id'], 'condition': row['qwen_condition'],
                'actual_image_hws': [[im.height, im.width] for im in images], 'person_order': condition['person_order'],
                'bank': condition['prompt']['bank'], 'prompt_sha256': condition['prompt']['sha256'], 'formal_read_passed': True})
    train, observation = typed[:2]
    observation_manifest = write('observation.jsonl', [observation], jsonl=True)
    groups = write('train_groups.json', {train['pair_id']: 'pair12/highfive12/cam4'})
    observation_groups = write('observation_groups.json', {observation['pair_id']: 'pair12/highfive12/cam4'})
    def training_config(manifest):
        return TrainingConfig(sources=(SourceSpec('train', manifest=manifest, groups=groups, data_profile='hybrid_hi4d'),
            SourceSpec('observation', role='observation', manifest=observation_manifest, groups=observation_groups,
            data_profile='hybrid_hi4d')), stage=stage_preset('S0'), experiment_mode='fixed_pair_overfit',
            qwen_condition_profile='dual_4ref')
    original_manifest = write('train_positive.jsonl', [train], jsonl=True)
    positive_plan = attempt(lambda: DataPlan(training_config(original_manifest)))
    assert positive_plan['accepted'], positive_plan
    negatives = []
    for mutation in tests.MUTATIONS:
        value = read(train['qwen_condition']['path'])
        tests.mutate(value, mutation)
        bound = write('typed_'+mutation+'.json', value)
        negative_manifest = write('train_'+mutation+'.jsonl', [{**train, 'qwen_condition': bound}], jsonl=True)
        cfg = training_config(negative_manifest)
        cfg_ref = write('config_'+mutation+'.json', cfg.record())
        formal_read = attempt(lambda: read_condition(bound, samples[0]))
        plan = attempt(lambda: DataPlan(cfg))
        assert not formal_read['accepted'] and not plan['accepted'], mutation
        negatives.append({'mutation': mutation, 'fixture': bound, 'outer_sha_is_recomputed': ref(bound['path'])==bound,
                          'inner_image_sha_values_unchanged_and_valid': all(ref(x['file']['path'])==x['file'] for x in value['images']),
                          'formal_read_condition': formal_read, 'formal_DataPlan': plan, 'config': cfg_ref})
    state = {key: config.get(key) for key in ('training_ready','frozen_cache_status','frozen_cache','cache_identity',
                                            'updates','continuous_stage_authorization','not_ready_reasons')}
    assert state['training_ready'] is False and state['frozen_cache_status']=='not_encoded'
    assert state['updates'] is None and state['frozen_cache'] is None
    result = {'schema': 'hi4d_v5_formal_consumer_fix_verification_v1', 'config': ref(ROOT/'configs/consumer_prepare.json'),
              'positives': positives, 'positive_formal_DataPlan': positive_plan, 'typed_negative_cases': negatives,
              'diagnostic_negative_cases': read(ROOT/'report/consumer_preflight.json')['negative_cases'],
              'token_budget': ref(ROOT/'report/token_budget.json'), 'state': state,
              'shared_code_refs': [ref(REPO/p) for p in ('src/pose_control/qwen21_full/native_v5/conditioning.py',
                  'src/pose_control/qwen21_full/native_v5/hi4d_guide_binding.py','scripts/train/run_qwen21_v5_fixedpair.py',
                  'scripts/data/prepare_qwen21_fixedpair_v5.py')],
              'models_loaded': False, 'training_started': False, 'images_modified_by_this_verification': False}
    path = HERE/'consumer_after_fix_r4.json'
    with path.open('x',encoding='utf8') as stream: json.dump(result,stream,ensure_ascii=False,indent=2)
    print(json.dumps({'report':ref(path),'positive_conditions':len(positives),'formal_negative_cases':len(negatives),
                      'all_formal_negatives_rejected':True,'positive_DataPlan_accepted':True,'state':state},indent=2))


if __name__ == '__main__': main()
