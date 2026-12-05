#!/usr/bin/env python3
"""Build a fresh V5 Qwen condition closure, with no training or frozen-cache reuse.

The representative set exercises A-left, B-left, crossed, yoga frame 92 and dance frame 2.
When available, pair12's verified typed assets are read through NativeFullDatasetV5 and
rebound to new native-canvas SMPL24 guides. Other cases remain condition-only diagnostics.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

REPO = next(p for p in Path(__file__).resolve().parents
            if (p / 'scripts/data/prepare_qwen21_fixedpair_v5.py').is_file())
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SCHEMA = 'hi4d_pei2i_q4_plan_a_v5'
DEFAULT_BANK_DIR = EXP / 'v5_grounded_3d_20261030_r4/prompts'
DEFAULT_MANIFESTS = REPO / 'datasets/Hi4D_pilot_v1/final_manifests'
LIVE = Path('/data/shangguanrz/pic-edit-experiments/qwen21_hi4d_dual/hi4d-fixedpair-v5_20261025_v1')
PAIR12 = ('train_pair12_highfive12_cam4_000011_000082',
          'train_pair12_highfive12_cam4_000011_000112')
SMPL24_PARENTS = (-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21)


def load(path):
    spec = importlib.util.spec_from_file_location('fresh_pilot_prepare', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ref(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return ref(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def key(row):
    return (row['pair'], row['action'], str(row['camera_id']),
            int(row['source_frame_id']), int(row['target_frame_id']))


def validate_person_binding(row):
    left = row.get('left_actor')
    right = row.get('right_actor')
    people = row.get('per_person') or {}
    if (left not in ('A', 'B') or right != ('B' if left == 'A' else 'A')
            or people.get('person_1', {}).get('identity') != left
            or people.get('person_2', {}).get('identity') != right):
        raise ValueError('Person identity disagrees with source-left binding: ' + row['pair_id'])


def verify_binding(condition, case):
    prompt = condition['prompt']
    if (prompt['text'] != case['prompt'] or prompt['sha256'] != case['prompt_sha256']
            or prompt['bank'] != case['bank']):
        raise ValueError('Condition prompt differs from the locked selection')
    order = condition['person_order']
    if order['slot0_identity'] != case['bank_record']['left_actor']:
        raise ValueError('Condition identity differs from locked source-left identity')
    expected = condition['guide_identity_files']
    for index, slot in ((2, 'slot0_identity'), (3, 'slot1_identity')):
        if condition['images'][index]['file'] != expected[order[slot]]:
            raise ValueError('Qwen image slot has the wrong guide identity')
    if case['bank_record'].get('schema') == SCHEMA:
        from src.pose_control.qwen21_full.native_v5.hi4d_guide_binding import verify_grounded_hi4d
        verify_grounded_hi4d(condition)


def representative_ids(rows):
    predicates = (
        lambda r: r.get('left_actor') == 'A',
        lambda r: r.get('left_actor') == 'B',
        lambda r: bool(r.get('is_crossed')),
        lambda r: r.get('action') == 'yoga92' or
                  (str(r.get('action', '')).startswith('yoga') and r.get('target_frame_id') == 92),
        lambda r: r.get('action') == 'dance2' or
                  (str(r.get('action', '')).startswith('dance') and r.get('target_frame_id') == 2),
    )
    chosen = []
    for predicate in predicates:
        match = next((r['pair_id'] for r in rows if predicate(r)), None)
        if match is None:
            raise ValueError('Bank lacks a required identity/crossing/yoga92/dance2 case')
        if match not in chosen:
            chosen.append(match)
    ids = {r['pair_id'] for r in rows}
    chosen.extend(pid for pid in PAIR12 if pid in ids and pid not in chosen)
    return chosen


def native_modules():
    from PIL import Image
    from src.data.canvas_contract import native_pad, CanvasSpec
    from src.pose_control.qwen21_full.native_v5.conditioning import read_condition, SCHEMA as condition_schema
    from src.pose_control.qwen21_full.native_v5.person_order import resolve_slot_identities
    return Image, native_pad, CanvasSpec, read_condition, condition_schema, resolve_slot_identities


def image_entry(path, role, canvas, space='original'):
    return {'role': role, 'file': ref(path), 'canvas': canvas.metadata(),
            'canvas_id': canvas.fingerprint(), 'space': space}


def assemble_condition(case, row, output):
    Image, native_pad, _, read_condition, condition_schema, resolve = native_modules()
    rec = case['bank_record']
    order = resolve(rec, row['source_person_mask_A'], row['source_person_mask_B'])
    with Image.open(row['source_rgb']) as im:
        source_canvas = native_pad((im.height, im.width))
    with Image.open(row['target_pose_combined']) as im:
        target_canvas = native_pad((im.height, im.width))
    paths = [row['target_pose_combined'], row['target_pose_' + order['slot0_identity']],
             row['target_pose_' + order['slot1_identity']]]
    grounding = rec.get('grounding') or {}
    for ident in ('A', 'B'):
        bound = (grounding.get('target_guides') or {}).get(ident)
        if bound is not None and ref(row['target_pose_' + ident]) != bound:
            raise ValueError('Producer/consumer target guide SHA differs: ' + rec['pair_id'])
    images = [image_entry(row['source_rgb'], 'source', source_canvas)]
    for role, path in zip(('combined_pose', 'person_0_pose', 'person_1_pose'), paths):
        with Image.open(path) as im:
            if (im.height, im.width) != target_canvas.original_hw:
                raise ValueError('Per-person guide canvas differs')
        images.append(image_entry(path, role, target_canvas))
    condition = {'schema': condition_schema, 'profile': 'dual_4ref', 'pair_id': rec['pair_id'],
                 'primary_source_index': 0, 'target_canvas_id': target_canvas.fingerprint(),
                 'images': images, 'person_order': order,
                 'guide_identity_files': {ident: ref(row['target_pose_' + ident]) for ident in ('A','B')},
                 'prompt': {'text': case['prompt'], 'sha256': case['prompt_sha256'],
                            'bank': case['bank'], 'field': 'compiled_prompt_inference',
                            'schema': rec['schema'], 'pair_id': rec['pair_id']},
                 'guide_kind': 'official_smpl24_gt_projection',
                 'geometry_provenance': {'target_pose_A_npy': ref(row['target_pose_A_npy']),
                                         'target_pose_B_npy': ref(row['target_pose_B_npy'])}}
    bound = write(output, condition)
    read_condition(bound)
    verify_binding(condition, case)
    return {'schema': 'native_v5_qwen_condition_manifest_v1', 'pair_id': rec['pair_id'],
            'role': case['role'], 'qwen_condition': bound, 'group': rec['sequence_id'],
            'supervision_rgb': ref(row['target_rgb']), 'typed_training_assets': 'not_exported'}


def draw_native_smpl24(npy, affine, canvas, color):
    import numpy as np
    from PIL import Image, ImageDraw
    points = np.load(npy, allow_pickle=False)
    if points.shape != (24, 4):
        raise ValueError('Official processed SMPL24 [u,v,camera_z,valid] required')
    transform = np.linalg.inv(np.asarray(affine, dtype=float))
    original = np.c_[points[:, :2], np.ones(24)] @ transform.T
    xy = canvas.pixel_points(original[:, :2])
    valid = np.isfinite(points).all(1) & (points[:, 3] > 0)
    image = Image.new('RGB', (canvas.canvas_hw[1], canvas.canvas_hw[0]))
    draw = ImageDraw.Draw(image)
    width = max(2, round(canvas.canvas_hw[0] / 256))
    for child, parent in enumerate(SMPL24_PARENTS):
        if parent >= 0 and valid[child] and valid[parent]:
            draw.line([tuple(xy[parent]), tuple(xy[child])], fill=color, width=width)
    for point in xy[valid]:
        x, y = point
        draw.ellipse((x-width, y-width, x+width, y+width), fill=color)
    return image


def bind_existing_typed(root, cases, manifest_rows, records, live=LIVE):
    """Reuse verified body/local geometry only; never reuse a frozen VLM cache."""
    from src.pose_control.qwen21_full.native_v5.data import NativeFullDatasetV5
    from src.pose_control.qwen21_full.native_v5.hi4d_guide_binding import official_native_guides
    _, _, CanvasSpec, read_condition, _, resolve = native_modules()
    selected = {c['pair_id']: c for c in cases}
    rebound = []
    for role in ('train', 'observation'):
        path = live / 'data/native_v5_v1' / (role + '.jsonl')
        if not path.is_file():
            continue
        dataset = NativeFullDatasetV5(path, load_target=True, data_profile='hybrid_hi4d')
        for index, old in enumerate(dataset.rows):
            pid = old['pair_id']
            if pid not in selected:
                continue
            case = selected[pid]
            row = manifest_rows[key(case['bank_record'])]
            sample = dataset[index]
            target_canvas = CanvasSpec.from_record(sample['target_canvas'])
            source_canvas = CanvasSpec.from_record(sample['source_canvas'])
            # Read immutable source image metadata, not the old prompt or its stale bank ref.
            old_condition = json.loads(Path(old['qwen_condition']['path']).read_text())
            source = old_condition['images'][0]['file']
            if sha(source['path']) != source['sha256']:
                raise ValueError('Typed source photograph SHA differs')
            rendered = official_native_guides(case['bank_record'], target_canvas)
            paths = {}
            guide_dir = root / 'data/typed_gt_smpl24'
            guide_dir.mkdir(parents=True, exist_ok=True)
            for name, image in rendered.items():
                p = guide_dir / (pid + '_' + name + '.png')
                with p.open('xb') as stream:
                    image.save(stream, format='PNG')
                paths[name] = p
            condition_path = next(r['qwen_condition']['path'] for r in records if r['pair_id'] == pid)
            condition = json.loads(Path(condition_path).read_text())
            raw_masks = live / 'data/geometry_v3_v3/pairs.jsonl'
            drow = next(r for r in jsonl(raw_masks) if r['pair_id'] == pid)
            order = resolve(case['bank_record'], *drow['source_masks'])
            condition.update(target_canvas_id=target_canvas.fingerprint(), person_order=order)
            condition['guide_identity_files'] = {ident: ref(paths[ident]) for ident in ('A','B')}
            condition['images'] = [image_entry(source['path'], 'source', source_canvas)]
            for image_role, which in (('combined_pose','combined'), ('person_0_pose',order['slot0_identity']),
                                      ('person_1_pose',order['slot1_identity'])):
                condition['images'].append(image_entry(paths[which], image_role, target_canvas, 'canvas'))
            condition['geometry_provenance']['sequence_meta'] = ref(Path(row['target_pose_A_npy']).parents[2] / 'sequence_meta.json')
            bound = write(root / 'data/typed_conditions' / (pid + '_qwen.json'), condition)
            read_condition(bound, sample)
            verify_binding(condition, case)
            rebound.append({**old, 'qwen_condition': bound})
    path = root / 'data/typed_v5_pairs.jsonl'
    if rebound:
        with path.open('x', encoding='utf8') as f:
            for row in rebound:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        dataset = NativeFullDatasetV5(path, load_target=True, data_profile='hybrid_hi4d')
        for index, row in enumerate(dataset.rows):
            read_condition(row['qwen_condition'], dataset[index])
    return {'pairs_read': len(rebound), 'manifest': ref(path) if rebound else None,
            'frozen_cache': None, 'frozen_cache_status': 'not_encoded', 'training_ready': False}


def build(output, bank_dir=DEFAULT_BANK_DIR, manifests=DEFAULT_MANIFESTS, ids=None, all_rows=False, typed_live=LIVE):
    prep = load(REPO / 'scripts/data/prepare_qwen21_fixedpair_v5.py')
    output = prep.new_hi4d_root(output)
    bank_paths = [Path(bank_dir) / ('hi4d_' + split + '_prompts_v2.jsonl') for split in ('train','val','test')]
    bank_rows = [row for path in bank_paths for row in jsonl(path)]
    chosen = list(ids or ([r['pair_id'] for r in bank_rows] if all_rows else representative_ids(bank_rows)))
    by_id = {r['pair_id']: r for r in bank_rows}
    manifest_rows = {key(row): row for split in ('train','val','test')
                     for row in jsonl(Path(manifests) / ('pairs_1500_' + split + '.jsonl'))}
    for pid in chosen:
        rec = by_id[pid]
        validate_person_binding(rec)
        row = manifest_rows[key(rec)]
        for field in ('source_rgb', 'source_person_mask_A', 'source_person_mask_B', 'target_rgb',
                      'target_pose_A', 'target_pose_B', 'target_pose_combined', 'target_pose_A_npy', 'target_pose_B_npy'):
            if not Path(row[field]).is_file():
                raise FileNotFoundError(row[field])
    prep.lock(kind='hi4d', hi4d_root=output, bank=bank_paths, expected_schema=SCHEMA, pair_ids=chosen,
              roles=['train'] + ['observation'] * (len(chosen)-1))
    selection = json.loads((output / 'data/selection.json').read_text())
    records = [assemble_condition(case, manifest_rows[key(case['bank_record'])],
               output / 'data/qwen_conditions' / (case['pair_id'] + '_qwen.json')) for case in selection['pairs']]
    typed = bind_existing_typed(output, selection['pairs'], manifest_rows, records, live=Path(typed_live))
    manifest_path = output / 'data/qwen_conditions.jsonl'
    with manifest_path.open('x', encoding='utf8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    config = {'schema': 'hi4d_v5_condition_preparation_v1', 'qwen_condition_profile': 'dual_4ref',
              'selection': ref(output / 'data/selection.json'), 'condition_manifest': ref(manifest_path),
              'typed_consumer': typed, 'frozen_cache': None, 'cache_identity': None,
              'frozen_cache_status': 'not_encoded', 'training_ready': False,
              'updates': None, 'continuous_stage_authorization': None,
              'not_ready_reasons': ['frozen_VLM_VAE_not_encoded', 'training_budget_not_bound',
                                    'non_pair12_typed_body_local_assets_not_exported'],
              'producer': ref(__file__), 'prepare_producer': ref(REPO / 'scripts/data/prepare_qwen21_fixedpair_v5.py'),
              'pair_manifests': [ref(Path(manifests) / ('pairs_1500_' + s + '.jsonl')) for s in ('train','val','test')]}
    write(output / 'configs/consumer_prepare.json', config)
    report = verify(output)
    report['negative_cases'] = negative_cases(output, selection['pairs'][0], records[0]['qwen_condition'])
    write(output / 'report/consumer_preflight.json', report)
    with (output / 'README.md').open('a', encoding='utf8') as f:
        f.write('\n## 消费验证\n\n'
                + str(len(records)) + ' 条四图condition已真read_condition通过；'
                + str(typed['pairs_read']) + ' 条pair12复用已有typed body/local资产，'
                  '真NativeFullDatasetV5与read_condition(sample)通过。\n\n'
                  'data/qwen_conditions.jsonl是诊断条件闭包；data/typed_v5_pairs.jsonl仅含已存在的typed几何样本。'
                  'configs/consumer_prepare.json明确frozen尚未编码、预算未绑定、training_ready=false。'
                  'report/consumer_preflight.json保留正例与5种真实负例。\n\n'
                  '复核命令：\n\n```bash\n'
                  + sys.executable + ' "' + str(Path(__file__).resolve()) + '" verify --output-root "'
                  + str(output) + '"\n```\n\n'
                  '上游是V5 grounded bank与官方SMPL24 GT投影；仅复用旧pilot已验证的body/local几何，'
                  '不引用旧prompt、旧frozen cache或旧checkpoint。\n')
    return report


def verify(output):
    _, _, _, read_condition, _, _ = native_modules()
    root = Path(output)
    config = json.loads((root / 'configs/consumer_prepare.json').read_text())
    for name in ('selection', 'condition_manifest'):
        bound = config[name]
        if ref(bound['path']) != bound:
            raise ValueError('Preparation closure SHA differs: ' + name)
    records = jsonl(config['condition_manifest']['path'])
    selected = {r['pair_id']: r for r in json.loads(Path(config['selection']['path']).read_text())['pairs']}
    for row in records:
        condition = read_condition(row['qwen_condition'])
        verify_binding(condition, selected[row['pair_id']])
    typed = config['typed_consumer']
    if typed['manifest'] is not None:
        from src.pose_control.qwen21_full.native_v5.data import NativeFullDatasetV5
        if ref(typed['manifest']['path']) != typed['manifest']:
            raise ValueError('Typed manifest SHA differs')
        dataset = NativeFullDatasetV5(typed['manifest']['path'], load_target=True, data_profile='hybrid_hi4d')
        for index, row in enumerate(dataset.rows):
            condition = read_condition(row['qwen_condition'], dataset[index])
            verify_binding(condition, selected[row['pair_id']])
    return {'schema': 'hi4d_v5_consumer_preflight_v1', 'conditions_passed': len(records),
            'typed_pairs_passed': typed['pairs_read'], 'frozen_cache_status': config['frozen_cache_status'],
            'training_ready': False, 'pair_ids': [r['pair_id'] for r in records],
            'config': ref(root / 'configs/consumer_prepare.json')}


def negative_cases(root, case, bound):
    """Corrupt new JSON fixtures only; all original banks and image bytes remain untouched."""
    _, _, _, read_condition, _, _ = native_modules()
    original = json.loads(Path(bound['path']).read_text())
    outcomes = []
    for name in ('bank_sha', 'image_sha', 'prompt_sha', 'wrong_person_order', 'swapped_guides',
                 'swapped_guides_and_identity_map', 'missing_guide_identity_files', 'missing_person_order',
                 'missing_prompt_schema', 'downgraded_prompt_schema', 'changed_prompt_rehashed'):
        value = copy.deepcopy(original)
        if name == 'bank_sha': value['prompt']['bank']['sha256'] = '0' * 64
        if name == 'image_sha': value['images'][2]['file']['sha256'] = '0' * 64
        if name == 'prompt_sha': value['prompt']['text'] += ' Invalid extra sentence.'
        if name == 'wrong_person_order':
            order = value['person_order']
            order['slot0_identity'], order['slot1_identity'] = order['slot1_identity'], order['slot0_identity']
        if name in ('swapped_guides', 'swapped_guides_and_identity_map'):
            value['images'][2]['file'], value['images'][3]['file'] = value['images'][3]['file'], value['images'][2]['file']
            if name == 'swapped_guides_and_identity_map':
                guides = value['guide_identity_files']
                guides['A'], guides['B'] = guides['B'], guides['A']
        if name == 'missing_guide_identity_files': value.pop('guide_identity_files')
        if name == 'missing_person_order': value.pop('person_order')
        if name == 'missing_prompt_schema': value['prompt'].pop('schema')
        if name == 'downgraded_prompt_schema': value['prompt']['schema'] = 'hi4d_pei2i_q4_plan_a_v4'
        if name == 'changed_prompt_rehashed':
            value['prompt']['text'] += ' Invalid extra sentence.'
            value['prompt']['sha256'] = hashlib.sha256(value['prompt']['text'].encode()).hexdigest()
        # The JSON container has its real recomputed hash. Only the deliberately corrupted inner
        # binding is wrong, so an outer-SHA error cannot make this negative test pass by accident.
        bad_ref = write(Path(root) / 'report/negative_cases' / (name + '.json'), value)
        gate = 'read_condition'
        try:
            loaded = read_condition(bad_ref)
            gate = 'selection_and_guide_binding'
            verify_binding(loaded, case)
        except ValueError as error:
            outcomes.append({'name': name, 'rejected': True, 'gate': gate, 'reason': str(error), 'fixture': bad_ref})
        else:
            raise AssertionError('Negative binding was accepted: ' + name)
    return outcomes


def token_budget(root, model_path):
    """CPU processor/tokenizer audit only. Never opens text encoder/model tensor weights."""
    import ast
    import diffusers
    from PIL import Image
    from transformers import AutoProcessor
    from src.pose_control.qwen21_full.native_v5.conditioning import reference_images
    pipeline = Path(diffusers.__file__).parent / 'pipelines/qwenimage21/pipeline_qwenimage21.py'
    tree = ast.parse(pipeline.read_text())
    init = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    assignments = {t.attr: n.value for n in ast.walk(init) if isinstance(n, ast.Assign)
                   for t in n.targets if isinstance(t, ast.Attribute)}
    system = ast.literal_eval(assignments['sys_prompt'])
    def literal(node):
        if isinstance(node, ast.Constant): return node.value
        if isinstance(node, ast.JoinedStr): return ''.join(literal(n) for n in node.values)
        if isinstance(node, ast.FormattedValue) and isinstance(node.value, ast.Attribute) and node.value.attr == 'sys_prompt':
            return system
        raise ValueError('Pipeline prompt template changed; audit its new semantics')
    template = literal(assignments['prompt_template_ti2i'])
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_get_qwen_prompt_embeds')
    kwargs = next(n.value for n in ast.walk(method) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'processor_kwargs' for t in n.targets))
    kw_names = [ast.literal_eval(k) for k in kwargs.keys]
    if 'truncation' in kw_names or 'max_length' in kw_names:
        raise ValueError('Pipeline now imposes a token limit; re-audit before encoding')
    model_path = Path(model_path)
    processor = AutoProcessor.from_pretrained(model_path / 'processor', local_files_only=True)
    encoder_config = json.loads((model_path / 'text_encoder/config.json').read_text())
    limit = encoder_config['text_config']['max_position_embeddings']
    config = json.loads((Path(root) / 'configs/consumer_prepare.json').read_text())
    selection = json.loads(Path(config['selection']['path']).read_text())
    all_rows = [r for bank in selection['banks'] for r in jsonl(bank['path'])]
    lengths = [(len(processor.tokenizer.encode(r['compiled_prompt_inference'], add_special_tokens=False)), r['pair_id'])
               for r in all_rows]
    records = jsonl(config['condition_manifest']['path'])
    typed = config['typed_consumer']['manifest']
    if typed:
        records += jsonl(typed['path'])
    checks = []
    for row in records:
        condition = json.loads(Path(row['qwen_condition']['path']).read_text())
        prompt = condition['prompt']['text']
        image_marker = '<image1><|vision_start|><|image_pad|><|vision_end|>'
        markers = ' '.join('<image' + str(i) + '><|vision_start|><|image_pad|><|vision_end|>' for i in range(1,5))
        text = template.replace(image_marker, markers).format(prompt)
        values = processor(text=[text], images=reference_images(condition), padding=True,
                           padding_side='left', return_tensors='pt')
        ids = values['input_ids'][0][values['attention_mask'][0].bool()].tolist()
        decoded = processor.tokenizer.decode(ids, skip_special_tokens=False)
        complete = prompt in decoded
        if not complete or len(ids) >= limit:
            raise ValueError('Actual four-image processor lost prompt text or exceeds encoder context')
        checks.append({'pair_id': row['pair_id'], 'condition': row['qwen_condition'],
                       'total_input_tokens': len(ids), 'entire_prompt_present': complete,
                       'person2_and_prompt_tail_present': prompt[-160:] in decoded,
                       'image_grid_thw': values['image_grid_thw'].tolist()})
    result = {'schema': 'hi4d_v5_actual_processor_token_audit_v1', 'pipeline': ref(pipeline),
              'encoder_config': ref(model_path / 'text_encoder/config.json'),
              'processor_tokenizer_config': ref(model_path / 'processor/tokenizer_config.json'),
              'processor_kwargs': kw_names, 'truncation': False, 'max_sequence_length_argument': False,
              'encoder_max_position_embeddings': limit, 'all_bank_rows_tokenized': len(lengths),
              'max_prompt_text_tokens': max(lengths)[0], 'max_prompt_pair_id': max(lengths)[1],
              'actual_four_image_checks': checks, 'text_encoder_weights_loaded': False,
              'frozen_embeddings_created': False}
    write(Path(root) / 'report/token_budget.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'verify', 'tokens'))
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--bank-dir', type=Path, default=DEFAULT_BANK_DIR)
    parser.add_argument('--manifests', type=Path, default=DEFAULT_MANIFESTS)
    parser.add_argument('--pair-id', action='append')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--typed-live', type=Path, default=LIVE)
    parser.add_argument('--model-path', type=Path, default=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1'))
    args = parser.parse_args()
    if args.action == 'build':
        result = build(args.output_root, args.bank_dir, args.manifests, args.pair_id, args.all, args.typed_live)
    elif args.action == 'tokens': result = token_budget(args.output_root, args.model_path)
    else: result = verify(args.output_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
