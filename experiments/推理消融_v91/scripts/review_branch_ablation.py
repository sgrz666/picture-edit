#!/usr/bin/env python3
"""Build fixed-ROI comparisons, an anonymized review sheet and paired metrics."""

import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from run_branch_ablation import ARMS, REPO, ROOT, json, load_row, sha256_file, verified, write_json
from src.data.canvas_contract import CanvasSpec
from src.evaluation.sdpose import scoring_identity
from src.pose_control.qwen21_full.native_full_data import NativeFullDatasetV4, _rgb
from src.pose_control.qwen21_full.native_rl.appearance import DINOv2AppearanceMetric, appearance_assets
from src.pose_control.qwen21_full.native_rl.pose_worker import SDPoseWorker
from src.pose_control.qwen21_full.native_rl.rewards import (
    ImageRewardBank, UnscorableTarget, _head_box, score_candidate,
)
from src.pose_control.qwen21_full.qwen_runtime import dataset_image_to_pil

POSE_PY = Path('/data/shangguanrz/pic-edit-experiments/姿态估计/four-skeleton-compair/.venv/bin/python')
DINO = Path('/data/shangguanrz/models/dinov2-giant')
LPIPS = Path('/data/shangguanrz/pic-edit-models/repo-models/face_eval/lpips.ts')
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
COMPARISONS = [
    ('e-1', 'e0'), ('e0', 'e2'), ('e0', 'e3'), ('e0', 'e4'), ('e1', 'e5'),
    ('e3', 'e5'), ('e4', 'e5'), ('e1', 'e6'), ('e1', 'e7'),
]


def csv_file(path, fields, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def roi_boxes(sample):
    local = sample['local_condition_v4']
    canvas = CanvasSpec.from_record(sample['target_canvas'])
    left, top, right, bottom = canvas.valid_rect
    h, w = canvas.canvas_hw
    rows = []
    for name, boxes, valid in (
        ('手', local.hand_boxes.reshape(4, 4), local.hand_roi_valid.flatten()),
        ('脸', local.face_boxes.reshape(2, 4), local.face_roi_valid.flatten()),
    ):
        for n, (box, present) in enumerate(zip(boxes, valid)):
            if not present:
                continue
            x0, y0, x1, y1 = box.numpy() * [w, h, w, h]
            pad = .20 * max(x1 - x0, y1 - y0)
            rect = (max(left, int(x0 - pad)), max(top, int(y0 - pad)),
                    min(right, int(np.ceil(x1 + pad))), min(bottom, int(np.ceil(y1 + pad))))
            if rect[2] > rect[0] and rect[3] > rect[1]:
                actor = n // 2 if name == '手' else n
                suffix = ('左', '右')[n % 2] if name == '手' else ''
                rows.append((f'{chr(65+actor)}{suffix}{name}', rect))
    return rows


def review_board(path, subject, columns, boxes, crops=None):
    w, h = columns[0][1].size
    gutter, crop_h, title_h = 8, 158, 54
    span = max(w, 164) + gutter
    board = Image.new('RGB', (gutter + span * len(columns), title_h + h + (crop_h + gutter) * len(boxes) + gutter),
                      '#14191d')
    draw = ImageDraw.Draw(board)
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT, 15)
    draw.text((8, 2), subject, fill='#e8ebee', font=font)
    for col, (name, image) in enumerate(columns):
        x = gutter + span * col
        draw.text((x, 29), name, fill='#d6e2e9', font=font)
        image = image.copy()
        image.thumbnail((w, h), Image.Resampling.LANCZOS)
        board.paste(image, (x + (w - image.width) // 2, title_h + (h - image.height) // 2))
        if name == 'Source A':
            continue
        for j, (part, box) in enumerate(boxes):
            patch = columns[col][1].crop(box)
            if crops is not None and name != '目标 GT':
                folder = crops / name
                folder.mkdir(exist_ok=True)
                with (folder / (part + '.png')).open('xb') as stream:
                    patch.save(stream, format='PNG')
            patch.thumbnail((w, crop_h - 24), Image.Resampling.LANCZOS)
            # Fixed target-canvas crop across every arm.
            if patch.width < 110 and patch.height < 110:
                ratio = min(110 / patch.width, 110 / patch.height)
                patch = patch.resize((int(patch.width * ratio), int(patch.height * ratio)), Image.Resampling.BICUBIC)
            y = title_h + h + gutter + j * (crop_h + gutter)
            draw.text((x, y), part, fill='#d6e2e9', font=small)
            board.paste(patch, (x, y + 23))
    with path.open('xb') as stream:
        board.save(stream, format='PNG')


def output_cells(samples, settings, *, pair_indices=None):
    """Verify coverage, image identity, initial noise and bypass for each sample."""
    output = []
    run_sha = sha256_file(ROOT / 'configs/stage1.json')
    for index, row in enumerate(samples):
        if pair_indices is not None and index not in pair_indices:
            continue
        key = f'{index:02d}-{row["pair_id"]}'
        records = {}
        for arm, scale in ARMS.items():
            cell = ROOT / 'output' / arm / key
            record = json.loads((cell / 'request.json').read_text(encoding='utf-8'))
            if record['run_config_sha256'] != run_sha or record['arm'] != arm or record['pair_id'] != row['pair_id']:
                raise ValueError(f'Config SHA differs: {cell}')
            if record['image_sha256'] != sha256_file(cell / 'image.png'):
                raise ValueError(f'Image SHA differs: {cell}')
            expected_checkpoint = settings['checkpoint']['sha256'] if scale is not None else None
            if record['checkpoint_sha256'] != expected_checkpoint:
                raise ValueError(f'Checkpoint differs: {cell}')
            if scale is not None and record['base_controls']['detail'] != settings['depth_detail']:
                raise ValueError(f'Geometry Detail configuration differs: {cell}')
            if (record['qwen_base_sha256'] != settings['qwen_base_sha256']
                    or record['condition_sha256'] != row['qwen_condition']['sha256']
                    or record['sampling']['seed'] != settings['seed']
                    or len(record['velocity_sha256s']) != settings['steps']):
                raise ValueError(f'Base, condition, seed or step count differs: {cell}')
            trace = json.loads((cell / 'diagnostics.json').read_text(encoding='utf-8'))
            if ([step['velocity_sha256'] for step in trace['steps']] != record['velocity_sha256s']
                    or any(scale is None or (scale.for_branch(site['branch']) == 0 and site['injected_rms'] != 0)
                           for site in trace['sites'])):
                raise ValueError(f'Invalid branch write or diffusion trace: {cell}')
            if trace['sites'] and not (cell / '残差空间图.npz').is_file():
                raise FileNotFoundError(f'Missing spatial residual map: {cell}')
            records[arm] = (cell, record)
        schedules = {(record['sampling']['initial_noise_sha256'], tuple(record['sampling']['timesteps']),
                      record['sampling']['scheduler']) for _, record in records.values()}
        parity = json.loads((records['e0-Adapter全旁路'][0] / 'parity.json').read_text(encoding='utf-8'))
        _, native = records['e-1-原生Qwen']
        _, bypass = records['e0-Adapter全旁路']
        if (len(schedules) != 1 or not parity['equal'] or native['image_sha256'] != bypass['image_sha256']
                or native['velocity_sha256s'] != bypass['velocity_sha256s']):
            raise ValueError(f'Noise or bypass mismatch: {key}')
        output.append((key, row, records))
    return output


def sample_images(row, records):
    sample, condition = load_row(row)
    reader = NativeFullDatasetV4(verified(row['v4_manifest']))
    gt = next(entry['target_rgb'] for entry in reader.rows if entry['pair_id'] == row['pair_id'])
    canvas = CanvasSpec.from_record(sample['target_canvas'])
    sample['tgt_image'] = _rgb(gt, canvas)
    source = dataset_image_to_pil(sample['src_image'])
    target = dataset_image_to_pil(sample['tgt_image'])
    images = {arm: Image.open(cell / 'image.png').convert('RGB') for arm, (cell, _) in records.items()}
    return sample, condition, canvas, source, target, images


def build_boards(cells, destination):
    sheets = []
    answer = []
    for key, row, records in cells:
        sample, _, _, source, target, images = sample_images(row, records)
        title = f'{key}　{row["stratum"]}'
        boxes = roi_boxes(sample)
        crop_root = destination / 'crops' / key
        crop_root.mkdir(parents=True)
        review_board(destination / 'review' / (key + '.png'), title,
                     [('目标 GT', target), ('Source A', source), *images.items()], boxes, crop_root)
        arms = sorted(images, key=lambda arm: hashlib.sha256(f'42-review-{key}-{arm}'.encode()).hexdigest())
        blind = []
        for index, arm in enumerate(arms):
            label = chr(65 + index)
            blind.append((label, images[arm]))
            sheets.append({'pair': key, 'column': label, 'hand_malformed': '', 'face_malformed': '',
                           'contact_correct': '', 'notes': ''})
            answer.append({'pair': key, 'column': label, 'arm': arm})
        review_board(destination / 'blind' / (key + '.png'), title,
                     [('目标 GT', target), ('Source A', source), *blind], boxes)
    csv_file(destination / '盲评表.csv', list(sheets[0]), sheets)
    csv_file(destination / '盲评答案.csv', list(answer[0]), answer)


def score_image(bank, target, canvas, image, lpips, device):
    poses = bank._poses(image, canvas)
    identities = bank._faces(image, [_head_box(pose) for pose in poses])
    appearance = tuple(bank.appearance.encode_candidate_person(image, pose, canvas.valid_rect) for pose in poses)
    reward, details = score_candidate(target, poses, identities, appearance_features=appearance, dual_scale_hand=True)
    if target.background is not None:
        details.update(target.background.score(image))
        background = target.background
        # Fill excluded Source/target foreground and boundaries identically in both images.
        def masked_input(rgb):
            rgb = np.where(background.support[..., None], rgb, 128)
            return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1
        with torch.no_grad():
            details['masked_background_lpips'] = float(lpips(masked_input(background.pixels),
                                                            masked_input(np.asarray(image))).mean())
    details['background_status'] = target.background_status
    detected = [value for value in details['id_cosine'] if value is not None]
    metrics = {
        'pck_002': details['pck_002'], 'pose_oks': mean(details['person_pose']),
        'worst_person_pose_oks': details['worst_person_pose'],
        'hands': reward.get('hands'), 'hand_gesture': details.get('hands_gesture', reward.get('hands_gesture')),
        'hand_placement': details.get('hands_placement', reward.get('hands_placement')),
        'eligible_hands': details.get('eligible_hands'), 'eligible_gestures': details.get('eligible_gestures'),
        'worst_person_hands': details.get('worst_person_hands'),
        'face_id_cosine_detected': mean(detected) if detected else None,
        'face_identity_score_with_misses': reward.get('identity'),
        'id_eligible': details['id_eligible'], 'id_missing': details['id_missing'],
        'contact_2d_proxy': reward.get('contact'),
        'contact_scored_pairs': details.get('contact_scored_pairs'),
        'two_person_detected': details.get('two_person_detected'),
        'person_appearance': reward.get('appearance'),
        'masked_background_lpips': details.get('masked_background_lpips'),
        'source_background_l1': details.get('background_l1'),
    }
    return metrics, details, poses


def pose_overlay(image, targets, detections):
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for pose in targets:
        for x, y in pose.points[pose.valid]:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline='white', width=1)
    colors = ('#00ed77', '#58adff', '#ffb849')
    for index, pose in enumerate(detections):
        for x, y in pose.points[pose.valid]:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=colors[min(index, 2)])
    return overlay


def evaluator_manifest(settings):
    for path, sha in settings['face_onnx'].items():
        verified({'path': path, 'sha256': sha})
    pose = scoring_identity()
    pose['code_sha256'] = {
        relative: sha256_file(ROOT / 'source' / relative)
        for relative in ('src/evaluation/sdpose.py', 'src/pose_control/qwen21_full/native_rl/pose_worker.py')
    }
    return {'pose': pose, 'face': settings['face_onnx'], 'lpips': sha256_file(LPIPS),
            'appearance': {str(path): sha256_file(path) for path in appearance_assets(DINO)}}


def evaluate(cells, settings, destination, device):
    provenance = evaluator_manifest(settings)
    locked = json.loads((ROOT / 'configs/evaluator-lock.json').read_text(encoding='utf-8'))
    if provenance != locked:
        raise ValueError('An evaluator weight, model configuration or scoring module changed')
    appearance = DINOv2AppearanceMetric(DINO, device=device)
    lpips = torch.jit.load(str(LPIPS), map_location=device).eval()
    all_rows = []
    with SDPoseWorker(POSE_PY, device=device) as pose:
        provenance['pose_runtime'] = pose.identity
        write_json(destination / 'evaluators.json', provenance)
        bank = ImageRewardBank(REPO / 'models', pose=pose, appearance=appearance)
        for key, row, records in cells:
            sample, condition, canvas, _, _, images = sample_images(row, records)
            try:
                target, scored_canvas = bank.target(sample, condition)
                if scored_canvas != canvas:
                    raise ValueError(f'SDpose target Canvas differs: {key}')
            except UnscorableTarget as exc:
                target = None
                error = str(exc)
            cache = {}
            for arm, (cell, request) in records.items():
                common = {'pair': key, 'stratum': row['stratum'], 'arm': arm, 'image_sha256': request['image_sha256']}
                if target is None:
                    result = {**common, 'status': 'target_unscorable', 'error': error, 'metrics': {}}
                else:
                    image_sha = request['image_sha256']
                    if image_sha not in cache:
                        cache[image_sha] = score_image(bank, target, canvas, images[arm], lpips, device)
                    metrics, details, poses = cache[image_sha]
                    result = {**common, 'status': 'ok', 'metrics': dict(metrics), 'details': details}
                    with (destination / 'overlays' / f'{key}-{arm}.png').open('xb') as stream:
                        pose_overlay(images[arm], target.poses, poses).save(stream, format='PNG')
                sites = json.loads((cell / 'diagnostics.json').read_text(encoding='utf-8'))['sites']
                for branch in sorted({site['branch'] for site in sites}):
                    rows = [site for site in sites if site['branch'] == branch]
                    metric = 'residual_hidden_ratio' if 'residual_hidden_ratio' in rows[0] else 'injected_rms'
                    result['metrics'][f'{branch}_mean_{metric}'] = mean(site[metric] for site in rows)
                write_json(destination / 'per_sample' / f'{key}-{arm}.json', result)
                all_rows.append({k: result[k] for k in ('pair', 'stratum', 'arm', 'status', 'image_sha256')}
                                | result['metrics'])
            print(f'[评测] {key}', flush=True)
    return all_rows


def summarize(rows, destination):
    id_fields = ['pair', 'stratum', 'arm', 'status', 'image_sha256']
    metric_fields = sorted(set().union(*[row.keys() for row in rows]) - set(id_fields))
    csv_file(destination / '逐样本.csv', id_fields + metric_fields, rows)
    strata = list(dict.fromkeys(row['stratum'] for row in rows))
    grouped, changes = [], []
    arms_by_id = {arm.rsplit('-', 1)[0]: arm for arm in ARMS}
    for stratum in strata:
        groups = {arm: {r['pair']: r for r in rows if r['stratum'] == stratum and r['arm'] == arm}
                  for arm in ARMS}
        for arm, group in groups.items():
            for key in metric_fields:
                values = [r[key] for r in group.values() if r.get(key) is not None]
                grouped.append({'stratum': stratum, 'arm': arm, 'metric': key, 'coverage': len(values),
                                'total': len(group), 'mean': mean(values) if values else '',
                                'median': median(values) if values else ''})
        for left, right in COMPARISONS:
            a, b = groups[arms_by_id[left]], groups[arms_by_id[right]]
            for key in metric_fields:
                delta = [float(b[pair][key]) - float(a[pair][key]) for pair in a if pair in b
                         and a[pair].get(key) is not None and b[pair].get(key) is not None]
                changes.append({'stratum': stratum, 'from': left, 'to': right, 'metric': key,
                                'paired_coverage': len(delta), 'total': len(a),
                                'mean_delta_to_minus_from': mean(delta) if delta else '',
                                'median_delta_to_minus_from': median(delta) if delta else ''})
    csv_file(destination / '分场景汇总.csv', list(grouped[0]), grouped)
    csv_file(destination / '配对差值.csv', list(changes[0]), changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--name', default='第一阶段')
    parser.add_argument('--boards-only', action='store_true')
    parser.add_argument('--lock-evaluators', action='store_true')
    parser.add_argument('--pair-index', type=int, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(4)
    settings = json.loads((ROOT / 'configs/stage1.json').read_text(encoding='utf-8'))
    if args.lock_evaluators:
        write_json(ROOT / 'configs/evaluator-lock.json', evaluator_manifest(settings))
        return
    samples = json.loads(verified(settings['samples']).read_text(encoding='utf-8'))
    if args.pair_index and (min(args.pair_index) < 0 or max(args.pair_index) >= len(samples)):
        parser.error('Pair index outside the locked sample list')
    cells = output_cells(samples, settings, pair_indices=args.pair_index)
    destination = ROOT / 'report' / args.name
    destination.mkdir(parents=True)
    for part in ('review', 'blind', 'per_sample', 'overlays'):
        (destination / part).mkdir()
    build_boards(cells, destination)
    if not args.boards_only:
        summarize(evaluate(cells, settings, destination, args.device), destination)


if __name__ == '__main__':
    main()
