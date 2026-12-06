#!/usr/bin/env python3
"""Parallel deterministic selection of up to 192 XHS single-person train pairs + V2 FaceID feature cache.

Reuses all existing SMPL-X, SDPose, Qwen condition, and Target Latent caches from the existing
XHS single-person experiment without re-running geometry, SAM, or DINO. Uses multi-process CPU
workers (2 ORT threads/worker) to audit all 512 train + 64 test pairs in ~30 seconds.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.canvas_contract import CanvasSpec
from src.pose_control.native_faceid.contracts import FaceIDConfig
from src.pose_control.native_faceid.encoder import (
    FaceIDFeatureCache,
    FrozenMultiLevelFaceIDEncoder,
    roi_fingerprint,
)
from src.pose_control.native_faceid.routing import build_faceid_routing_from_native
from src.pose_control.qwen21_full.native_full_assets import read_record
from src.pose_control.qwen21_full.native_local_condition import LOCAL_SCHEMA
from src.pose_control.qwen21_full.native_v5.contracts import DETAIL_SCHEMA, NativeDetailReferencesV5
from src.pose_control.qwen21_full.native_v5.data import read_sidecar

OLD_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single)/'
NEW_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single-rl)/'

_WORKER_ENCODER = None
_WORKER_CFG = None


def remap_path(path_str: str) -> str:
    if isinstance(path_str, str) and path_str.startswith(OLD_DS_PREFIX):
        candidate = path_str.replace(OLD_DS_PREFIX, NEW_DS_PREFIX, 1)
        if not Path(path_str).exists() and Path(candidate).exists():
            return candidate
    return path_str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def extract_note_id(rgb_path: str) -> str:
    p = Path(rgb_path)
    if p.parent.name and p.parent.name != 'images':
        return p.parent.name
    return p.stem.split('_')[0]


def detail_face_box_px(detail_rec, image_wh: tuple[int, int]) -> tuple[float, float, float, float] | None:
    if detail_rec is None or not bool(detail_rec.valid[0, 0].item()):
        return None
    w, h = image_wh
    box = detail_rec.boxes[0, 0].detach().cpu().float().tolist()
    if max(box) <= 1.5:
        return (box[0] * w, box[1] * h, box[2] * w, box[3] * h)
    return (box[0], box[1], box[2], box[3])


def load_verified_rgb(record: dict) -> tuple[Image.Image, Path]:
    resolved = Path(remap_path(record['path']))
    if not resolved.is_file():
        raise FileNotFoundError(f'Missing RGB asset: {resolved}')
    if sha256_file(resolved) != record['sha256']:
        raise ValueError(f'RGB SHA256 mismatch: {resolved}')
    with Image.open(resolved) as im:
        return im.convert('RGB'), resolved


def write_remapped_v4_manifest(v4_row: dict, out_path: Path) -> dict:
    remapped = json.loads(json.dumps(v4_row))
    for key in ('source_rgb', 'target_rgb'):
        if key in remapped and isinstance(remapped[key], dict) and 'path' in remapped[key]:
            remapped[key]['path'] = remap_path(remapped[key]['path'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(remapped, ensure_ascii=False) + '\n', encoding='utf-8')
    return {'path': str(out_path.resolve()), 'sha256': sha256_file(out_path)}


def _init_worker(antelope_dir: str):
    global _WORKER_ENCODER, _WORKER_CFG
    import onnxruntime as ort

    _OrigSess = ort.InferenceSession

    class _FastSess(_OrigSess):
        def __init__(self, path_or_bytes, sess_options=None, **kwargs):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            super().__init__(path_or_bytes, sess_options=so, **kwargs)

    ort.InferenceSession = _FastSess
    _WORKER_ENCODER = FrozenMultiLevelFaceIDEncoder(
        Path(antelope_dir), providers=('CPUExecutionProvider',), quality_mode='detector_only'
    )
    _WORKER_CFG = FaceIDConfig()


def _encode_source(enc, rgb_record: dict, detail_rec):
    img, _ = load_verified_rgb(rgb_record)
    box_px = detail_face_box_px(detail_rec, img.size)
    rfp = roi_fingerprint(box_px, img.size)
    dets = enc.detect_faces(img)
    res = enc.encode_persons_from_source(
        img, person_boxes_px=[box_px], single_person_scene=True, detections=dets, quality_mode='detector_only'
    )[0]
    if not res['valid'] and box_px is not None and len([d for d in dets if d['score'] >= 0.45]) == 1:
        res = enc.encode_persons_from_source(
            img, person_boxes_px=[None], single_person_scene=True, detections=dets, quality_mode='detector_only'
        )[0]
        rfp = roi_fingerprint(None, img.size)
        box_px = None
    return res, rfp, box_px


def _audit_train_worker(task: dict) -> dict:
    row = task['row']
    pair_id = row['pair_id']
    v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
    local = read_record(v4_row['local'], schema=LOCAL_SCHEMA).validate()
    cond_spec = json.loads(Path(row['qwen_condition']['path']).read_text(encoding='utf-8'))
    tgt_canvas = CanvasSpec.from_record(
        next(im['canvas'] for im in cond_spec['images'] if im['role'] == 'target_pose')
    )
    token_hw = tuple(int(x) for x in tgt_canvas.token_hw)
    routing = build_faceid_routing_from_native(local, token_hw=token_hw, config=_WORKER_CFG)
    tgt_face_tokens = int((routing.person_weights[0, 0] > 0).sum().item())
    tgt_face_weight_sum = float(routing.person_weights[0, 0].sum().item())
    if not bool(local.face_roi_valid[0, 0].item()) or tgt_face_tokens < 1 or tgt_face_weight_sum <= 1e-4:
        return {'status': 'reject', 'reason': 'invalid_or_occluded_target_face_roi', 'pair_id': pair_id}

    detail_rec = read_sidecar(row['detail'], NativeDetailReferencesV5, DETAIL_SCHEMA) if 'detail' in row else None
    src_res, src_rfp, src_box = _encode_source(_WORKER_ENCODER, v4_row['source_rgb'], detail_rec)
    if not src_res['valid']:
        return {'status': 'reject', 'reason': 'source_face_not_detected', 'pair_id': pair_id}
    qb = src_res['quality_breakdown']
    if qb['detection_confidence'] < task['min_det_score']:
        return {'status': 'reject', 'reason': 'low_source_det_score', 'pair_id': pair_id}
    if qb['blur_quality'] < task['min_blur_quality']:
        return {'status': 'reject', 'reason': 'blurry_source_face', 'pair_id': pair_id}

    # Audit Target GT face identity (strictly for dataset filtering, NEVER fed into model!)
    tgt_img, _ = load_verified_rgb(v4_row['target_rgb'])
    tgt_dets = [d for d in _WORKER_ENCODER.detect_faces(tgt_img) if d['score'] >= 0.30]
    if not tgt_dets:
        return {'status': 'reject', 'reason': 'target_face_not_detected_audit', 'pair_id': pair_id}
    best_t = max(tgt_dets, key=lambda d: d['score'])
    tgt_res = _WORKER_ENCODER.encode_persons_from_source(
        tgt_img,
        person_boxes_px=[tuple(float(v) for v in best_t['box'][:4])],
        single_person_scene=True,
        detections=tgt_dets,
        quality_mode='detector_only',
    )[0]
    if not tgt_res['valid']:
        return {'status': 'reject', 'reason': 'target_face_not_detected_audit', 'pair_id': pair_id}
    id_cos = float(np.dot(src_res['global_id'], tgt_res['global_id']))
    if id_cos < task['min_id_cos']:
        return {'status': 'reject', 'reason': 'source_target_identity_mismatch', 'pair_id': pair_id}
    if tgt_res['quality_breakdown']['blur_quality'] < 0.10:
        return {'status': 'reject', 'reason': 'blurry_target_face_audit', 'pair_id': pair_id}

    pose_diversity = float(min(max(1.0 - id_cos, 0.0), 0.55) / 0.55)
    jaw_mag = float(local.jaw_pose[0, 0].abs().sum().item()) if bool(local.jaw_valid[0, 0].item()) else 0.0
    expr_mag = float(local.expression[0, 0].abs().mean().item()) if bool(local.expression_valid[0, 0].item()) else 0.0
    diversity_score = (
        0.40 * pose_diversity
        + 0.25 * qb['blur_quality']
        + 0.20 * qb['detection_confidence']
        + 0.15 * min(1.0, (jaw_mag + expr_mag) * 0.5 + min(tgt_face_tokens, 24) / 24.0)
    )
    return {
        'status': 'ok',
        'row': row,
        'v4_row': v4_row,
        'note_id': extract_note_id(v4_row['source_rgb']['path']),
        'pair_id': pair_id,
        'qwen_cache_key': task['qwen_cache_key'],
        'qwen_cache_entry': task['qwen_cache_entry'],
        'token_hw': list(token_hw),
        'target_face_tokens': tgt_face_tokens,
        'source_target_id_cos': round(id_cos, 4),
        'diversity_score': round(diversity_score, 4),
        'src_res': src_res,
        'src_rfp': src_rfp,
        'src_box': None if src_box is None else [round(float(x), 2) for x in src_box],
        'source_person_id': local.metadata[0]['target_person_ids'][0],
        'source_person_index': int(local.source_indices[0, 0].item()),
    }


def _prepare_test_worker(task: dict) -> dict:
    row = task['row']
    pair_id = row['pair_id']
    v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
    local = read_record(v4_row['local'], schema=LOCAL_SCHEMA).validate()
    cond_spec = json.loads(Path(row['qwen_condition']['path']).read_text(encoding='utf-8'))
    tgt_canvas = CanvasSpec.from_record(
        next(im['canvas'] for im in cond_spec['images'] if im['role'] == 'target_pose')
    )
    token_hw = tuple(int(x) for x in tgt_canvas.token_hw)
    routing = build_faceid_routing_from_native(local, token_hw=token_hw, config=_WORKER_CFG)
    tgt_face_tokens = int((routing.person_weights[0, 0] > 0).sum().item())
    detail_rec = read_sidecar(row['detail'], NativeDetailReferencesV5, DETAIL_SCHEMA) if 'detail' in row else None
    src_res, src_rfp, src_box = _encode_source(_WORKER_ENCODER, v4_row['source_rgb'], detail_rec)
    return {
        'row': row,
        'v4_row': v4_row,
        'note_id': extract_note_id(v4_row['source_rgb']['path']),
        'pair_id': pair_id,
        'qwen_cache_key': task['qwen_cache_key'],
        'qwen_cache_entry': task['qwen_cache_entry'],
        'token_hw': list(token_hw),
        'target_face_tokens': tgt_face_tokens,
        'src_res': src_res,
        'src_rfp': src_rfp,
        'src_box': None if src_box is None else [round(float(x), 2) for x in src_box],
        'source_person_id': local.metadata[0]['target_person_ids'][0],
        'source_person_index': int(local.source_indices[0, 0].item()),
    }


def main(argv=None):
    t0 = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--source-exp',
        type=Path,
        default=Path('/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1'),
    )
    p.add_argument(
        '--out-dir',
        type=Path,
        default=Path('/data/shangguanrz/pic-edit-experiments/one/native-v911-single-faceid-xhs-90min'),
    )
    p.add_argument(
        '--antelope-dir',
        type=Path,
        default=Path('/data/shangguanrz/pic-edit-models/repo-models/antelopev2'),
    )
    p.add_argument('--max-train-pairs', type=int, default=192)
    p.add_argument('--min-id-cos', type=float, default=0.40)
    p.add_argument('--min-blur-quality', type=float, default=0.15)
    p.add_argument('--min-det-score', type=float, default=0.45)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.out_dir / 'data'
    v4_dir = data_dir / 'v4_remapped'
    cache_dir = args.out_dir / 'faceid_cache'
    data_dir.mkdir(parents=True, exist_ok=True)
    v4_dir.mkdir(parents=True, exist_ok=True)

    qwen_entries = json.loads((args.source_exp / 'cache/index.json').read_text(encoding='utf-8'))['entries']
    train_rows_raw = [
        json.loads(line)
        for line in (args.source_exp / 'data/train.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    test_rows_raw = [
        json.loads(line)
        for line in (args.source_exp / 'data/test.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]

    rejected_counts: dict[str, int] = defaultdict(int)
    train_tasks = []
    for row in train_rows_raw:
        qk = f'xiaohongshu_train\x00{row["pair_id"]}'
        if qk not in qwen_entries:
            rejected_counts['missing_qwen_cache'] += 1
            continue
        train_tasks.append({
            'row': row,
            'qwen_cache_key': qk,
            'qwen_cache_entry': qwen_entries[qk],
            'min_id_cos': args.min_id_cos,
            'min_blur_quality': args.min_blur_quality,
            'min_det_score': args.min_det_score,
        })

    test_tasks = [
        {'row': row, 'qwen_cache_key': f'xiaohongshu_test\x00{row["pair_id"]}',
         'qwen_cache_entry': qwen_entries[f'xiaohongshu_test\x00{row["pair_id"]}']}
        for row in test_rows_raw
    ]

    candidates_by_note: dict[str, list[dict]] = defaultdict(list)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context('spawn'),
        initializer=_init_worker,
        initargs=(str(args.antelope_dir),),
    ) as pool:
        for done_i, res in enumerate(pool.map(_audit_train_worker, train_tasks, chunksize=4), 1):
            if res['status'] != 'ok':
                rejected_counts[res['reason']] += 1
            else:
                candidates_by_note[res['note_id']].append(res)
            if done_i % 128 == 0 or done_i == len(train_tasks):
                print(f'[audit train {done_i}/{len(train_tasks)}] eligible={sum(len(v) for v in candidates_by_note.values())} elapsed={time.monotonic()-t0:.1f}s', flush=True)
        test_items = list(pool.map(_prepare_test_worker, test_tasks, chunksize=4))
        print(f'[audit test {len(test_items)}/{len(test_tasks)}] elapsed={time.monotonic()-t0:.1f}s', flush=True)

    # Read encoder provenance cleanly after pool finishes
    _init_worker(str(args.antelope_dir))
    prov = _WORKER_ENCODER.provenance()
    cache = FaceIDFeatureCache(cache_dir)

    # Deterministic note-balanced round-robin selection up to max_train_pairs
    for note_id in candidates_by_note:
        candidates_by_note[note_id].sort(key=lambda item: (-item['diversity_score'], item['pair_id']))
    sorted_notes = sorted(candidates_by_note.keys())
    selected_train: list[dict] = []
    round_idx = 0
    while len(selected_train) < args.max_train_pairs:
        added = False
        for note_id in sorted_notes:
            bucket = candidates_by_note[note_id]
            if round_idx < len(bucket):
                selected_train.append(bucket[round_idx])
                added = True
                if len(selected_train) >= args.max_train_pairs:
                    break
        if not added:
            break
        round_idx += 1

    cache_index: dict[str, dict] = {}

    def finalize_split(items: list[dict], manifest_out: Path, split_name: str):
        out_lines = []
        for item in items:
            pair_id = item['pair_id']
            row = json.loads(json.dumps(item['row']))
            row['v4_manifest'] = write_remapped_v4_manifest(item['v4_row'], v4_dir / f'{pair_id}.jsonl')
            row['qwen_cache'] = item['qwen_cache_entry']['file']
            row['qwen_cache_key'] = item['qwen_cache_key']

            src_sha = item['v4_row']['source_rgb']['sha256']
            pid = item['source_person_id']
            src_slot = item['source_person_index']
            rfp = item['src_rfp']
            cache_path = cache.save(
                source_sha256=src_sha,
                person_id=pid,
                provenance=prov,
                result=item['src_res'],
                source_person_index=src_slot,
                roi_fingerprint_val=rfp,
            )
            cache_index[f'{split_name}:{pair_id}'] = {
                'split': split_name,
                'pair_id': pair_id,
                'note_id': item['note_id'],
                'source_rgb_sha256': src_sha,
                'person_id': pid,
                'source_person_index': src_slot,
                'roi_fingerprint': rfp,
                'roi_box_px': item['src_box'],
                'cache_file': str(cache_path.resolve()),
                'valid': bool(item['src_res']['valid']),
                'quality': float(item['src_res']['quality']),
                'quality_breakdown': item['src_res']['quality_breakdown'],
                'matching': item['src_res']['matching'],
                'target_face_tokens': item['target_face_tokens'],
                'token_hw': item['token_hw'],
            }
            row['faceid_cache'] = {
                'path': str(cache_path.resolve()),
                'source_sha256': src_sha,
                'person_id': pid,
                'source_person_index': src_slot,
                'roi_fingerprint': rfp,
            }
            out_lines.append(json.dumps(row, ensure_ascii=False))
        manifest_out.write_text('\n'.join(out_lines) + '\n', encoding='utf-8')

    finalize_split(selected_train, data_dir / 'train_192.jsonl', 'train')
    finalize_split(test_items, data_dir / 'test_64.jsonl', 'test')

    (cache_dir / 'index.json').write_text(
        json.dumps({'provenance': prov, 'entries': cache_index}, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    note_hist = defaultdict(int)
    for item in selected_train:
        note_hist[item['note_id']] += 1
    selection_report = {
        'source_experiment': str(args.source_exp),
        'dataset_path_remap': {OLD_DS_PREFIX: NEW_DS_PREFIX},
        'train_total_pool': len(train_rows_raw),
        'train_eligible_pool': sum(len(v) for v in candidates_by_note.values()),
        'train_selected': len(selected_train),
        'train_unique_notes': len(note_hist),
        'train_max_pairs_per_note': max(note_hist.values()) if note_hist else 0,
        'train_rejected_counts': dict(rejected_counts),
        'train_id_cos_mean': round(float(np.mean([x['source_target_id_cos'] for x in selected_train])), 4),
        'train_id_cos_min': round(float(np.min([x['source_target_id_cos'] for x in selected_train])), 4),
        'train_target_face_tokens_mean': round(float(np.mean([x['target_face_tokens'] for x in selected_train])), 2),
        'test_total': len(test_items),
        'test_valid_source_faces': sum(1 for x in test_items if x['src_res']['valid']),
        'test_valid_target_face_rois': sum(1 for x in test_items if x['target_face_tokens'] > 0),
        'elapsed_sec': round(time.monotonic() - t0, 2),
        'selected_train_pair_ids': [x['pair_id'] for x in selected_train],
        'test_pair_ids': [x['pair_id'] for x in test_items],
        'faceid_encoder_provenance': prov,
    }
    (data_dir / 'selection_192_report.json').write_text(
        json.dumps(selection_report, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(json.dumps({k: v for k, v in selection_report.items() if not k.endswith('_pair_ids')}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
