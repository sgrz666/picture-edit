#!/usr/bin/env python3
"""Full-scale Xiaohongshu single-person strict-SFT dataset builder for Native V9.1.1 FaceID 10k training.

Stages (all atomic & resume-safe, zero modification to existing datasets/experiments):
  1. screen_faceid  : Filter strict SFT pairs (bg>=0.83, l1<=26, col>=0.52, face>=0.38, zero val/test
                      note leakage), extract per-frame GlintR100 Global+Penultimate V2 cache via 16
                      CPU workers, verify source/target face quality & identity match.
  2. build_frames   : Build per-frame Native V4 SMPL-X asset + empty local refs + depth>0 mask +
                      SDPose guide PNG using GPU nvdiffrast (shardable across GPUs; zero DINO/SAM).
  3. build_pairs    : Assemble per-pair Native V4 body.npz + local.npz + v4.jsonl + single_2ref
                      qwen_condition JSON (shardable across GPUs; validates >=4 target face tokens).
  4. encode_qwen    : Encode Qwen-Image-2.1 single_2ref prompt_embeds + reference_latents +
                      target_latent (native resolution for every split; shardable across GPUs).
  5. finalize       : Write verified train_full.jsonl, val_40.jsonl, val_16.jsonl, test_64.jsonl,
                      and prep_summary.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OLD_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single)/'
NEW_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single-rl)/'
PROMPT_TEXT = "Change the person's pose to match <image2>. Preserve the identity, face, clothing and background in <image1>."
PROMPT_SHA = hashlib.sha256(PROMPT_TEXT.encode()).hexdigest()

HIA_BUILDER_PATH = Path(
    '/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1/'
    'source/runtime-v3/experiments/xiaohongshu-region-sdpose-sft-rl/source/native-builders/hia_training.py'
)
SMPLX_MODEL_PATH = Path('/home/shangguanrz/project/pic-edit/add/tools/SMPLest-X/human_models/human_model_files/smplx/SMPLX_NEUTRAL.npz')
MODEL_REPO_ROOT = Path('/home/shangguanrz/project/pic-edit')

_WORKER_ENC = None


def remap_path(path_str: str) -> str:
    if isinstance(path_str, str) and path_str.startswith(OLD_DS_PREFIX):
        cand = path_str.replace(OLD_DS_PREFIX, NEW_DS_PREFIX, 1)
        if not Path(path_str).exists() and Path(cand).exists():
            return cand
    return path_str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def file_ref(path: Path, schema: str | None = None) -> dict:
    r = {'path': str(path.resolve()), 'sha256': sha256_file(path)}
    if schema:
        r['schema'] = schema
    return r


def atomic_write_json(path: Path, obj: object) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)
    return file_ref(path)


def atomic_write_text(path: Path, text: str) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)
    return file_ref(path)


def _lap_var(aligned_bgr: np.ndarray) -> float:
    arr = aligned_bgr.astype(np.float32)
    gray = 0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]
    lap = gray[0:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, 0:-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    return float(np.var(lap))


def _init_face_worker(antelope_dir: str):
    global _WORKER_ENC
    import onnxruntime as ort
    from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder

    _OrigSess = ort.InferenceSession

    class _FastSess(_OrigSess):
        def __init__(self, path_or_bytes, sess_options=None, **kwargs):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            super().__init__(path_or_bytes, sess_options=so, **kwargs)

    ort.InferenceSession = _FastSess
    _WORKER_ENC = FrozenMultiLevelFaceIDEncoder(
        Path(antelope_dir), providers=('CPUExecutionProvider',), quality_mode='detector_only'
    )


def _process_one_frame_faceid(task: tuple[str, str, str, str]) -> dict:
    """Extract & cache GlintR100 Global 512 + Penultimate 49x512 for one unique frame."""
    fid, rgb_path_s, kp_path_s, out_pt_s = task
    out_pt = Path(out_pt_s)
    meta_p = out_pt.with_suffix('.meta.json')
    if out_pt.is_file() and meta_p.is_file():
        return json.loads(meta_p.read_text(encoding='utf-8'))

    enc = _WORKER_ENC
    rgb_p = Path(rgb_path_s)
    with Image.open(rgb_p) as im:
        img = im.convert('RGB')
        w, h = img.size
        rgb_arr = np.asarray(img)
    bgr = rgb_arr[:, :, ::-1].copy()

    # Load SDPose bbox if present to filter person-bound face cleanly
    p_box = None
    kp_p = Path(kp_path_s)
    if kp_p.is_file():
        kp = json.loads(kp_p.read_text(encoding='utf-8'))
        bb = kp.get('bbox_xyxy')
        if bb and len(bb) == 4:
            p_box = [float(x) for x in bb]

    dets = enc.detect_faces(rgb_arr)
    # Prefer highest-score detection whose center sits inside person bbox (with 10% margin)
    chosen = None
    if dets:
        if p_box is not None:
            pw = max(p_box[2] - p_box[0], 1.0)
            ph = max(p_box[3] - p_box[1], 1.0)
            in_box = []
            for d in dets:
                cx = 0.5 * (d['box'][0] + d['box'][2])
                cy = 0.5 * (d['box'][1] + d['box'][3])
                if (p_box[0] - 0.1 * pw) <= cx <= (p_box[2] + 0.1 * pw) and (p_box[1] - 0.1 * ph) <= cy <= (p_box[3] + 0.1 * ph):
                    in_box.append(d)
            pool = in_box if in_box else dets
        else:
            pool = dets
        chosen = max(pool, key=lambda d: d['score'])

    if chosen is None or float(chosen['score']) < 0.30:
        rec = {
            'frame_id': fid, 'valid': False, 'det_score': 0.0 if chosen is None else float(chosen['score']),
            'sharpness': 0.0, 'face_area_ratio': 0.0, 'rgb_sha256': sha256_file(rgb_p),
            'original_hw': [h, w], 'pt_path': None, 'landmarks5': None, 'box': None,
        }
        atomic_write_json(meta_p, rec)
        return rec

    aligned = enc.face_align.norm_crop(bgr, landmark=chosen['landmarks5'], image_size=112)
    g_vec, l_feat = enc.encode_aligned_bgr(aligned)
    sharp = _lap_var(aligned)
    bx = [float(x) for x in chosen['box']]
    area_ratio = max((bx[2] - bx[0]) * (bx[3] - bx[1]), 0.0) / float(max(w * h, 1))
    rgb_sha = sha256_file(rgb_p)

    payload = {
        'schema': 'native_faceid_feature_cache_v2',
        'frame_id': fid,
        'rgb_sha256': rgb_sha,
        'global_id': torch.from_numpy(np.asarray(g_vec, dtype=np.float32)),
        'local_features': torch.from_numpy(np.asarray(l_feat, dtype=np.float32)),
        'valid': True,
        'quality': float(chosen['score']),
        'det_score': float(chosen['score']),
        'sharpness': sharp,
        'box': bx,
    }
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, out_pt)

    rec = {
        'frame_id': fid,
        'valid': True,
        'det_score': float(chosen['score']),
        'sharpness': round(sharp, 2),
        'face_area_ratio': round(area_ratio, 6),
        'rgb_sha256': rgb_sha,
        'original_hw': [h, w],
        'pt_path': str(out_pt.resolve()),
        'pt_sha256': sha256_file(out_pt),
        'landmarks5': [[float(v) for v in pt] for pt in chosen['landmarks5']],
        'box': bx,
    }
    atomic_write_json(meta_p, rec)
    return rec


def stage_screen_faceid(args):
    t0 = time.monotonic()
    ds_root = args.dataset_root
    exp_v1 = args.expanded_v1
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fid_dir = out_dir / 'faceid_frames'
    fid_dir.mkdir(parents=True, exist_ok=True)

    geom_summary = json.loads((ds_root / 'geometry/summary.json').read_text(encoding='utf-8'))
    missing_geom = set(geom_summary['missing_frames'])

    # Lock holdout notes from expanded-v1 val + test (ZERO leakage!)
    val_rows = [json.loads(l) for l in (exp_v1 / 'data/val.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in (exp_v1 / 'data/test.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    holdout_prefixes = set(r['pair_id'].split('_')[-1] for r in val_rows + test_rows)
    holdout_notes = set()
    for r in val_rows + test_rows:
        v4 = json.loads(Path(r['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
        sp = Path(remap_path(v4['source_rgb']['path']))
        holdout_notes.add(sp.parent.name)

    # Filter strict SFT pairs from xiaohongshu(single-rl)/pairs/pairs.jsonl
    all_pairs = [json.loads(l) for l in (ds_root / 'pairs/pairs.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    candidates = []
    for p in all_pairs:
        if p.get('disk_status') != 'complete':
            continue
        sf, tf = p['source_frame_id'], p['target_frame_id']
        nid = p['note_id']
        if sf in missing_geom or tf in missing_geom:
            continue
        if nid in holdout_notes or nid[:8] in holdout_prefixes:
            continue
        sc = p.get('screen') or {}
        if (
            (sc.get('bg_sim') or 0.0) >= 0.83
            and (sc.get('l1_bg') or 999.0) <= 26.0
            and (sc.get('person_col_sim') or 0.0) >= 0.52
            and (sc.get('face_sim') or 0.0) >= 0.38
        ):
            # Verify geometry files exist on disk
            s_smpl = ds_root / f'geometry/smplx/sdpose_opt/{nid}/{sf}.pt'
            t_smpl = ds_root / f'geometry/smplx/sdpose_opt/{nid}/{tf}.pt'
            s_kp = ds_root / f'geometry/skeleton/sdpose_2d_kp/{nid}/{sf}_keypoints.json'
            t_kp = ds_root / f'geometry/skeleton/sdpose_2d_kp/{nid}/{tf}_keypoints.json'
            s_dep = ds_root / f'geometry/depth/sdpose_opt/{nid}/{sf}_depth.png'
            t_sk = ds_root / f'geometry/skeleton/sdpose_2d/{nid}/{tf}_skeleton.png'
            if s_smpl.is_file() and t_smpl.is_file() and s_kp.is_file() and t_kp.is_file() and s_dep.is_file() and t_sk.is_file():
                candidates.append(p)

    # Collect unique frames (train strict SFT + val + test)
    frame_tasks: dict[str, tuple[str, str, str, str]] = {}
    for p in candidates:
        nid = p['note_id']
        for fk, rk in (('source_frame_id', 'source_rgb_path'), ('target_frame_id', 'target_rgb_path')):
            fid = p[fk]
            if fid not in frame_tasks:
                kp_p = ds_root / f'geometry/skeleton/sdpose_2d_kp/{nid}/{fid}_keypoints.json'
                frame_tasks[fid] = (fid, remap_path(p[rk]), str(kp_p), str(fid_dir / f'{fid}.pt'))

    # Also add val_40 and test_64 source/target frames so val/test have V2 caches too!
    for r in val_rows + test_rows:
        v4 = json.loads(Path(r['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
        for rk in ('source_rgb', 'target_rgb'):
            rp = Path(remap_path(v4[rk]['path']))
            fid = rp.stem
            nid = rp.parent.name
            if fid not in frame_tasks:
                kp_p = ds_root / f'geometry/skeleton/sdpose_2d_kp/{nid}/{fid}_keypoints.json'
                frame_tasks[fid] = (fid, str(rp), str(kp_p), str(fid_dir / f'{fid}.pt'))

    print(
        f'[screen_faceid] strict_sft_candidates={len(candidates)} unique_frames={len(frame_tasks)} '
        f'workers={args.workers}',
        flush=True,
    )

    frame_meta: dict[str, dict] = {}
    ctx = mp.get_context('spawn')
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=ctx, initializer=_init_face_worker, initargs=(str(args.antelope_dir),)
    ) as ex:
        done = 0
        for rec in ex.map(_process_one_frame_faceid, list(frame_tasks.values()), chunksize=8):
            frame_meta[rec['frame_id']] = rec
            done += 1
            if done % 500 == 0 or done == len(frame_tasks):
                print(f'[screen_faceid] frames {done}/{len(frame_tasks)} ({time.monotonic()-t0:.1f}s)', flush=True)

    # Load global_id vectors into memory for fast GlintR100 pair cosine verification
    gvecs = {}
    for fid, rec in frame_meta.items():
        if rec['valid'] and rec['pt_path']:
            d = torch.load(rec['pt_path'], map_location='cpu', weights_only=True)
            gvecs[fid] = d['global_id'].numpy()

    screened = []
    rejected = Counter()
    for p in candidates:
        sf, tf = p['source_frame_id'], p['target_frame_id']
        sm, tm = frame_meta[sf], frame_meta[tf]
        if not sm['valid'] or sm['det_score'] < 0.35:
            rejected['invalid_or_low_source_face'] += 1
            continue
        if sm['sharpness'] < 18.0:
            rejected['blurry_source_face'] += 1
            continue
        if not tm['valid'] or tm['det_score'] < 0.30:
            rejected['invalid_target_face'] += 1
            continue
        cos = float(np.dot(gvecs[sf], gvecs[tf]))
        if cos < 0.38:
            rejected['glint_id_mismatch'] += 1
            continue
        screened.append({
            **p,
            'glint_pair_cos': round(cos, 4),
            'source_face_meta': sm,
            'target_face_meta': tm,
        })

    # Write screened pairs + frame index
    data_dir = out_dir / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        data_dir / 'screened_pairs.jsonl',
        '\n'.join(json.dumps(x, ensure_ascii=False) for x in screened) + '\n',
    )
    atomic_write_json(data_dir / 'frame_faceid_index.json', frame_meta)
    report = {
        'dataset_root': str(ds_root),
        'holdout_notes_excluded': len(holdout_notes),
        'strict_sft_candidates': len(candidates),
        'screened_pairs': len(screened),
        'screened_unique_notes': len(set(x['note_id'] for x in screened)),
        'screened_unique_frames': len(set(x['source_frame_id'] for x in screened) | set(x['target_frame_id'] for x in screened)),
        'rejected': dict(rejected),
        'glint_pair_cos_mean': round(float(np.mean([x['glint_pair_cos'] for x in screened])), 4),
        'glint_pair_cos_min': round(float(np.min([x['glint_pair_cos'] for x in screened])), 4),
        'source_tag_dist': dict(Counter(x.get('source_tag') for x in screened)),
        'elapsed_sec': round(time.monotonic() - t0, 2),
    }
    atomic_write_json(data_dir / 'screening_report.json', report)
    print('[screen_faceid DONE]', json.dumps(report, ensure_ascii=False), flush=True)


def _load_hia_helper():
    spec = importlib.util.spec_from_file_location('xhs_hia_builder', str(HIA_BUILDER_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROOT = MODEL_REPO_ROOT
    return mod


def _frame_policy_dict(fid: str, nid: str, rgb_path: str, rgb_sha: str, orig_hw: list[int], sd: dict, sd_ref: dict, face_lmk5):
    valid = sd['valid_mask134']
    left = sum(valid[92:113]) >= 8
    right = sum(valid[113:134]) >= 8
    points = [p if v else [None, None] for p, v in zip(sd['points134_raw'], valid)]
    return {
        'frame_id': fid,
        'clip_id': nid,
        'group_id': nid,
        'rgb_path': rgb_path,
        'rgb_sha256': rgb_sha,
        'original_hw': orig_hw,
        'candidate': sd['points134_raw'],
        'confidence': sd['scores134_raw'],
        'effective_confidence': sd['scores134_raw'],
        'valid_keypoint_mask': valid,
        'loss_mask': {'body': True, 'face': sum(valid[24:92]) >= 10, 'hand_a': right, 'hand_b': left},
        'hand_raw_pose_usable': {'hand_a': right, 'hand_b': left},
        'hand_body_wrist_indices': {'hand_a': 4, 'hand_b': 7},
        'hand_block_slices': {'hand_a': [113, 134], 'hand_b': [92, 113]},
        'hand_landmarks21': {'hand_a': points[113:134], 'hand_b': points[92:113]},
        'detection': {'primary_box': sd['bbox_xyxy'], 'face': {'landmarks5': face_lmk5}},
        'pose_backend': 'sdpose',
        'annotation_source': sd_ref,
        'sdpose': sd_ref,
    }


def holdout_pairs(expanded, frame_meta):
    """Keep the original split and prompt, rebuild all pixel-dependent assets."""
    for split in ('val', 'test'):
        for line in (expanded / f'data/{split}.jsonl').read_text(encoding='utf8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ref = row['v4_manifest']
            if sha256_file(Path(ref['path'])) != ref['sha256']:
                raise ValueError('Holdout manifest SHA mismatch')
            v = json.loads(Path(ref['path']).read_text(encoding='utf8'))
            src, tgt = [Path(remap_path(v[k]['path'])) for k in ('source_rgb', 'target_rgb')]
            for key, rgb in [('source_rgb', src), ('target_rgb', tgt)]:
                if frame_meta[rgb.stem]['rgb_sha256'] != v[key]['sha256']:
                    raise ValueError(f'Holdout RGB mismatch: {rgb}')
            prompt_ref = row['qwen_condition']
            if sha256_file(Path(prompt_ref['path'])) != prompt_ref['sha256']:
                raise ValueError('Holdout prompt reference SHA mismatch')
            spec = json.loads(Path(prompt_ref['path']).read_text(encoding='utf8'))
            if spec['profile'] != 'single_2ref' or spec['pair_id'] != row['pair_id']:
                raise ValueError('Unexpected holdout condition')
            yield dict(pair_id=row['pair_id'], split=split, note_id=src.parent.name,
                       source_frame_id=src.stem, target_frame_id=tgt.stem,
                       source_rgb_path=str(src), target_rgb_path=str(tgt),
                       source_face_meta=frame_meta[src.stem], glint_pair_cos=None,
                       holdout_prompt=spec['prompt'])


def all_pairs(args):
    data = args.out_dir / 'data'
    rows = [json.loads(line) for line in (data/'screened_pairs.jsonl').read_text(encoding='utf8').splitlines() if line.strip()]
    rows.extend(holdout_pairs(args.expanded_v1,json.loads((data/'frame_faceid_index.json').read_text(encoding='utf8'))))
    if len({r['pair_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate pair ID across splits')
    return rows


def stage_build_frames(args):
    """Build per-frame Native V4 SMPL-X asset, empty references, SMPL-X silhouette mask, and SDPose guide."""
    t0 = time.monotonic()
    from src.pose_control.qwen21_full.dual_hi4d_geometry import IndependentMeshRasterizer
    from src.pose_control.qwen21_full.native_full_assets import write_record
    from src.pose_control.qwen21_full.native_local_condition import REFERENCE_SCHEMA

    ds_root = args.dataset_root
    out_dir = args.out_dir
    screened = all_pairs(args)
    frame_meta = json.loads((out_dir / 'data/frame_faceid_index.json').read_text(encoding='utf-8'))

    # Unique frames needed by screened pairs
    needed: dict[str, tuple[str, str]] = {}
    for p in screened:
        nid = p['note_id']
        needed[p['source_frame_id']] = (nid, remap_path(p['source_rgb_path']))
        needed[p['target_frame_id']] = (nid, remap_path(p['target_rgb_path']))

    all_fids = sorted(needed.keys())
    shard_fids = [fid for idx, fid in enumerate(all_fids) if idx % args.num_shards == args.shard_id]
    print(f'[build_frames shard {args.shard_id}/{args.num_shards}] total={len(shard_fids)} / {len(all_fids)}', flush=True)

    helper = _load_hia_helper()
    producer = file_ref(Path(__file__).resolve())
    importer = helper.Importer(SMPLX_MODEL_PATH, out_dir / 'data/model_metadata', producer)
    renderer = helper.BoundedRenderer(IndependentMeshRasterizer('cuda'))

    frames_dir = out_dir / 'native_frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    built_ok = 0
    skipped = 0
    failed = 0

    for i, fid in enumerate(shard_fids, 1):
        fdir = frames_dir / fid
        marker = fdir / 'ready.json'
        if marker.is_file():
            skipped += 1
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        nid, rgb_path_s = needed[fid]
        fm = frame_meta[fid]
        try:
            smpl_p = ds_root / f'geometry/smplx/sdpose_opt/{nid}/{fid}.pt'
            kp_p = ds_root / f'geometry/skeleton/sdpose_2d_kp/{nid}/{fid}_keypoints.json'
            dep_p = ds_root / f'geometry/depth/sdpose_opt/{nid}/{fid}_depth.png'
            skel_p = ds_root / f'geometry/skeleton/sdpose_2d/{nid}/{fid}_skeleton.png'
            sd = json.loads(kp_p.read_text(encoding='utf-8'))
            sd_ref = file_ref(kp_p)
            smpl_ref = file_ref(smpl_p)
            rgb_ref = {'path': rgb_path_s, 'sha256': fm['rgb_sha256']}
            frame = _frame_policy_dict(fid, nid, rgb_path_s, fm['rgb_sha256'], fm['original_hw'], sd, sd_ref, fm.get('landmarks5'))

            # Clean stale partial attempt files if any
            orig_npz = fdir / 'original_parameters.npz'
            if orig_npz.exists():
                orig_npz.unlink()
            asset, _ = importer.convert(smpl_ref, {'producer': 'SMPLest-X_sdpose_opt', 'crop': sd_ref}, frame, fdir)
            person_id = f'xiaohongshu:{nid}:0'
            asset['people'][0]['metadata']['person_id'] = person_id
            asset['metadata'].update(
                dataset='xiaohongshu_single',
                camera_id=person_id + ':camera',
                scale_group_id=person_id + ':model',
                geometry_method='smplestx_sdpose_opt',
                original_parameters=smpl_ref,
            )
            asset_p = fdir / 'asset.npz'
            if asset_p.exists():
                asset_p.unlink()
            asset_ref = write_record(asset_p, asset, schema='native_smplx_asset_v4')
            from src.data.canvas_contract import native_pad
            spec = native_pad(frame['original_hw'])

            # Empty source_references (V9.1.1 does not use legacy DINO features)
            refs_obj, _ = helper.source_references(asset, rgb_ref, spec, asset_ref, frame, renderer)
            refs_p = fdir / 'source_references.npz'
            if refs_p.exists():
                refs_p.unlink()
            refs_ref = write_record(refs_p, refs_obj, schema=REFERENCE_SCHEMA)

            # Person silhouette mask from SMPL-X rendered metric depth > 0 (fast & exact!)
            dep_img = cv2.imread(str(dep_p), cv2.IMREAD_UNCHANGED)
            mask_arr = (dep_img > 0).astype(np.uint8) * 255
            mask_p = fdir / 'smplx_mask.png'
            Image.fromarray(mask_arr).save(mask_p, format='PNG')
            mask_ref = file_ref(mask_p)

            # Canvas-aligned SDPose guide image
            with Image.open(skel_p) as im_sk:
                guide_img = spec.image(im_sk.convert('RGB'), fill=(0, 0, 0))
            guide_p = fdir / 'sdpose_guide.png'
            guide_img.save(guide_p, format='PNG')
            guide_ref = file_ref(guide_p)

            # Remove temporary original_parameters.npz to save disk space
            if orig_npz.exists():
                orig_npz.unlink()

            item = {
                'frame_id': fid,
                'note_id': nid,
                'rgb': rgb_ref,
                'canvas': spec.metadata(),
                'canvas_id': spec.fingerprint(),
                'frame_policy': {
                    'frame_id': fid, 'clip_id': nid, 'original_hw': frame['original_hw'],
                    'loss_mask': frame['loss_mask'], 'hand_raw_pose_usable': frame['hand_raw_pose_usable'],
                    'hand_body_wrist_indices': {'hand_a': 4, 'hand_b': 7},
                    'hand_block_slices': {'hand_a': [113, 134], 'hand_b': [92, 113]},
                },
                'artifacts': {
                    'asset': asset_ref,
                    'references': refs_ref,
                    'mask': mask_ref,
                    'guide': guide_ref,
                },
            }
            atomic_write_json(marker, item)
            built_ok += 1
        except Exception as exc:
            failed += 1
            if failed <= 10:
                print(f'[build_frames WARN] {fid}: {exc}', flush=True)
        if i % 200 == 0 or i == len(shard_fids):
            print(
                f'[build_frames s{args.shard_id}] {i}/{len(shard_fids)} ok={built_ok} skip={skipped} fail={failed} '
                f'({time.monotonic()-t0:.1f}s)',
                flush=True,
            )


def stage_build_pairs(args):
    """Assemble per-pair Native V4 body.npz + local.npz + v4.jsonl + single_2ref condition JSON."""
    t0 = time.monotonic()
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.native_faceid.contracts import FaceIDConfig
    from src.pose_control.native_faceid.routing import build_faceid_routing_from_native
    from src.pose_control.qwen21_full.dual_hi4d_geometry import IndependentMeshRasterizer
    from src.pose_control.qwen21_full.native_full_assets import write_record
    from src.pose_control.qwen21_full.native_full_data import assemble_full_cache
    from src.pose_control.qwen21_full.native_v5.conditioning import SCHEMA as COND_SCHEMA

    out_dir = args.out_dir
    screened = all_pairs(args)
    shard_pairs = [p for idx, p in enumerate(screened) if idx % args.num_shards == args.shard_id]
    print(f'[build_pairs shard {args.shard_id}/{args.num_shards}] total={len(shard_pairs)} / {len(screened)}', flush=True)

    helper = _load_hia_helper()
    renderer = helper.BoundedRenderer(IndependentMeshRasterizer('cuda'))
    faceid_cfg = FaceIDConfig()

    frames_dir = out_dir / 'native_frames'
    pairs_dir = out_dir / 'native_pairs'
    conds_dir = out_dir / 'conditions'
    pairs_dir.mkdir(parents=True, exist_ok=True)
    conds_dir.mkdir(parents=True, exist_ok=True)

    frame_cache: dict[str, dict] = {}
    def get_frame(fid: str):
        if fid not in frame_cache:
            mp_f = frames_dir / fid / 'ready.json'
            frame_cache[fid] = json.loads(mp_f.read_text(encoding='utf-8')) if mp_f.is_file() else None
        return frame_cache[fid]

    ok, skip, fail = 0, 0, 0
    for i, p in enumerate(shard_pairs, 1):
        pid = p['pair_id']
        pdir = pairs_dir / pid
        marker = pdir / 'ready.json'
        if marker.is_file():
            skip += 1
            continue
        src = get_frame(p['source_frame_id'])
        tgt = get_frame(p['target_frame_id'])
        if src is None or tgt is None:
            fail += 1
            continue
        try:
            pdir.mkdir(parents=True, exist_ok=True)
            sample, local = assemble_full_cache(
                {
                    'pair_id': pid,
                    'source_asset': src['artifacts']['asset'],
                    'driver_asset': tgt['artifacts']['asset'],
                    'source_canvas': src['canvas'],
                    'target_canvas': tgt['canvas'],
                    'source_masks': [src['artifacts']['mask']],
                    'source_rgb': src['rgb'],
                    'target_rgb': tgt['rgb'],
                    'source_indices': [0, -1],
                    'source_slot_ids': [0, 1],
                    'units': 'model_unit',
                    'scale_status': 'model_scale',
                    'references': src['artifacts']['references'],
                    'expression_mode': 'driver',
                    'distances': 'absent_single_person',
                },
                renderer=renderer,
            )
            fp_tgt = {
                **tgt['frame_policy'],
                'hand_body_wrist_indices': {'hand_a': 4, 'hand_b': 7},
                'hand_block_slices': {'hand_a': [113, 134], 'hand_b': [92, 113]},
            }
            local = helper.apply_regional_validity(local, fp_tgt)
            if not bool(local.face_roi_valid[0, 0].item()):
                fail += 1
                continue

            # Validate target Face ROI has >= 4 active tokens
            tgt_spec = CanvasSpec.from_record(tgt['canvas'])
            th, tw = tgt_spec.token_hw
            cov = F.avg_pool2d(sample['valid_image_mask'][None].float(), 16).flatten(1)
            routing = build_faceid_routing_from_native(local, token_hw=(th, tw), valid_mask=cov, config=faceid_cfg)
            face_tokens = int((routing.person_weights[0, 0] > 0.01).sum().item())
            if face_tokens < 4 and 'split' not in p:
                fail += 1
                continue

            sample['pair_metadata'].update(
                dataset_type='xiaohongshu_native_full_smplx_v4',
                original_note_id=p['note_id'],
            )
            body_p = pdir / 'body.npz'
            local_p = pdir / 'local.npz'
            for fp in (body_p, local_p):
                if fp.exists():
                    fp.unlink()
            body_ref = write_record(body_p, sample, schema='native_full_body_record_v4')
            local_ref = write_record(local_p, local, schema='native_local_condition_v4')

            v4_row = {
                'schema': 'native_full_pair_v4',
                'pair_id': pid,
                'scene_kind': 'single',
                'data_profile': 'full_smplx',
                'body': body_ref,
                'local': local_ref,
                'references': src['artifacts']['references'],
                'source_rgb': src['rgb'],
                'target_rgb': tgt['rgb'],
            }
            v4_ref = atomic_write_text(pdir / 'v4.jsonl', json.dumps(v4_row, ensure_ascii=False) + '\n')

            bank_ref = atomic_write_json(
                pdir / 'prompt-bank.json',
                {
                    'schema': 'xiaohongshu_native_prompt_v1',
                    'pair_id': pid,
                    'compiled_prompt_inference': PROMPT_TEXT,
                    'compiled_prompt_inference_sha256': PROMPT_SHA,
                    'producer': 'fixed_source_identity_target_sdpose',
                },
            )
            cond_obj = {
                'schema': COND_SCHEMA,
                'profile': 'single_2ref',
                'pair_id': pid,
                'primary_source_index': 0,
                'target_canvas_id': tgt['canvas_id'],
                'target_pose_backend': 'sdpose',
                'images': [
                    {'role': 'source', 'file': src['rgb'], 'canvas': src['canvas'], 'canvas_id': src['canvas_id'], 'space': 'original'},
                    {'role': 'target_pose', 'file': tgt['artifacts']['guide'], 'canvas': tgt['canvas'], 'canvas_id': tgt['canvas_id'], 'space': 'canvas'},
                ],
                'prompt': {
                    'text': PROMPT_TEXT,
                    'sha256': PROMPT_SHA,
                    'field': 'compiled_prompt_inference',
                    'bank': bank_ref,
                    'schema': 'xiaohongshu_native_prompt_v1',
                    'pair_id': pid,
                },
            }
            if 'holdout_prompt' in p:
                cond_obj['prompt'] = p['holdout_prompt']
            cond_ref = atomic_write_json(conds_dir / f'{pid}.json', cond_obj)
            rec = {
                'pair_id': pid,
                'note_id': p['note_id'],
                'source_frame_id': p['source_frame_id'],
                'target_frame_id': p['target_frame_id'],
                'source_tag': p.get('source_tag'),
                'glint_pair_cos': p['glint_pair_cos'],
                'target_face_tokens': face_tokens,
                'v4_manifest': v4_ref,
                'qwen_condition': cond_ref,
                'source_canvas': src['canvas'],
                'target_canvas': tgt['canvas'],
                'target_rgb': tgt['rgb'],
                'faceid_cache': {'path': p['source_face_meta']['pt_path'], 'sha256': p['source_face_meta']['pt_sha256']},
            }
            atomic_write_json(marker, rec)
            ok += 1
        except Exception as exc:
            fail += 1
            if fail <= 10:
                print(f'[build_pairs WARN] {pid}: {exc}', flush=True)
        if i % 250 == 0 or i == len(shard_pairs):
            print(
                f'[build_pairs s{args.shard_id}] {i}/{len(shard_pairs)} ok={ok} skip={skip} fail={fail} '
                f'({time.monotonic()-t0:.1f}s)',
                flush=True,
            )


def stage_encode_qwen(args):
    """Encode Qwen-Image-2.1 single_2ref caches (text_encoder + vae only, sharded across GPUs)."""
    t0 = time.monotonic()
    from diffusers import QwenImage21Pipeline
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.qwen21_full.native_full_data import _rgb
    from src.pose_control.qwen21_full.native_v62.conditioning import encode_pair, read_condition

    out_dir = args.out_dir
    pairs_dir = out_dir / 'native_pairs'
    qcache_dir = out_dir / 'qwen_cache'
    qcache_dir.mkdir(parents=True, exist_ok=True)

    ready_files = sorted(pairs_dir.glob('*/ready.json'))
    shard_files = [p for idx, p in enumerate(ready_files) if idx % args.num_shards == args.shard_id]
    print(f'[encode_qwen shard {args.shard_id}/{args.num_shards}] total={len(shard_files)} / {len(ready_files)}', flush=True)

    # Load ONLY text_encoder + vae (skip 40GB transformer!)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model),
        transformer=None,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.text_encoder.requires_grad_(False).eval().to('cuda')
    pipe.vae.requires_grad_(False).eval().to('cuda')

    encoded, skipped = 0, 0
    for i, rf in enumerate(shard_files, 1):
        rec = json.loads(rf.read_text(encoding='utf-8'))
        pid = rec['pair_id']
        marker = qcache_dir / f'{pid}.ready.json'
        if marker.is_file():
            skipped += 1
            continue

        cond_ref = rec['qwen_condition']
        cond = read_condition(cond_ref)
        tgt_spec = CanvasSpec.from_record(rec['target_canvas'])
        src_spec = CanvasSpec.from_record(rec['source_canvas'])
        sample = {
            'target_token_hw': tgt_spec.token_hw,
            'source_token_hw': src_spec.token_hw,
            'tgt_image': _rgb(rec['target_rgb'], tgt_spec),
        }
        with torch.inference_mode():
            pair_tensors = encode_pair(pipe, sample, cond)
        pair_tensors['condition_sha256'] = cond_ref['sha256']
        pt_p = qcache_dir / f'{pid}.pt'
        tmp_pt = pt_p.with_suffix(f'.{os.getpid()}.tmp')
        torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in pair_tensors.items()}, tmp_pt)
        os.replace(tmp_pt, pt_p)
        atomic_write_json(marker, {'pair_id': pid, 'file': file_ref(pt_p), 'reused': False})
        encoded += 1

        if i % 100 == 0 or i == len(shard_files):
            dt = time.monotonic() - t0
            rate = encoded / max(dt, 1.0)
            rem = (len(shard_files) - i) / max(rate, 1e-3) / 60.0 if encoded > 10 else 0.0
            print(
                f'[encode_qwen s{args.shard_id}] {i}/{len(shard_files)} enc={encoded} skip={skipped} '
                f'({rate:.2f} pair/s, eta~{rem:.1f}m)',
                flush=True,
            )


def stage_finalize(args):
    """Assemble final verified train_full.jsonl, val_40.jsonl, val_16.jsonl, test_64.jsonl."""
    out_dir = args.out_dir
    pairs_dir = out_dir / 'native_pairs'
    qcache_dir = out_dir / 'qwen_cache'
    data_dir = out_dir / 'data'
    train_rows = []
    for rf in sorted(pairs_dir.glob('*/ready.json')):
        rec = json.loads(rf.read_text(encoding='utf-8'))
        pid = rec['pair_id']
        qm = qcache_dir / f'{pid}.ready.json'
        if not qm.is_file():
            raise ValueError(f'Missing native Qwen cache for {pid}')
        qinfo = json.loads(qm.read_text(encoding='utf-8'))
        train_rows.append({
            'pair_id': pid,
            'note_id': rec['note_id'],
            'source_tag': rec.get('source_tag'),
            'glint_pair_cos': rec['glint_pair_cos'],
            'target_face_tokens': rec['target_face_tokens'],
            'v4_manifest': rec['v4_manifest'],
            'qwen_condition': rec['qwen_condition'],
            'qwen_cache': qinfo['file'],
            'faceid_cache': rec['faceid_cache'],
        })

    # Never import the old 512px validation/test latents.
    indexed = {row['pair_id']: row for row in train_rows}
    groups = {'val': [], 'test': [], 'train': []}
    for pair in all_pairs(args):
        split = pair.get('split', 'train')
        item = indexed.pop(pair['pair_id'], None)
        if item is None:
            if split != 'train':
                raise ValueError(f'Missing native holdout: {pair["pair_id"]}')
            continue
        groups[split].append(item)
    if indexed:
        raise ValueError('Unexpected pairs in native cache')
    train_rows, val_40, test_64 = groups['train'], groups['val'], groups['test']
    val_16_idx = sorted(set(int(round(i * (len(val_40) - 1) / 15.0)) for i in range(min(16, len(val_40)))))
    val_16 = [val_40[i] for i in val_16_idx]

    if not train_rows or len(val_40) != 40 or len(test_64) != 64:
        raise ValueError('Incomplete train/val_40/test_64 split')
    if {r['note_id'] for r in val_40} & {r['note_id'] for r in test_64}:
        raise ValueError('Validation and test notes overlap')
    # Verify ZERO note overlap between train and val/test
    train_notes = set(r['note_id'] for r in train_rows)
    holdout_notes = set(r['note_id'] for r in val_40 + test_64)
    overlap = train_notes & holdout_notes
    if overlap:
        raise RuntimeError(f'Leakage detected between train and val/test notes: {list(overlap)[:5]}')

    atomic_write_text(data_dir / 'train_full.jsonl', '\n'.join(json.dumps(r, ensure_ascii=False) for r in train_rows) + '\n')
    atomic_write_text(data_dir / 'val_40.jsonl', '\n'.join(json.dumps(r, ensure_ascii=False) for r in val_40) + '\n')
    atomic_write_text(data_dir / 'val_16.jsonl', '\n'.join(json.dumps(r, ensure_ascii=False) for r in val_16) + '\n')
    atomic_write_text(data_dir / 'test_64.jsonl', '\n'.join(json.dumps(r, ensure_ascii=False) for r in test_64) + '\n')

    summary = {
        'train_pairs': len(train_rows),
        'train_unique_notes': len(train_notes),
        'val_40_pairs': len(val_40),
        'val_16_pairs': len(val_16),
        'test_64_pairs': len(test_64),
        'holdout_note_overlap': 0,
        'train_glint_cos_mean': round(float(np.mean([r['glint_pair_cos'] for r in train_rows])), 4),
        'train_target_face_tokens_mean': round(float(np.mean([r['target_face_tokens'] for r in train_rows])), 2),
        'train_source_tags': dict(Counter(r.get('source_tag') for r in train_rows)),
    }
    atomic_write_json(data_dir / 'prep_summary.json', summary)
    files = ('frame_faceid_index.json', 'train_full.jsonl', 'val_40.jsonl', 'test_64.jsonl')
    atomic_write_json(data_dir / 'native_files.json', {
        'policy': 'native_pad', 'files': {name: sha256_file(data_dir / name) for name in files}
    })
    print('[FINALIZE DONE]', json.dumps(summary, ensure_ascii=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('screen_faceid', 'build_frames', 'build_pairs', 'encode_qwen', 'finalize'), required=True)
    p.add_argument('--dataset-root', type=Path, default=Path('/data/shangguanrz/datasets/xiaohongshu(single-rl)'))
    p.add_argument('--expanded-v1', type=Path, default=Path('/data/shangguanrz/pic-edit-experiments/one/xiaohongshu-region-sdpose-sft-rl-20261121-expanded-v1'))
    p.add_argument('--out-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-experiments/one/单人原图分辨率人脸训练缓存'))
    p.add_argument('--antelope-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-models/repo-models/antelopev2'))
    p.add_argument('--model', type=Path, default=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1'))
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--shard-id', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    args = p.parse_args(argv)
    lock = args.out_dir / 'native_pad_v1.json'
    policy = dict(mode='native_pad', multiple=32, dataset=str(args.dataset_root.resolve()),
                  model=str(args.model.resolve()), splits=str(args.expanded_v1.resolve()))
    if args.stage == 'screen_faceid' and not lock.exists():
        if args.out_dir.exists() and any(args.out_dir.iterdir()):
            raise ValueError('Use a fresh --out-dir for native resolution; never reuse legacy caches')
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with lock.open('x', encoding='utf8') as stream:
            json.dump(policy, stream)
    if not lock.is_file() or json.loads(lock.read_text(encoding='utf8')) != policy:
        raise ValueError('Native canvas lock missing or mismatched. Start in a new directory with screen_faceid.')
    if args.stage == 'screen_faceid':
        stage_screen_faceid(args)
    elif args.stage == 'build_frames':
        stage_build_frames(args)
    elif args.stage == 'build_pairs':
        stage_build_pairs(args)
    elif args.stage == 'encode_qwen':
        stage_encode_qwen(args)
    else:
        stage_finalize(args)


if __name__ == '__main__':
    main()
