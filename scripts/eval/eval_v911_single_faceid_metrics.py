#!/usr/bin/env python3
"""Evaluate Native V9.1.1 single-person FaceID test set (FaceID ON vs FaceID OFF).

Two environment-clean stages + merge:
  --stage face   (qwen21 env): GlintR100 Source ID Cosine, independent buffalo_l/w600k_r50.onnx
                 Source ID Cosine, Face Detection Rate, aligned 112x112 Face ROI Sharpness,
                 Target GT Face 5-point landmark distance (diagnostic only), and Background L1.
  --stage sdpose (SDPose venv, AGENTS.md Rule 8): SDPose-Wholebody + YOLO11x Body17 PCK,
                 Hand Detection Rate, and Hand42 PCK.
  --stage merge  Combines face_metrics.json + sdpose_metrics.json into summary_metrics.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OLD_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single)/'
NEW_DS_PREFIX = '/data/shangguanrz/datasets/xiaohongshu(single-rl)/'


def remap_path(path_str: str) -> str:
    if isinstance(path_str, str) and path_str.startswith(OLD_DS_PREFIX):
        cand = path_str.replace(OLD_DS_PREFIX, NEW_DS_PREFIX, 1)
        if not Path(path_str).exists() and Path(cand).exists():
            return cand
    return path_str


def _load_w600k_r50(onnx_path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=['CPUExecutionProvider'])
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    def embed(aligned_bgr_112: np.ndarray) -> np.ndarray:
        rgb = aligned_bgr_112[:, :, ::-1].astype(np.float32)
        blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]
        vec = sess.run([out_name], {inp_name: blob})[0][0].astype(np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-6)

    return embed


def _laplacian_var_112(aligned_bgr_112: np.ndarray) -> float:
    arr = aligned_bgr_112.astype(np.float32)
    gray = 0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]
    lap = gray[0:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, 0:-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    return float(np.var(lap))


def _run_face_stage(args):
    from src.data.canvas_contract import CanvasSpec
    from src.pose_control.native_faceid.encoder import FrozenMultiLevelFaceIDEncoder
    from src.pose_control.qwen21_full.native_full_assets import read_record
    from src.pose_control.qwen21_full.native_local_condition import LOCAL_SCHEMA

    import onnxruntime as ort
    _OrigSess = ort.InferenceSession

    class _FastSess(_OrigSess):
        def __init__(self, path_or_bytes, sess_options=None, **kwargs):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            super().__init__(path_or_bytes, sess_options=so, **kwargs)

    ort.InferenceSession = _FastSess
    enc = FrozenMultiLevelFaceIDEncoder(args.antelope_dir, providers=('CPUExecutionProvider',))
    w600k_embed = _load_w600k_r50(args.w600k_onnx) if args.w600k_onnx.is_file() else None

    gen_manifest = json.loads((args.exp_dir / 'generation_manifest.json').read_text(encoding='utf-8'))
    test_rows = [json.loads(l) for l in (args.exp_dir / 'data/test_64.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    row_by_id = {r['pair_id']: r for r in test_rows}

    on_dir = args.exp_dir / 'images_faceid_on'
    off_dir = args.exp_dir / 'images_faceid_off'
    off_ids = {r['pair_id'] for r in gen_manifest['off_records']}
    on_ids = [r['pair_id'] for r in gen_manifest['on_records']]

    def extract_best_face(img_rgb: Image.Image):
        rgb = np.asarray(img_rgb.convert('RGB'))
        bgr = rgb[:, :, ::-1].copy()
        dets = [d for d in enc.detect_faces(rgb) if d['score'] >= 0.30]
        if not dets:
            return None
        best = max(dets, key=lambda d: d['score'])
        aligned = enc.face_align.norm_crop(bgr, landmark=best['landmarks5'], image_size=112)
        g_glint, _ = enc.encode_aligned_bgr(aligned)
        g_w600k = w600k_embed(aligned) if w600k_embed is not None else None
        return {
            'det_score': float(best['score']),
            'box': best['box'],
            'landmarks5': np.asarray(best['landmarks5'], dtype=np.float32),
            'glint': g_glint,
            'w600k': g_w600k,
            'sharpness': _laplacian_var_112(aligned),
        }

    pair_ref_cache = {}
    for pid in on_ids:
        row = row_by_id[pid]
        v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
        cond_spec = json.loads(Path(row['qwen_condition']['path']).read_text(encoding='utf-8'))
        tgt_canvas = CanvasSpec.from_record(
            next(im['canvas'] for im in cond_spec['images'] if im['role'] == 'target_pose')
        )
        src_canvas = CanvasSpec.from_record(
            next(im['canvas'] for im in cond_spec['images'] if im['role'] == 'source')
        )
        local = read_record(v4_row['local'], schema=LOCAL_SCHEMA).validate()
        with Image.open(remap_path(v4_row['source_rgb']['path'])) as im_s:
            src_raw = im_s.convert('RGB')
            src_can = src_canvas.image(src_raw, fill=(128, 128, 128))
        with Image.open(remap_path(v4_row['target_rgb']['path'])) as im_g:
            gt_can = tgt_canvas.image(im_g.convert('RGB'), fill=(128, 128, 128))
        f_src = extract_best_face(src_raw)
        f_gt = extract_best_face(tgt_canvas.unpad(gt_can))
        gt_arr = np.asarray(gt_can, dtype=np.float32)
        h, w = gt_arr.shape[:2]
        src_arr = np.asarray(src_can.resize((w, h), Image.BICUBIC), dtype=np.float32)
        fg_tgt = (local.person_owner[0, 0].cpu().numpy() > 0.05) | (local.region_masks[0].sum(0).cpu().numpy() > 0.05)
        x0, y0, x1, y1 = tgt_canvas.valid_rect
        valid_rect = np.zeros((h, w), dtype=bool)
        valid_rect[y0:y1, x0:x1] = True
        bg_mask = valid_rect & (~fg_tgt)
        pair_ref_cache[pid] = {
            'f_src': f_src,
            'f_gt': f_gt,
            'gt_arr': gt_arr[y0:y1,x0:x1],
            'src_arr': src_arr[y0:y1,x0:x1],
            'bg_mask': bg_mask[y0:y1,x0:x1],
            'same_canvas': src_canvas.canvas_hw == tgt_canvas.canvas_hw,
        }

    def eval_arm(arm_name: str, img_dir: Path, pair_ids: list[str]) -> list[dict]:
        rows_out = []
        for pid in pair_ids:
            ref = pair_ref_cache[pid]
            with Image.open(img_dir / f'{pid}.png') as im_gen:
                gen_img = im_gen.convert('RGB')
            f_src = ref['f_src']
            f_gt = ref['f_gt']
            f_gen = extract_best_face(gen_img)

            glint_cos = float(np.dot(f_src['glint'], f_gen['glint'])) if (f_src and f_gen) else None
            w600k_cos = (
                float(np.dot(f_src['w600k'], f_gen['w600k']))
                if (f_src and f_gen and f_src['w600k'] is not None and f_gen['w600k'] is not None)
                else None
            )
            # Diagnostic only: 5-point landmark L2 distance normalized by GT face diagonal
            lmk_err = None
            if f_gt and f_gen:
                b = f_gt['box']
                diag = max(float(np.hypot(b[2] - b[0], b[3] - b[1])), 1.0)
                lmk_err = float(np.linalg.norm(f_gen['landmarks5'] - f_gt['landmarks5'], axis=-1).mean() / diag)

            gen_arr = np.asarray(gen_img, dtype=np.float32)
            bg_mask = ref['bg_mask']
            bg_l1_gt = float(np.abs(gen_arr[bg_mask] - ref['gt_arr'][bg_mask]).mean()) if bg_mask.any() else None
            bg_l1_src = (
                float(np.abs(gen_arr[bg_mask] - ref['src_arr'][bg_mask]).mean())
                if (bg_mask.any() and ref['same_canvas'])
                else None
            )

            rows_out.append({
                'pair_id': pid,
                'arm': arm_name,
                'source_face_detected': f_src is not None,
                'gen_face_detected': f_gen is not None,
                'glint_source_cos': glint_cos,
                'w600k_source_cos': w600k_cos,
                'face_sharpness_lapvar': None if f_gen is None else f_gen['sharpness'],
                'face_det_score': None if f_gen is None else f_gen['det_score'],
                'gt_face_lmk5_nme_diag': lmk_err,
                'bg_l1_vs_gt': bg_l1_gt,
                'bg_l1_vs_src': bg_l1_src,
            })
        return rows_out

    paired_ids = [pid for pid in on_ids if pid in off_ids]
    on_all = eval_arm('faceid_on', on_dir, on_ids)
    off_paired = eval_arm('faceid_off', off_dir, paired_ids)

    def summarize(rows: list[dict]) -> dict:
        def _mean(key):
            vals = [r[key] for r in rows if r[key] is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        return {
            'count': len(rows),
            'face_detection_rate': round(float(np.mean([1.0 if r['gen_face_detected'] else 0.0 for r in rows])), 4),
            'glint_source_id_cos': _mean('glint_source_cos'),
            'w600k_source_id_cos': _mean('w600k_source_cos'),
            'face_roi_sharpness': _mean('face_sharpness_lapvar'),
            'gt_face_lmk5_nme_diag': _mean('gt_face_lmk5_nme_diag'),
            'bg_l1_vs_gt': _mean('bg_l1_vs_gt'),
            'bg_l1_vs_src': _mean('bg_l1_vs_src'),
        }

    on_paired = [r for r in on_all if r['pair_id'] in off_ids]
    out = {
        'evaluators': {
            'primary_id': str(args.antelope_dir / 'glintr100.onnx'),
            'independent_second_id': str(args.w600k_onnx) if w600k_embed is not None else None,
        },
        'summary_all_on': summarize(on_all),
        'summary_paired_on': summarize(on_paired),
        'summary_paired_off': summarize(off_paired),
        'per_pair_on': on_all,
        'per_pair_off': off_paired,
    }
    (args.exp_dir / 'face_metrics.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('summary_all_on', 'summary_paired_on', 'summary_paired_off')}, indent=2))


def _run_sdpose_stage(args):
    import cv2
    from src.data.canvas_contract import CanvasSpec
    from src.evaluation.sdpose import (
        DEFAULT_SCORE_THRESHOLD,
        coco17,
        load_scoring_runtime,
        score_people,
        scoring_identity,
        valid_joints,
    )

    rt = load_scoring_runtime(device='cuda:0')
    gen_manifest = json.loads((args.exp_dir / 'generation_manifest.json').read_text(encoding='utf-8'))
    test_rows = [json.loads(l) for l in (args.exp_dir / 'data/test_64.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    row_by_id = {r['pair_id']: r for r in test_rows}

    on_dir = args.exp_dir / 'images_faceid_on'
    off_dir = args.exp_dir / 'images_faceid_off'
    off_ids = {r['pair_id'] for r in gen_manifest['off_records']}
    on_ids = [r['pair_id'] for r in gen_manifest['on_records']]

    # Pre-score Target GT images once with SDPose-Wholebody (AGENTS.md Rule 8)
    gt_cache = {}
    for pid in on_ids:
        row = row_by_id[pid]
        v4_row = json.loads(Path(row['v4_manifest']['path']).read_text(encoding='utf-8').splitlines()[0])
        cond_spec = json.loads(Path(row['qwen_condition']['path']).read_text(encoding='utf-8'))
        tgt_canvas = CanvasSpec.from_record(
            next(im['canvas'] for im in cond_spec['images'] if im['role'] == 'target_pose')
        )
        with Image.open(remap_path(v4_row['target_rgb']['path'])) as im_g:
            gt_can = tgt_canvas.image(im_g.convert('RGB'), fill=(128, 128, 128))
        bgr_gt = cv2.cvtColor(np.asarray(gt_can), cv2.COLOR_RGB2BGR)
        people_gt = score_people(bgr_gt, rt, sort_by='area')
        gt_cache[pid] = (people_gt[0] if people_gt else None, gt_can.size)

    def eval_pose_arm(arm_name: str, img_dir: Path, pair_ids: list[str]) -> list[dict]:
        rows_out = []
        for pid in pair_ids:
            gt_person, (w, h) = gt_cache[pid]
            bgr_gen = cv2.imread(str(img_dir / f'{pid}.png'))
            people_gen = score_people(bgr_gen, rt, sort_by='area')
            gen_person = people_gen[0] if people_gen else None

            body_pck = None
            hand_det_rate = None
            hand_pck = None
            if gt_person is not None:
                gt_b_pts, gt_b_sc = coco17(gt_person)
                gt_b_val = valid_joints(gt_b_pts, gt_b_sc, w, h)
                bx = gt_person['box_xyxy']
                body_scale = max(float(np.hypot(bx[2] - bx[0], bx[3] - bx[1])), 1.0)
                if gt_b_val.any():
                    if gen_person is None:
                        body_pck = 0.0
                    else:
                        gen_b_pts, gen_b_sc = coco17(gen_person)
                        gen_b_val = valid_joints(gen_b_pts, gen_b_sc, w, h)
                        dists = np.linalg.norm(gen_b_pts - gt_b_pts, axis=-1)
                        hits = gt_b_val & gen_b_val & (dists <= 0.10 * body_scale)
                        body_pck = float(hits.sum() / gt_b_val.sum())

                # Hands42 in geometry 134 layout: left hand [92:113], right hand [113:134]
                gt_h_pts = np.asarray(gt_person['points'][92:134], dtype=float)
                gt_h_sc = np.asarray(gt_person['scores'][92:134], dtype=float)
                gt_h_val = valid_joints(gt_h_pts, gt_h_sc, w, h)
                # Check per-hand eligibility (>=5 visible GT joints)
                hand_eligible = []
                hand_detected = []
                hand_pcks = []
                for hs in (slice(0, 21), slice(21, 42)):
                    gv = gt_h_val[hs]
                    if gv.sum() < 5:
                        continue
                    hand_eligible.append(True)
                    if gen_person is None:
                        hand_detected.append(0.0)
                        hand_pcks.append(0.0)
                        continue
                    gp = np.asarray(gen_person['points'][92:134], dtype=float)[hs]
                    gs = np.asarray(gen_person['scores'][92:134], dtype=float)[hs]
                    pv = valid_joints(gp, gs, w, h)
                    det_ok = float(pv.sum() >= 5)
                    hand_detected.append(det_ok)
                    gt_sub = gt_h_pts[hs][gv]
                    hw_span = max(float(np.hypot(np.ptp(gt_sub[:, 0]), np.ptp(gt_sub[:, 1]))), 0.05 * body_scale)
                    dists = np.linalg.norm(gp - gt_h_pts[hs], axis=-1)
                    hits = gv & pv & (dists <= 0.20 * hw_span)
                    hand_pcks.append(float(hits.sum() / gv.sum()))
                if hand_eligible:
                    hand_det_rate = float(np.mean(hand_detected))
                    hand_pck = float(np.mean(hand_pcks))

            rows_out.append({
                'pair_id': pid,
                'arm': arm_name,
                'person_detected': gen_person is not None,
                'body_pck_010': body_pck,
                'hand_det_rate': hand_det_rate,
                'hand_pck_020': hand_pck,
            })
        return rows_out

    paired_ids = [pid for pid in on_ids if pid in off_ids]
    on_all = eval_pose_arm('faceid_on', on_dir, on_ids)
    off_paired = eval_pose_arm('faceid_off', off_dir, paired_ids)
    on_paired = [r for r in on_all if r['pair_id'] in off_ids]

    def summarize(rows: list[dict]) -> dict:
        def _mean(key):
            vals = [r[key] for r in rows if r[key] is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        return {
            'count': len(rows),
            'person_detection_rate': round(float(np.mean([1.0 if r['person_detected'] else 0.0 for r in rows])), 4),
            'body_pck_010': _mean('body_pck_010'),
            'hand_detection_rate': _mean('hand_det_rate'),
            'hand_pck_020': _mean('hand_pck_020'),
        }

    out = {
        'pose_backend': 'sdpose',
        'scoring_identity': {k: v for k, v in scoring_identity().items() if k != 'files'},
        'summary_all_on': summarize(on_all),
        'summary_paired_on': summarize(on_paired),
        'summary_paired_off': summarize(off_paired),
        'per_pair_on': on_all,
        'per_pair_off': off_paired,
    }
    (args.exp_dir / 'sdpose_metrics.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('summary_all_on', 'summary_paired_on', 'summary_paired_off')}, indent=2))


def _run_merge(args):
    face = json.loads((args.exp_dir / 'face_metrics.json').read_text(encoding='utf-8'))
    pose = json.loads((args.exp_dir / 'sdpose_metrics.json').read_text(encoding='utf-8'))

    def delta(on_v, off_v):
        if on_v is None or off_v is None:
            return None
        return round(float(on_v) - float(off_v), 4)

    f_on, f_off = face['summary_paired_on'], face['summary_paired_off']
    p_on, p_off = pose['summary_paired_on'], pose['summary_paired_off']

    merged = {
        'paired_count': f_on['count'],
        'all_on_count': face['summary_all_on']['count'],
        'evaluators': {**face['evaluators'], 'pose': pose['scoring_identity']},
        'paired_comparison': {
            'faceid_off': {**f_off, **{k: v for k, v in p_off.items() if k != 'count'}},
            'faceid_on': {**f_on, **{k: v for k, v in p_on.items() if k != 'count'}},
            'delta_on_minus_off': {
                'glint_source_id_cos': delta(f_on['glint_source_id_cos'], f_off['glint_source_id_cos']),
                'w600k_source_id_cos': delta(f_on['w600k_source_id_cos'], f_off['w600k_source_id_cos']),
                'face_detection_rate': delta(f_on['face_detection_rate'], f_off['face_detection_rate']),
                'face_roi_sharpness': delta(f_on['face_roi_sharpness'], f_off['face_roi_sharpness']),
                'gt_face_lmk5_nme_diag': delta(f_on['gt_face_lmk5_nme_diag'], f_off['gt_face_lmk5_nme_diag']),
                'body_pck_010': delta(p_on['body_pck_010'], p_off['body_pck_010']),
                'hand_detection_rate': delta(p_on['hand_detection_rate'], p_off['hand_detection_rate']),
                'hand_pck_020': delta(p_on['hand_pck_020'], p_off['hand_pck_020']),
                'bg_l1_vs_gt': delta(f_on['bg_l1_vs_gt'], f_off['bg_l1_vs_gt']),
                'bg_l1_vs_src': delta(f_on['bg_l1_vs_src'], f_off['bg_l1_vs_src']),
            },
        },
        'all_on_summary': {**face['summary_all_on'], **{k: v for k, v in pose['summary_all_on'].items() if k != 'count'}},
    }
    (args.exp_dir / 'summary_metrics.json').write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(merged['paired_comparison'], indent=2, ensure_ascii=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp-dir', type=Path, required=True)
    p.add_argument('--stage', choices=('face', 'sdpose', 'merge'), required=True)
    p.add_argument('--antelope-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-models/repo-models/antelopev2'))
    p.add_argument('--w600k-onnx', type=Path, default=Path('/data/shangguanrz/models/insightface/models/buffalo_l/w600k_r50.onnx'))
    args = p.parse_args(argv)
    if args.stage == 'face':
        _run_face_stage(args)
    elif args.stage == 'sdpose':
        _run_sdpose_stage(args)
    else:
        _run_merge(args)


if __name__ == '__main__':
    main()
