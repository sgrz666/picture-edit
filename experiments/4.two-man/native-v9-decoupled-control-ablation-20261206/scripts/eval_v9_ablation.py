#!/usr/bin/env python3
"""Official SDPose-Wholebody + GlintR100 + V9 Diagnostics evaluator for Native V9 ablations."""
from __future__ import annotations

import argparse
from itertools import permutations
import json
import math
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.sdpose import (
    DEFAULT_SCORE_THRESHOLD,
    POSE_BACKEND,
    coco17,
    load_scoring_runtime,
    score_people,
    scoring_identity,
    valid_joints,
)

FACE_SLICE = slice(24, 92)
LHAND_SLICE = slice(92, 113)
RHAND_SLICE = slice(113, 134)


class DualFaceEvaluator:
    def __init__(self, antelope_dir: Path):
        from insightface import model_zoo
        from insightface.utils import face_align

        self.face_align = face_align
        self.det = model_zoo.get_model(str(antelope_dir / 'scrfd_10g_bnkps.onnx'), providers=['CPUExecutionProvider'])
        self.rec = model_zoo.get_model(str(antelope_dir / 'glintr100.onnx'), providers=['CPUExecutionProvider'])
        self.det.prepare(ctx_id=-1, input_size=(640, 640))
        self.rec.prepare(ctx_id=-1)

    def detect_faces(self, bgr: np.ndarray) -> list[dict]:
        boxes, kps = self.det.detect(bgr)
        faces = []
        for box, lmk in zip(boxes, kps):
            crop = self.face_align.norm_crop(bgr, landmark=lmk)
            emb = self.rec.get_feat(crop).reshape(-1).astype(np.float32)
            emb = emb / max(float(np.linalg.norm(emb)), 1e-12)
            faces.append({
                'box': [float(v) for v in box[:4].tolist()],
                'score': float(box[4]),
                'center': [0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3])],
                'emb': emb,
            })
        return faces


def _bbox_height(box_xyxy) -> float:
    return max(float(box_xyxy[3] - box_xyxy[1]), 1.0)


def _match_people_to_gt(gt_people: list[dict], pred_people: list[dict], w: int, h: int) -> list[int | None]:
    """Assign each GT person optimally (1-to-1) to a predicted person minimizing Body17 L2 error."""
    n_gt = len(gt_people)
    if n_gt == 0 or len(pred_people) == 0:
        return [None] * n_gt
    cand = pred_people[:max(n_gt, 4)]
    m = len(cand)
    cost = np.full((n_gt, m), 1e6, dtype=np.float64)
    for i, gp in enumerate(gt_people):
        g_pts, g_sc = coco17(gp)
        g_ok = valid_joints(g_pts, g_sc, w, h)
        g_cx = 0.5 * (gp['box_xyxy'][0] + gp['box_xyxy'][2])
        g_cy = 0.5 * (gp['box_xyxy'][1] + gp['box_xyxy'][3])
        for j, pp in enumerate(cand):
            p_pts, p_sc = coco17(pp)
            both = g_ok & valid_joints(p_pts, p_sc, w, h)
            if both.sum() >= 3:
                cost[i, j] = float(np.linalg.norm(g_pts[both] - p_pts[both], axis=1).mean())
            else:
                p_cx = 0.5 * (pp['box_xyxy'][0] + pp['box_xyxy'][2])
                p_cy = 0.5 * (pp['box_xyxy'][1] + pp['box_xyxy'][3])
                cost[i, j] = float(np.hypot(g_cx - p_cx, g_cy - p_cy)) + 500.0

    best_assign = [None] * n_gt
    best_total = float('inf')
    slots = list(range(m)) + [None] * max(0, n_gt - m)
    for perm in permutations(slots, n_gt):
        total = sum(1e7 if p is None else cost[i, p] for i, p in enumerate(perm))
        if total < best_total:
            best_total = total
            best_assign = list(perm)
    return best_assign


def _score_body(gt_people, pred_people, assign, w, h) -> dict:
    pck05_hits, pck10_hits, recall_hits, total_vis = 0, 0, 0, 0
    for i, gp in enumerate(gt_people):
        g_pts, g_sc = coco17(gp)
        g_vis = valid_joints(g_pts, g_sc, w, h)
        denom = int(g_vis.sum())
        if denom == 0:
            continue
        total_vis += denom
        pid = assign[i]
        if pid is None:
            continue
        pp = pred_people[pid]
        p_pts, p_sc = coco17(pp)
        p_vis = valid_joints(p_pts, p_sc, w, h)
        matched = g_vis & p_vis
        recall_hits += int(matched.sum())
        if matched.any():
            scale = _bbox_height(gp['box_xyxy'])
            dist = np.linalg.norm(p_pts[matched] - g_pts[matched], axis=1) / scale
            pck05_hits += int((dist <= 0.05).sum())
            pck10_hits += int((dist <= 0.10).sum())
    return {
        'two_person_detected': int(len(pred_people) >= 2),
        'detected_people': len(pred_people),
        'body_visible_joints': total_vis,
        'body_pck_005': float(pck05_hits / max(total_vis, 1)),
        'body_pck_010': float(pck10_hits / max(total_vis, 1)),
        'body_joint_recall': float(recall_hits / max(total_vis, 1)),
    }


def _score_hands(gt_people, pred_people, assign, w, h) -> dict:
    """Hands42 scoring with fixed target-side visible joints, wrist & hand scale (AGENTS.md Sec 7)."""
    eligible_hands = 0
    detected_hands = 0
    pos_hits, rel_hits, total_joints = 0, 0, 0
    confs = []
    for i, gp in enumerate(gt_people):
        pid = assign[i]
        pp = None if pid is None else pred_people[pid]
        for sl in (LHAND_SLICE, RHAND_SLICE):
            g_pts = np.asarray(gp['points'][sl], dtype=float)
            g_sc = np.asarray(gp['scores'][sl], dtype=float)
            g_vis = valid_joints(g_pts, g_sc, w, h)
            if int(g_vis.sum()) < 5 or not g_vis[0]:
                continue
            pts_ok = g_pts[g_vis]
            hand_scale = float(max(np.ptp(pts_ok[:, 0]), np.ptp(pts_ok[:, 1]), 16.0))
            eligible_hands += 1
            n_j = int(g_vis.sum())
            total_joints += n_j
            if pp is None:
                confs.extend([0.0] * n_j)
                continue
            p_pts = np.asarray(pp['points'][sl], dtype=float)
            p_sc = np.asarray(pp['scores'][sl], dtype=float)
            p_vis = valid_joints(p_pts, p_sc, w, h)
            confs.extend([float(p_sc[k]) if p_vis[k] else 0.0 for k in np.where(g_vis)[0]])
            matched = g_vis & p_vis
            if int(matched.sum()) >= 5 and p_vis[0]:
                detected_hands += 1
            if matched.any():
                dist_global = np.linalg.norm(p_pts[matched] - g_pts[matched], axis=1) / hand_scale
                pos_hits += int((dist_global <= 0.25).sum())
                if p_vis[0]:
                    g_rel = g_pts[matched] - g_pts[0]
                    p_rel = p_pts[matched] - p_pts[0]
                    dist_rel = np.linalg.norm(p_rel - g_rel, axis=1) / hand_scale
                    rel_hits += int((dist_rel <= 0.15).sum())
    return {
        'eligible_hands': eligible_hands,
        'hand_detected_rate': float(detected_hands / max(eligible_hands, 1)) if eligible_hands else None,
        'hand_pos_pck': float(pos_hits / max(total_joints, 1)) if total_joints else None,
        'hand_wrist_rel_pck': float(rel_hits / max(total_joints, 1)) if total_joints else None,
        'hand_mean_conf': float(np.mean(confs)) if confs else None,
    }


def _score_face_geometry(gt_people, pred_people, assign, w, h) -> dict:
    hits, total = 0, 0
    confs = []
    for i, gp in enumerate(gt_people):
        g_pts = np.asarray(gp['points'][FACE_SLICE], dtype=float)
        g_sc = np.asarray(gp['scores'][FACE_SLICE], dtype=float)
        g_vis = valid_joints(g_pts, g_sc, w, h)
        if int(g_vis.sum()) < 10:
            continue
        f_scale = float(max(np.ptp(g_pts[g_vis, 0]), np.ptp(g_pts[g_vis, 1]), 16.0))
        n_j = int(g_vis.sum())
        total += n_j
        pid = assign[i]
        if pid is None:
            confs.extend([0.0] * n_j)
            continue
        pp = pred_people[pid]
        p_pts = np.asarray(pp['points'][FACE_SLICE], dtype=float)
        p_sc = np.asarray(pp['scores'][FACE_SLICE], dtype=float)
        p_vis = valid_joints(p_pts, p_sc, w, h)
        confs.extend([float(p_sc[k]) if p_vis[k] else 0.0 for k in np.where(g_vis)[0]])
        matched = g_vis & p_vis
        if matched.any():
            dist = np.linalg.norm(p_pts[matched] - g_pts[matched], axis=1) / f_scale
            hits += int((dist <= 0.08).sum())
    return {
        'face_lmk_pck': float(hits / max(total, 1)) if total else None,
        'face_mean_conf': float(np.mean(confs)) if confs else None,
    }


def _match_face_identity(gt_faces, src_faces, pred_faces) -> dict:
    """Match target GT faces -> Source A/B embeddings, then evaluate generated faces against Source."""
    if not gt_faces or not src_faces:
        return {'face_det_rate': None, 'face_id_sim_mean': None, 'face_id_sim_min': None, 'face_swap_rate': None}
    # Link each GT face to its true Source face via GlintR100 cosine (same person in SFT pair)
    n_gt = min(len(gt_faces), len(src_faces), 2)
    gt_use = sorted(gt_faces, key=lambda f: f['center'][0])[:n_gt]
    src_use = sorted(src_faces, key=lambda f: f['center'][0])[:len(src_faces)]

    best_src_assign = None
    best_sim = -1e9
    for perm in permutations(range(len(src_use)), n_gt):
        s = sum(float(np.dot(gt_use[i]['emb'], src_use[perm[i]]['emb'])) for i in range(n_gt))
        if s > best_sim:
            best_sim = s
            best_src_assign = perm
    gt_ref_embs = [src_use[best_src_assign[i]]['emb'] for i in range(n_gt)]

    # Match each GT face spatially to nearest detected generated face (within 1.5x face width)
    sims = []
    swaps = 0
    detected = 0
    used_pred = set()
    for i, gf in enumerate(gt_use):
        fw = max(gf['box'][2] - gf['box'][0], gf['box'][3] - gf['box'][1], 24.0)
        best_j, best_d = None, 1e9
        for j, pf in enumerate(pred_faces):
            if j in used_pred:
                continue
            d = float(np.hypot(pf['center'][0] - gf['center'][0], pf['center'][1] - gf['center'][1]))
            if d < best_d and d <= 1.8 * fw:
                best_d = d
                best_j = j
        if best_j is None:
            sims.append(0.0)
            continue
        used_pred.add(best_j)
        detected += 1
        emb = pred_faces[best_j]['emb']
        own_sim = float(np.dot(emb, gt_ref_embs[i]))
        sims.append(own_sim)
        if n_gt == 2:
            other_sim = float(np.dot(emb, gt_ref_embs[1 - i]))
            if other_sim > own_sim + 0.05:
                swaps += 1
    return {
        'face_det_rate': float(detected / n_gt),
        'face_id_sim_mean': float(np.mean(sims)),
        'face_id_sim_min': float(np.min(sims)),
        'face_swap_rate': float(swaps / max(detected, 1)) if detected else 0.0,
    }


def _roi_sharpness(bgr: np.ndarray, boxes_norm, valid_flags) -> float | None:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    vals = []
    boxes_flat = np.asarray(boxes_norm, dtype=float).reshape(-1, 4)
    valid_flat = np.asarray(valid_flags, dtype=bool).reshape(-1)
    for box, ok in zip(boxes_flat, valid_flat):
        if not ok:
            continue
        x0 = max(0, int(round(box[0] * w)))
        y0 = max(0, int(round(box[1] * h)))
        x1 = min(w, int(round(box[2] * w)))
        y1 = min(h, int(round(box[3] * h)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        crop = gray[y0:y1, x0:x1]
        vals.append(float(cv2.Laplacian(crop, cv2.CV_64F).var()))
    return float(np.mean(vals)) if vals else None


def _bg_preservation(gen_bgr: np.ndarray, src_bgr: np.ndarray, gt_people, src_people, valid_rect) -> dict:
    h, w = gen_bgr.shape[:2]
    if src_bgr.shape[:2] != (h, w):
        src_bgr = cv2.resize(src_bgr, (w, h), interpolation=cv2.INTER_AREA)
    mask = np.zeros((h, w), dtype=bool)
    x0, y0, x1, y1 = [int(v) for v in valid_rect]
    mask[y0:y1, x0:x1] = True
    for plist in (gt_people, src_people):
        for p in plist:
            bx0, by0, bx1, by1 = [int(round(v)) for v in p['box_xyxy']]
            mask[max(0, by0 - 12):min(h, by1 + 12), max(0, bx0 - 12):min(w, bx1 + 12)] = False
    if mask.sum() < 100:
        return {'bg_l1_src': None, 'bg_psnr_src': None}
    diff = np.abs(gen_bgr[mask].astype(np.float32) - src_bgr[mask].astype(np.float32))
    l1 = float(diff.mean())
    mse = float((diff ** 2).mean())
    psnr = float(10.0 * math.log10((255.0 ** 2) / max(mse, 1e-6)))
    return {'bg_l1_src': l1, 'bg_psnr_src': psnr}


def _crop_box(img: Image.Image, box_norm, pad: float = 0.20, out_size: int = 256) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = [float(v) for v in box_norm]
    cx, cy = 0.5 * (x0 + x1) * w, 0.5 * (y0 + y1) * h
    side = max((x1 - x0) * w, (y1 - y0) * h) * (1.0 + 2.0 * pad)
    side = max(side, 48.0)
    left = int(round(max(0.0, min(w - side, cx - 0.5 * side))))
    top = int(round(max(0.0, min(h - side, cy - 0.5 * side))))
    crop = img.crop((left, top, min(w, left + int(round(side))), min(h, top + int(round(side)))))
    return crop.resize((out_size, out_size), Image.Resampling.BICUBIC)


def _make_pair_board(pair_dir: Path, arms: list[str], meta: dict, out_path: Path):
    cols = [('Source', pair_dir / 'source_ref.png'), ('Target GT', pair_dir / 'target_gt.png')]
    for arm in arms:
        p = pair_dir / arm / 'image.png'
        if p.exists():
            cols.append((arm.upper(), p))
    imgs = [(label, Image.open(p).convert('RGB')) for label, p in cols]
    # Resize source to match target aspect for clean grid
    tw, th = imgs[1][1].size
    cell_w = 256
    cell_h = int(round(cell_w * th / tw))
    crop_s = 256

    # Pick largest valid face box and largest valid hand box
    f_boxes = np.asarray(meta['face_boxes_norm'], dtype=float).reshape(-1, 4)
    f_valid = np.asarray(meta['face_roi_valid'], dtype=bool).reshape(-1)
    h_boxes = np.asarray(meta['hand_boxes_norm'], dtype=float).reshape(-1, 4)
    h_valid = np.asarray(meta['hand_roi_valid'], dtype=bool).reshape(-1)

    def _largest(boxes, valid):
        best_b, best_a = None, -1.0
        for b, ok in zip(boxes, valid):
            if not ok:
                continue
            a = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
            if a > best_a:
                best_a = a
                best_b = b
        return best_b

    face_box = _largest(f_boxes, f_valid)
    hand_box = _largest(h_boxes, h_valid)
    header_h = 28
    total_h = header_h + cell_h + (crop_s if face_box is not None else 0) + (crop_s if hand_box is not None else 0)
    board = Image.new('RGB', (cell_w * len(imgs), total_h), (24, 24, 24))
    draw = ImageDraw.Draw(board)

    for idx, (label, img) in enumerate(imgs):
        x = idx * cell_w
        draw.text((x + 8, 6), label, fill=(255, 255, 255))
        full_resized = img.resize((cell_w, cell_h), Image.Resampling.BICUBIC)
        board.paste(full_resized, (x, header_h))
        y = header_h + cell_h
        if face_box is not None:
            src_img = img if idx > 0 else img.resize((tw, th), Image.Resampling.BICUBIC)
            board.paste(_crop_box(src_img, face_box, pad=0.25, out_size=crop_s), (x, y))
            if idx == 0:
                draw.text((x + 6, y + 4), 'Face ROI', fill=(255, 220, 80))
            y += crop_s
        if hand_box is not None:
            src_img = img if idx > 0 else img.resize((tw, th), Image.Resampling.BICUBIC)
            board.paste(_crop_box(src_img, hand_box, pad=0.35, out_size=crop_s), (x, y))
            if idx == 0:
                draw.text((x + 6, y + 4), 'Hand ROI', fill=(80, 230, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path)


def _plot_diagnostics(output_dir: Path, pair_ids: list[str], arms: list[str], out_path: Path):
    """Plot per-step R_b(sigma) and cosine C_ij(sigma) averaged across pairs for E0 vs other arms."""
    # Collect E0 step curves first (and compare arms on late face_roi / hand_roi)
    e0_rms = {}  # (branch, roi, step_idx) -> list of values
    e0_cos = {}  # (pair, roi, step_idx) -> list of values
    e0_hand_attn = {}  # step_idx -> list
    step_sigma = {}

    for pid in pair_ids:
        diag_p = output_dir / pid / 'e0' / 'diagnostics.json'
        if not diag_p.exists():
            continue
        d = json.loads(diag_p.read_text(encoding='utf8'))['diagnostics']
        for r in d.get('roi_records', []):
            st = r['step']
            step_sigma[st] = r['sigma']
            b = r['branch']
            for roi in ('face_roi', 'hand_roi', 'body_only_roi'):
                stats = r['rois'].get(roi, {})
                if stats.get('tokens', 0) > 0:
                    e0_rms.setdefault((b, roi, st), []).append(stats['rms_ratio'])
        for r in d.get('cosine_records', []):
            st = r['step']
            pair = r['pair']
            for roi in ('face_roi', 'hand_roi', 'body_only_roi'):
                v = r['rois'].get(roi)
                if v is not None:
                    e0_cos.setdefault((pair, roi, st), []).append(v)
        for r in d.get('hand_attention_records', []):
            st = r['step']
            if r.get('tokens', 0) > 0:
                e0_hand_attn.setdefault(st, []).append(r['rms_ratio'])

    if not step_sigma:
        return
    steps = sorted(step_sigma)
    prog = [1.0 - step_sigma[s] for s in steps]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    # Panel 1: Face ROI RMS ratio across progress
    ax = axes[0]
    for b, color in (('body', '#d62728'), ('poselink', '#ff7f0e'), ('face', '#1f77b4')):
        ys = [float(np.mean(e0_rms[(b, 'face_roi', s)])) if (b, 'face_roi', s) in e0_rms else np.nan for s in steps]
        ax.plot(prog, ys, marker='o', markersize=3, label=b, color=color)
    ax.set_title('E0 Baseline: Face ROI Residual Ratio $R_b$')
    ax.set_xlabel('Denoising Progress $1 - \\sigma$')
    ax.set_ylabel('RMS Ratio $\\mathrm{RMS}(\\Delta H_b)/\\mathrm{RMS}(H_l)$')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 2: Hand ROI RMS ratio across progress
    ax = axes[1]
    for b, color in (('body', '#d62728'), ('poselink', '#ff7f0e')):
        ys = [float(np.mean(e0_rms[(b, 'hand_roi', s)])) if (b, 'hand_roi', s) in e0_rms else np.nan for s in steps]
        ax.plot(prog, ys, marker='o', markersize=3, label=b + ' (block out)', color=color)
    ys_h = [float(np.mean(e0_hand_attn[s])) if s in e0_hand_attn else np.nan for s in steps]
    ax.plot(prog, ys_h, marker='s', markersize=3, linestyle='--', label='contact_hand (attn)', color='#2ca02c')
    ax.set_title('E0 Baseline: Hand ROI Residual Ratio $R_b$')
    ax.set_xlabel('Denoising Progress $1 - \\sigma$')
    ax.set_ylabel('RMS Ratio')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 3: Pairwise Cosine Similarity C_ij across progress
    ax = axes[2]
    for (pair, roi, label, color) in (
        ('body__vs__face', 'face_roi', 'cos(body, face) @ face_roi', '#1f77b4'),
        ('face__vs__poselink', 'face_roi', 'cos(face, poselink) @ face_roi', '#9467bd'),
        ('body__vs__poselink', 'hand_roi', 'cos(body, poselink) @ hand_roi', '#d62728'),
        ('body__vs__poselink', 'body_only_roi', 'cos(body, poselink) @ body_roi', '#ff7f0e'),
    ):
        ys = []
        for s in steps:
            vals = e0_cos.get((pair, roi, s))
            if vals is None:
                a, b = pair.split('__vs__')
                vals = e0_cos.get((f'{b}__vs__{a}', roi, s))
            ys.append(float(np.mean(vals)) if vals else np.nan)
        ax.plot(prog, ys, marker='o', markersize=3, label=label, color=color)
    ax.axhline(0.0, color='black', linestyle=':', linewidth=1)
    ax.set_title('E0 Baseline: Same-Space Cosine Similarity $C_{ij}$')
    ax.set_xlabel('Denoising Progress $1 - \\sigma$')
    ax.set_ylabel('Cosine Similarity')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description='Evaluate Native V9 ablation sweep with SDPose + GlintR100 + Diagnostics.')
    p.add_argument('--sweep-dir', type=Path, required=True)
    p.add_argument('--report-dir', type=Path, required=True)
    p.add_argument('--arms', default='e0,e1')
    p.add_argument('--antelope-dir', type=Path, default=Path('/data/shangguanrz/pic-edit-models/repo-models/antelopev2'))
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args(argv)

    arms = [x.strip().lower() for x in args.arms.split(',') if x.strip()]
    sweep_manifest = json.loads((args.sweep_dir / 'sweep_manifest.json').read_text(encoding='utf8'))
    pair_ids = list(sweep_manifest['pairs'].keys())

    print(f'[Eval] Loading SDPose-Wholebody + YOLO11x on {args.device}...', flush=True)
    sdpose_rt = load_scoring_runtime(device=args.device)
    face_eval = DualFaceEvaluator(args.antelope_dir)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    per_pair_arm = []
    diag_agg = {}

    for pid in pair_ids:
        pair_dir = args.sweep_dir / pid
        meta = json.loads((pair_dir / 'pair_meta.json').read_text(encoding='utf8'))
        gt_bgr = cv2.imread(str(pair_dir / 'target_gt.png'))
        src_bgr = cv2.imread(str(pair_dir / 'source_ref.png'))
        h, w = gt_bgr.shape[:2]

        gt_people = score_people(gt_bgr, sdpose_rt, sort_by='area')[:2]
        src_people = score_people(src_bgr, sdpose_rt, sort_by='area')[:2]
        gt_faces = face_eval.detect_faces(gt_bgr)
        src_faces = face_eval.detect_faces(src_bgr)

        for arm in arms:
            img_path = pair_dir / arm / 'image.png'
            diag_path = pair_dir / arm / 'diagnostics.json'
            if not img_path.exists():
                continue
            gen_bgr = cv2.imread(str(img_path))
            pred_people = score_people(gen_bgr, sdpose_rt, sort_by='area')
            assign = _match_people_to_gt(gt_people, pred_people, w, h)
            pred_faces = face_eval.detect_faces(gen_bgr)

            body_m = _score_body(gt_people, pred_people, assign, w, h)
            hand_m = _score_hands(gt_people, pred_people, assign, w, h)
            face_geo_m = _score_face_geometry(gt_people, pred_people, assign, w, h)
            face_id_m = _match_face_identity(gt_faces, src_faces, pred_faces)
            bg_m = _bg_preservation(gen_bgr, src_bgr, gt_people, src_people, meta['valid_rect'])
            f_sharp = _roi_sharpness(gen_bgr, meta['face_boxes_norm'], meta['face_roi_valid'])
            h_sharp = _roi_sharpness(gen_bgr, meta['hand_boxes_norm'], meta['hand_roi_valid'])

            row = {
                'pair_id': pid,
                'arm': arm,
                **body_m,
                **hand_m,
                **face_geo_m,
                **face_id_m,
                **bg_m,
                'face_sharpness': f_sharp,
                'hand_sharpness': h_sharp,
            }
            if diag_path.exists():
                d_json = json.loads(diag_path.read_text(encoding='utf8'))['diagnostics']
                row['diagnostics_summary'] = d_json['summary']
                if d_json.get('hand_impact_records'):
                    row['hand_impact_records'] = d_json['hand_impact_records']
            per_pair_arm.append(row)

        _make_pair_board(pair_dir, arms, meta, args.report_dir / 'boards' / f'board_{pid}.png')

    # Aggregate metrics per arm
    metric_keys = [
        'two_person_detected', 'body_pck_005', 'body_pck_010', 'body_joint_recall',
        'hand_detected_rate', 'hand_pos_pck', 'hand_wrist_rel_pck', 'hand_mean_conf', 'hand_sharpness',
        'face_det_rate', 'face_id_sim_mean', 'face_id_sim_min', 'face_swap_rate', 'face_lmk_pck', 'face_mean_conf', 'face_sharpness',
        'bg_l1_src', 'bg_psnr_src',
    ]
    arm_summary = {}
    for arm in arms:
        rows = [r for r in per_pair_arm if r['arm'] == arm]
        if not rows:
            continue
        agg = {'n_pairs': len(rows)}
        for k in metric_keys:
            vals = [r[k] for r in rows if r.get(k) is not None and math.isfinite(r[k])]
            agg[k] = round(float(np.mean(vals)), 4) if vals else None
        # Aggregate V9 diagnostics
        rms_acc = {}
        cos_acc = {}
        hand_attn_acc = {}
        impact_rows = []
        for r in rows:
            ds = r.get('diagnostics_summary', {})
            for b, ph_map in ds.get('rms_ratio_by_branch_phase_roi', {}).items():
                for ph, roi_map in ph_map.items():
                    for roi, st in roi_map.items():
                        rms_acc.setdefault((b, ph, roi), []).append(st['mean'])
            for pair_k, ph_map in ds.get('cosine_by_pair_phase_roi', {}).items():
                for ph, roi_map in ph_map.items():
                    for roi, st in roi_map.items():
                        cos_acc.setdefault((pair_k, ph, roi), []).append(st['mean'])
            for ph, st in ds.get('hand_attention_by_phase', {}).items():
                hand_attn_acc.setdefault(ph, []).append(st['mean_rms_ratio'])
            impact_rows.extend(r.get('hand_impact_records', []))

        diag_rms = {}
        for (b, ph, roi), vals in sorted(rms_acc.items()):
            diag_rms.setdefault(b, {}).setdefault(ph, {})[roi] = round(float(np.mean(vals)), 4)
        diag_cos = {}
        for (pair_k, ph, roi), vals in sorted(cos_acc.items()):
            diag_cos.setdefault(pair_k, {}).setdefault(ph, {})[roi] = round(float(np.mean(vals)), 4)
        diag_hand_attn = {ph: round(float(np.mean(v)), 4) for ph, v in sorted(hand_attn_acc.items())}

        # Summarize Hand block-output impact on hand_roi
        impact_summary = {}
        if impact_rows:
            by_ph = {}
            cos_body_vals, cos_pl_vals, body_pert_vals = [], [], []
            for ir in impact_rows:
                hr = ir['rois'].get('hand_roi', {})
                if hr.get('tokens', 0) > 0:
                    by_ph.setdefault(ir['phase'], []).append(hr['rms_ratio'])
                cb = ir.get('same_space_cosine_with_native', {}).get('body', {}).get('hand_roi')
                if cb is not None:
                    cos_body_vals.append(cb)
                cp = ir.get('same_space_cosine_with_native', {}).get('poselink', {}).get('hand_roi')
                if cp is not None:
                    cos_pl_vals.append(cp)
                bp = (ir.get('body_perturbation_by_hand') or {}).get('hand_roi', {}).get('rms_ratio')
                if bp is not None:
                    body_pert_vals.append(bp)
            impact_summary = {
                'hand_block_rms_ratio_hand_roi_by_phase': {ph: round(float(np.mean(v)), 4) for ph, v in sorted(by_ph.items())},
                'same_space_cos_hand_block_vs_body_hand_roi': round(float(np.mean(cos_body_vals)), 4) if cos_body_vals else None,
                'same_space_cos_hand_block_vs_poselink_hand_roi': round(float(np.mean(cos_pl_vals)), 4) if cos_pl_vals else None,
                'body_perturbation_by_hand_hand_roi': round(float(np.mean(body_pert_vals)), 4) if body_pert_vals else None,
            }

        agg['diagnostics'] = {
            'rms_ratio': diag_rms,
            'cosine': diag_cos,
            'hand_attn_rms_ratio': diag_hand_attn,
            'hand_block_impact': impact_summary,
        }
        arm_summary[arm] = agg

    _plot_diagnostics(args.sweep_dir, pair_ids, arms, args.report_dir / 'diagnostics_rms_and_cosine.png')

    out_json = {
        'evaluator': {
            'pose_backend': POSE_BACKEND,
            'score_threshold': DEFAULT_SCORE_THRESHOLD,
            'sdpose_identity': scoring_identity(),
            'face_identity_model': 'antelopev2/scrfd_10g_bnkps+glintr100',
        },
        'sweep_manifest': {k: v for k, v in sweep_manifest.items() if k != 'pairs'},
        'pair_ids': pair_ids,
        'arm_summary': arm_summary,
        'per_pair_arm': per_pair_arm,
    }
    (args.report_dir / 'eval_summary.json').write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding='utf8')

    print('\n================ NATIVE V9 ABLATION SUMMARY ================')
    header = f"{'ARM':5s} | {'2P':4s} | {'Body05':6s} {'Body10':6s} | {'HDet':5s} {'HPos':6s} {'HRel':6s} {'HConf':5s} | {'FDet':5s} {'FID':6s} {'FIDm':6s} {'FLmk':6s} {'FShp':6s} | {'BG_L1':6s}"
    print(header)
    print('-' * len(header))
    for arm, s in arm_summary.items():
        def fmt(v, w=6, d=3):
            return '  N/A '.rjust(w) if v is None else f'{v:{w}.{d}f}'
        print(
            f"{arm.upper():5s} | {fmt(s['two_person_detected'],4,2)} | {fmt(s['body_pck_005'])} {fmt(s['body_pck_010'])} | "
            f"{fmt(s['hand_detected_rate'],5,2)} {fmt(s['hand_pos_pck'])} {fmt(s['hand_wrist_rel_pck'])} {fmt(s['hand_mean_conf'],5,3)} | "
            f"{fmt(s['face_det_rate'],5,2)} {fmt(s['face_id_sim_mean'])} {fmt(s['face_id_sim_min'])} {fmt(s['face_lmk_pck'])} {fmt(s['face_sharpness'],6,1)} | "
            f"{fmt(s['bg_l1_src'],6,2)}"
        )
    print('\n================ PHASE-0/V9 RESIDUAL DIAGNOSTICS ================')
    for arm, s in arm_summary.items():
        d = s['diagnostics']
        print(f"\n--- {arm.upper()} ---")
        for b in ('body', 'poselink', 'face', 'total_native'):
            if b in d['rms_ratio']:
                print(f"  R_{b:12s}: {d['rms_ratio'][b]}")
        print(f"  R_hand_attn   : {d['hand_attn_rms_ratio']}")
        for pk in ('body__vs__face', 'face__vs__poselink', 'body__vs__poselink'):
            if pk in d['cosine']:
                print(f"  C_{pk:18s}: {d['cosine'][pk]}")
        if d['hand_block_impact']:
            print(f"  HandBlockImp  : {d['hand_block_impact']}")


if __name__ == '__main__':
    main()
