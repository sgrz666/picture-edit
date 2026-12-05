#!/usr/bin/env python3
"""Persistent SMPLest-X fitting and TikTok-compatible HIA geometry, without media staging.

Outputs are immutable per-attempt. A frame's record.json is committed only after every
artifact is written and hashed. Failed frames remain explicit; no missing detection can
shift a subsequent frame's parameter index. Existing RGB/pose releases are read only.

REPAIR COPY (hia_geometry_repair_20261031). Byte-identical policy to the frozen
pipeline at experiments/6.qwen-controlnet union/hia_geometry_training_20261029
(pipeline 3e21b2c1d12f369747a6b4f58ed04ac2c78f5ca2319a5133c211bc2565c861b1)
except for two documented deviations, both limited to 13 rejected frames:

1. YOLO receives a BGR uint8 image (ultralytics convention). The frozen run and
   upstream SMPLest-X main/inference.py feed the RGB float32 array returned by
   load_img straight into YOLO.predict; ultralytics re-flips the last axis, so the
   detector saw channel-swapped pixels and degraded borderline detections. With the
   corrected input, 5 of the 13 frames pass the unchanged IoU>=0.3 largest-box gate
   and 2 frames yield no official detection at all, which routes them through the
   already-frozen --fallback-hia-primary path.
2. New --adjudicated-primary-frame-id: for 5 frames where the corrected detector
   still fragments or misses the unambiguous single subject (visual adjudication of
   repair_review_20261031/diagnosis.json + diag PNGs), fit the quality-gated release
   primary box instead of raising. Every such record stores
   box_selection='hia_primary_repair_adjudicated_after_official_disagreement'.

Frame 017323_000023 is deliberately NOT repaired: its release primary box is
contaminated by the LED-screen recaptured face in the background. It stays excluded
with visual evidence instead of being forced into training.

The frozen geometry root is never written; this copy has its own signature, lock,
frame index and failure ledger under --output.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

import numpy as np

SCHEMA = 'hia_geometry_frame_v1'
FROZEN_PIPELINE_SHA256 = '3e21b2c1d12f369747a6b4f58ed04ac2c78f5ca2319a5133c211bc2565c861b1'
DEFAULT_REPO = Path('/home/shangguanrz/project/pic-edit')
DEFAULT_RELEASE = Path('/data/shangguanrz/pic-edit-datasets/HIA_processed_v2_full_20261027/release')
DEFAULT_OUTPUT = Path('/data/shangguanrz/pic-edit-datasets/HIA_geometry_repair_v1_20261031')
PART_GROUPS = ((15,12,22,23,24),(0,3,6,9,13,14),(16,),(18,),
               (20,*range(25,40)),(17,),(19,),(21,*range(40,55)),
               (1,),(4,),(7,10),(2,),(5,),(8,11))
PARAM_KEYS = {'global_orient':'smplx_root_pose','body_pose':'smplx_body_pose',
    'left_hand_pose':'smplx_lhand_pose','right_hand_pose':'smplx_rhand_pose',
    'jaw_pose':'smplx_jaw_pose','betas':'smplx_shape','expression':'smplx_expr',
    'mesh_cam':'smplx_mesh_cam','joint_proj_model':'smplx_joint_proj','transl':'cam_trans'}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def load_frames(manifests):
    rows, seen = [], set()
    for split in ('train', 'val', 'test'):
        with (Path(manifests) / (split + '.jsonl')).open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row['frame_id']
                if key in seen:
                    raise ValueError('duplicate frame across release manifests: ' + key)
                seen.add(key)
                if row.get('split', split) != split:
                    raise ValueError('split mismatch for ' + key)
                row['split'] = split
                rows.append(row)
    return rows


def cache_valid(path, identity_sha256):
    try:
        record = json.loads(Path(path).read_text(encoding='utf-8'))
        return (record.get('schema') == SCHEMA and record.get('status') == 'complete'
            and record.get('identity_sha256') == identity_sha256 and bool(record.get('artifacts'))
            and sha256_file(record['input']['image_path']) == record['input']['image_sha256']
            and all(Path(x['path']).is_file() and sha256_file(x['path']) == x['sha256']
                    for x in record['artifacts'].values()))
    except (OSError, KeyError, ValueError):
        return False


def project_points(points, focal, principal):
    points = np.asarray(points)
    xy = np.full((len(points), 2), np.nan, dtype=np.float64)
    valid = np.isfinite(points).all(1) & (points[:, 2] > 0)
    xy[valid] = points[valid, :2] / (points[valid, 2:3] + 1e-4) * focal + principal
    return xy


def depth_visualization(depth):
    foreground = depth > 0
    output = np.zeros(depth.shape, dtype=np.uint8)
    if foreground.any():
        lo, hi = np.percentile(depth[foreground], [1, 99])
        output[foreground] = (255 if hi <= lo + 1e-8 else
            (1 + np.clip((hi - depth[foreground]) / (hi - lo), 0, 1) * 254).astype(np.uint8))
    return output


def face_part_labels(weights, faces):
    mapping = np.zeros(55, dtype=np.uint8)
    for index, joints in enumerate(PART_GROUPS, 1):
        mapping[list(joints)] = index
    vertices = mapping[np.asarray(weights).argmax(1)]
    return np.array([np.bincount(triangle, minlength=15).argmax()
        for triangle in vertices[faces]], dtype=np.uint8)


def box_iou(first, second):
    a, b = np.asarray(first), np.asarray(second)
    common = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    return float(common / max((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - common, 1e-8))


def choose_person_box(boxes, primary, width, height, allow_fallback=False, adjudicate_primary=False):
    boxes = np.asarray(boxes)
    if len(boxes):
        chosen = boxes[np.argmax((boxes[:,2] - boxes[:,0]) * (boxes[:,3] - boxes[:,1]))]
        if primary is not None and box_iou(chosen,primary) < .3:
            if adjudicate_primary:
                box = np.asarray(primary,dtype=np.float64)
                if box.shape == (4,) and np.isfinite(box).all():
                    box = np.clip(box,[0,0,0,0],[width,height,width,height])
                    if np.all(box[2:] > box[:2]):
                        return box,'hia_primary_repair_adjudicated_after_official_disagreement'
            raise ValueError('smplestx_subject_disagrees_with_hia_primary')
        return chosen,'official_yolov8_largest'
    if not allow_fallback:
        raise ValueError('person_not_detected_at_official_threshold')
    box = np.asarray(primary,dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        raise ValueError('fallback_requires_trusted_primary_box')
    box = np.clip(box,[0,0,0,0],[width,height,width,height])
    if np.any(box[2:] <= box[:2]):
        raise ValueError('fallback_requires_trusted_primary_box_positive_in_frame')
    return box,'hia_primary_after_official_no_detection'


class PersistentEstimator:
    """One YOLO and one SMPLest-X instance for the entire run; genuine crop minibatches."""
    def __init__(self, smpl_root, work_dir, allow_fallback=False, adjudicated_primary=frozenset()):
        import torch
        import torchvision.transforms as transforms
        from main.base import Tester
        from main.config import Config
        from human_models.human_models import SMPLX
        from ultralytics import YOLO
        from utils.data_utils import process_bbox, generate_patch_image, load_img
        self.torch, self.transform = torch, transforms.ToTensor()
        self.allow_fallback = allow_fallback
        self.adjudicated_primary = frozenset(adjudicated_primary)
        self.process_bbox, self.patch, self.load_img = process_bbox, generate_patch_image, load_img
        cfg = Config.load_config(str(smpl_root / 'pretrained_models/smplest_x_h/config_base.py'))
        cfg.update_config({'model': {'pretrained_model_path': str(smpl_root / 'pretrained_models/smplest_x_h/smplest_x_h.pth.tar'),
            'human_model_path': str(smpl_root / 'human_models/human_model_files')},
            'log': {'exp_name': 'hia_geometry_repair', 'log_dir': str(work_dir / 'model_logs')}})
        self.cfg = cfg
        # The vendor model decoder accesses its singleton without arguments.
        # Match official inference initialization order before constructing Tester.
        self.human_model = SMPLX(str(smpl_root / 'human_models/human_model_files'))
        self.tester = Tester(cfg)
        self.tester._make_model()
        self.detector = YOLO(str(smpl_root / 'pretrained_models/yolov8x.pt'))

    def estimate(self, rows):
        torch, cfg = self.torch, self.cfg
        crops, valid, results = [], [], {}
        for index, row in enumerate(rows):
            try:
                image = self.load_img(row['rgb_path'])
                height, width = image.shape[:2]
                # Repair deviation 1: ultralytics expects BGR; feed uint8 BGR, not the RGB float32 array.
                detector_input = np.ascontiguousarray(image[:, :, ::-1].astype(np.uint8))
                boxes = self.detector.predict(detector_input, device='cuda', classes=0,
                    conf=cfg.inference.detection.conf, save=False, verbose=False)[0].boxes.xyxy.detach().cpu().numpy()
                primary = row.get('detection', {}).get('primary_box')
                chosen, selection = choose_person_box(boxes,primary,width,height,self.allow_fallback,
                    row['frame_id'] in self.adjudicated_primary)
                xywh = np.r_[chosen[:2], chosen[2:] - chosen[:2]]
                bbox = self.process_bbox(xywh, width, height, cfg.model.input_img_shape,
                    ratio=getattr(cfg.data, 'bbox_ratio', 1.25))
                patch, _, _ = self.patch(cvimg=image, bbox=bbox, scale=1., rot=0.,
                    do_flip=False, out_shape=cfg.model.input_img_shape)
                crops.append(self.transform(patch.astype(np.float32)) / 255.)
                valid.append((index, bbox, width, height, chosen.tolist(), len(boxes),selection))
            except Exception as error:
                results[index] = error
        if not crops:
            return results
        try:
            with torch.inference_mode():
                out = self.tester.model({'img': torch.stack(crops).cuda()}, {}, {}, 'test')
            for offset, (index, bbox, width, height, box, count,selection) in enumerate(valid):
                params = {key: out[value][offset:offset+1].detach().cpu() for key,value in PARAM_KEYS.items()}
                focal = [cfg.model.focal[0] / cfg.model.input_body_shape[1] * bbox[2],
                         cfg.model.focal[1] / cfg.model.input_body_shape[0] * bbox[3]]
                principal = [cfg.model.princpt[0] / cfg.model.input_body_shape[1] * bbox[2] + bbox[0],
                             cfg.model.princpt[1] / cfg.model.input_body_shape[0] * bbox[3] + bbox[1]]
                params.update(focal_length_xy=torch.tensor([focal], dtype=torch.float32),
                    princpt=torch.tensor([principal], dtype=torch.float32),
                    width=torch.tensor([[width]], dtype=torch.float32), height=torch.tensor([[height]], dtype=torch.float32),
                    render_bbox=torch.from_numpy(np.asarray(bbox,dtype=np.float32)[None]))
                results[index] = (params, {'method':'persistent_smplestx_minibatch',
                    'person_count':count, 'selected_box':box, 'detector_confidence':float(cfg.inference.detection.conf),
                    'box_selection':selection,'hia_detection_evidence':rows[index].get('detection'),
                    'decode':'original_png_rgb_no_jpeg_staging',
                    'yolo_input':'bgr_uint8_repair_of_rgb_upstream_quirk',
                    'repair_adjudicated_primary':rows[index]['frame_id'] in self.adjudicated_primary})
        except Exception as error:
            if len(rows) > 1:
                # A bad member/OOM must not misalign or discard other members. Models stay resident.
                torch.cuda.empty_cache()
                return {index: self.estimate([row])[0] for index,row in enumerate(rows)}
            results[0] = error
        return results


class GeometryRenderer:
    def __init__(self, repo, smpl_root):
        import torch
        import nvdiffrast.torch as dr
        from human_models.human_models import SMPLX
        self.torch, self.dr = torch, dr
        self.smpl = SMPLX(str(smpl_root / 'human_models/human_model_files'))
        self.layer = self.smpl.layer['neutral'].cpu().eval()
        self.model_file = smpl_root / 'human_models/human_model_files/smplx/SMPLX_NEUTRAL.npz'
        data = np.load(self.model_file, allow_pickle=True)
        self.faces = data['f'].astype(np.int32)
        self.parts = torch.from_numpy(face_part_labels(data['weights'], self.faces)).cuda()
        sys.path.insert(0, str(smpl_root / 'scripts'))
        self.renderer_module = importlib.import_module('build_iper_assets_512_nvdiffrast')
        from src.pose_edit.geometry import smplx137_to_dwpose134, render_poseguide
        self.reorder, self.guide = smplx137_to_dwpose134, render_poseguide
        self.renderers = {}

    def render(self, params, row, attempt):
        from PIL import Image
        torch = self.torch
        for key in PARAM_KEYS:
            if key not in params or params[key].shape[0] != 1 or not torch.isfinite(params[key]).all():
                raise ValueError('invalid parameter ' + key)
        height, width = map(int, row['original_hw'])
        focal = params['focal_length_xy'][0].numpy()
        principal = params['princpt'][0].numpy()
        with torch.inference_mode():
            body = self.layer(**{key:params[key] for key in ('betas','body_pose','global_orient',
                'left_hand_pose','right_hand_pose','jaw_pose','expression','transl')},
                leye_pose=torch.zeros(1,3), reye_pose=torch.zeros(1,3))
        mesh_error = float((body.vertices - params['mesh_cam']).abs().max())
        if mesh_error > 1e-4:
            raise ValueError('mesh_reconstruction_error=' + str(mesh_error))
        joints = body.joints[0, list(self.smpl.joint_idx)].numpy()
        xy137 = project_points(joints, focal, principal)
        crop = params['joint_proj_model'][0].numpy()
        crop_size = focal * np.array([192/5000,256/5000])
        original = principal - crop_size/2 + crop / np.array([12,16]) * crop_size
        projection_error = float(np.abs(xy137 - original).max())
        if not np.isfinite(projection_error) or projection_error > .25:
            raise ValueError('projection_reconstruction_error=' + str(projection_error))
        xy134, xyz134 = self.reorder(xy137), self.reorder(joints)
        visibility = (np.isfinite(xy134).all(1) & (xy134[:,0] >= 0) & (xy134[:,0] < width)
            & (xy134[:,1] >= 0) & (xy134[:,1] < height) & (xyz134[:,2] > 0))
        size = max(width, height)
        if size not in self.renderers:
            self.renderers[size] = self.renderer_module.NvDiffRasterRenderer(self.faces, size, torch.device('cuda'))
        renderer = self.renderers[size]
        mesh = params['mesh_cam'][0].numpy()
        raw, mask, normal = renderer.render(mesh, float(focal[0]), float(focal[1]),float(principal[0]),float(principal[1]))
        raw, mask, normal = raw[:height,:width], mask[:height,:width], normal[:height,:width]
        if not np.isfinite(raw).all() or not np.any(mask) or np.any(raw[mask > 0] <= 0):
            raise ValueError('empty_or_invalid_depth_raster')
        verts = torch.from_numpy(mesh).cuda().float()
        clip = renderer._opencv_camera_to_clip(verts, float(focal[0]), float(focal[1]),float(principal[0]),float(principal[1]))[None].contiguous()
        rast, _ = self.dr.rasterize(renderer.glctx,clip,renderer.faces,resolution=[size,size],grad_db=False)
        ids = rast[0,...,3].long()-1
        part = torch.zeros((size,size),dtype=torch.uint8,device='cuda')
        covered = ids >= 0
        part[covered] = self.parts[ids[covered]]
        part = part.flip(0).cpu().numpy()[:height,:width]
        if not np.array_equal(part > 0, mask > 0):
            raise ValueError('part_mask_coverage_mismatch')
        artifacts = {}
        def register(name, filename):
            path = attempt / filename
            artifacts[name] = {'path':str(path.resolve()), 'sha256':sha256_file(path)}
        torch.save(params, attempt / 'smplx_params.pt')
        register('smplx_params','smplx_params.pt')
        np.save(attempt / 'depth_metric.npy',raw.astype(np.float32))
        register('depth_metric','depth_metric.npy')
        np.savez_compressed(attempt / 'geometry.npz',mesh_cam=mesh,joints_cam137=joints,
            dwpose134_xyz=xyz134,dwpose134_xy=xy134.astype(np.float32),visibility134=visibility,
            faces=self.faces,focal_xy=focal,principal_xy=principal)
        register('geometry_npz','geometry.npz')
        for name, array in [('normal',normal),('depth_vis',depth_visualization(raw)),
                             ('smplx_mask',mask),('part_map',part)]:
            Image.fromarray(array).save(attempt / (name + '.png'))
            register(name,name + '.png')
        self.guide(xy134,(width,height)).save(attempt / 'dwpose.png')
        register('dwpose','dwpose.png')
        camera = {'focal_xy':focal.tolist(),'principal_xy':principal.tolist(),'width':width,'height':height,
            'camera_id':'hia:' + row['clip_id'],'scale_group_id':'hia:' + row['clip_id'],
            'units':'smplx_nominal_meter_uncalibrated','metric_depth_semantics':'camera-space vertex Z; model scale, not measured scene depth',
            'mesh_cam_basis':'+X right,+Y down,+Z away','normal_basis':'+X right,+Y up,+Z toward camera',
            'depth_visualization':'foreground 1st/99th percentiles; near=255,far=1,background=0',
            'ordering':'smplx137_to_dwpose134','visibility_semantics':'in_frame_positive_depth; not mesh self-occlusion',
            'model_file':str(self.model_file),'model_sha256':self.model_sha256,
            'model_options':{'gender':'neutral','use_pca':False,'num_pca_comps':6,'flat_hand_mean':False,
                'num_expression_coeffs':10,'use_face_contour':True},
            'mesh_reconstruction_error':mesh_error,'projection_max_error_px':projection_error}
        atomic_json(attempt / 'camera.json',camera)
        register('camera','camera.json')
        return artifacts,camera


def showcase_cache(release):
    result = {}
    root = release.parent / 'showcase'
    metadata = root / 'hia_training_showcase_metadata.json'
    if not metadata.is_file():
        return result
    for item in json.loads(metadata.read_text()):
        for role in ('source','target'):
            frame_id = item['pair_info'][role + '_frame_id']
            directory = Path(item['pair_dir'])
            result[frame_id] = (directory / (role + '_params.pt'),directory / (role + '_rgb.png'))
    return result


def reused_params(entry, row):
    import torch
    from PIL import Image
    params_path, rgb_path = entry
    with Image.open(row['rgb_path']) as image:
        pixels = np.asarray(image.convert('RGB'))
    with Image.open(rgb_path) as image:
        if not np.array_equal(pixels,np.asarray(image.convert('RGB'))):
            raise ValueError('showcase_rgb_pixel_fingerprint_mismatch')
    return torch.load(params_path,map_location='cpu',weights_only=False), {
        'method':'legacy_showcase_cached_params','params_path':str(params_path),
        'params_sha256':sha256_file(params_path),'paired_rgb_sha256':sha256_file(rgb_path),
        'paired_rgb_pixels_match_release':True,'original_model_fingerprint':'unrecorded_legacy',
        'validation':'reconstructed mesh and joint projection checked against current model'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=DEFAULT_REPO)
    parser.add_argument('--release',type=Path,default=DEFAULT_RELEASE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--frame-id',action='append')
    parser.add_argument('--showcase-only',action='store_true')
    parser.add_argument('--no-showcase-reuse',action='store_true')
    parser.add_argument('--fallback-hia-primary',action='store_true',
        help='Only after no official YOLO detection, use the quality-gated release primary box; record full evidence')
    parser.add_argument('--adjudicated-primary-frame-id',action='append',default=[],
        help='Repair-only: frames whose largest official detection was visually adjudicated wrong; fit the release primary box and record the decision')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    args.adjudicated_primary_frame_id = frozenset(args.adjudicated_primary_frame_id)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    # Lock before any model load or record mutation. Linux flock releases on crashes.
    import fcntl
    lock = (args.output / '.geometry.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.monotonic()
    rows = load_frames(args.release / 'manifests')
    reuse = {} if args.no_showcase_reuse else showcase_cache(args.release)
    if args.showcase_only:
        rows = [row for row in rows if row['frame_id'] in reuse]
    if args.frame_id:
        wanted = set(args.frame_id)
        rows = [row for row in rows if row['frame_id'] in wanted]
        if {row['frame_id'] for row in rows} != wanted:
            raise ValueError('some requested frame IDs are absent')
    if args.limit:
        rows = rows[:args.limit]
    smpl_root = args.repo / 'add/tools/SMPLest-X'
    sys.path[:0] = [str(args.repo),str(smpl_root)]
    # Official config uses root-relative model assets. Only this process changes cwd.
    os.chdir(smpl_root)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    for name in list(sys.modules):
        if name == 'datasets' or name.startswith('datasets.'):
            del sys.modules[name]
    signature_files = [Path(__file__), smpl_root / 'scripts/build_iper_assets_512_nvdiffrast.py',
        args.repo / 'src/pose_edit/geometry.py', smpl_root / 'pretrained_models/smplest_x_h/config_base.py',
        smpl_root / 'pretrained_models/smplest_x_h/smplest_x_h.pth.tar',
        smpl_root / 'pretrained_models/yolov8x.pt',
        smpl_root / 'human_models/human_model_files/smplx/SMPLX_NEUTRAL.npz']
    for directory in ('main','models','utils','human_models'):
        signature_files.extend(sorted((smpl_root / directory).glob('**/*.py')))
    signatures = {str(path):sha256_file(path) for path in dict.fromkeys(signature_files)}
    signature = fingerprint(signatures)
    signature_record = {'sha256':signature,'files':signatures,
        'schema':SCHEMA,'normal':'TikTok NvDiffRasterRenderer Trimesh smooth view normals',
        'background':'all geometry contains primary naked SMPL-X body only, black/zero background',
        'repair':{'repair_of_pipeline_sha256':FROZEN_PIPELINE_SHA256,
            'deviation_1':'YOLO receives BGR uint8; the frozen run and upstream SMPLest-X inference.py feed RGB float32, which ultralytics re-flips, degrading borderline detections',
            'deviation_2':'adjudicated_primary frames fit the release primary box after the corrected detector still fragments or misses the unambiguous subject',
            'adjudicated_primary_frames':sorted(args.adjudicated_primary_frame_id),
            'diagnosis':'/data/shangguanrz/pic-edit-datasets/HIA_geometry_v1_20261029/repair_review_20261031/diagnosis.json'}}
    atomic_json(args.output / 'signatures' / (signature + '.json'),signature_record)
    atomic_json(args.output / 'pipeline_signature.json',signature_record)
    estimator = renderer = None
    counts = {'selected':len(rows),'complete':0,'cached':0,'failed':0}
    index_path = args.output / ('frame_index_' + str(time.time_ns()) + '.jsonl')
    with index_path.open('x',encoding='utf-8') as index:
        for start in range(0,len(rows),args.batch_size):
            work = []
            for row in rows[start:start+args.batch_size]:
                identity = fingerprint({'pipeline':signature,'frame_id':row['frame_id'],'clip_id':row['clip_id'],
                    'split':row['split'],'rgb_sha256':row['rgb_sha256'],'supervision':row.get('loss_mask'),
                    'reuse_allowed':not args.no_showcase_reuse,'fallback_hia_primary':args.fallback_hia_primary,
                    'repair_adjudicated_primary':row['frame_id'] in args.adjudicated_primary_frame_id})
                frame_dir = args.output / 'frames' / row['clip_id'] / row['frame_id']
                record_path = frame_dir / 'record.json'
                if cache_valid(record_path,identity):
                    counts['cached'] += 1
                    record = json.loads(record_path.read_text())
                    index.write(json.dumps(record,ensure_ascii=False) + '\n')
                    continue
                if args.verify_only:
                    counts['failed'] += 1
                    continue
                attempt = frame_dir / 'attempts' / uuid.uuid4().hex
                attempt.mkdir(parents=True,exist_ok=False)
                work.append((row,identity,record_path,attempt))
            predictions, missing = {}, []
            for position,(row,identity,record_path,attempt) in enumerate(work):
                try:
                    if sha256_file(row['rgb_path']) != row['rgb_sha256']:
                        raise ValueError('release_rgb_sha256_mismatch')
                    if row['frame_id'] in reuse:
                        predictions[position] = reused_params(reuse[row['frame_id']],row)
                    else:
                        missing.append(position)
                except Exception as error:
                    predictions[position] = error
            if missing:
                if estimator is None:
                    estimator = PersistentEstimator(smpl_root,args.output,args.fallback_hia_primary,
                        args.adjudicated_primary_frame_id)
                predictions.update({missing[i]:value for i,value in estimator.estimate([work[i][0] for i in missing]).items()})
            for position,(row,identity,record_path,attempt) in enumerate(work):
                before = time.monotonic()
                try:
                    prediction = predictions[position]
                    if isinstance(prediction,Exception):
                        raise prediction
                    params,evidence = prediction
                    if renderer is None:
                        renderer = GeometryRenderer(args.repo,smpl_root)
                        renderer.model_sha256 = signatures[str(renderer.model_file)]
                    artifacts,camera = renderer.render(params,row,attempt)
                    record = {'schema':SCHEMA,'status':'complete','identity_sha256':identity,
                        'pipeline_sha256':signature,'frame_id':row['frame_id'],'clip_id':row['clip_id'],'split':row['split'],
                        'input':{'image_path':row['rgb_path'],'image_sha256':row['rgb_sha256'],
                            'width':row['original_hw'][1],'height':row['original_hw'][0]},
                        'artifacts':artifacts,'camera':camera,'estimator':evidence,
                        'supervision':{key:row.get(key) for key in ('loss_mask','effective_confidence',
                            'valid_keypoint_mask','pose_path','hand_a_usable','hand_b_usable')},
                        'render_elapsed_sec':time.monotonic()-before,'completed_at_unix':time.time()}
                    atomic_json(attempt / 'record.json',record)
                    atomic_json(record_path,record)
                    index.write(json.dumps(record,ensure_ascii=False,allow_nan=False) + '\n')
                    counts['complete'] += 1
                except Exception as error:
                    counts['failed'] += 1
                    failure = {'schema':SCHEMA,'status':'failed','frame_id':row['frame_id'],'split':row['split'],
                        'identity_sha256':identity,'reason':str(error),'type':type(error).__name__,
                        'traceback':traceback.format_exc(),'failed_at_unix':time.time()}
                    atomic_json(attempt / 'failure.json',failure)
                    with (args.output / 'failures.jsonl').open('a',encoding='utf-8') as failures:
                        failures.write(json.dumps(failure,ensure_ascii=False) + '\n')
                    print('FAILED',row['frame_id'],str(error),flush=True)
            index.flush()
            elapsed = time.monotonic()-started
            progress = {**counts,'processed':min(start+args.batch_size,len(rows)),
                'elapsed_sec':elapsed,'new_frames_per_sec':counts['complete']/max(elapsed,1e-6),
                'index_path':str(index_path),'updated_at_unix':time.time()}
            atomic_json(args.output / 'progress.json',progress)
            print(json.dumps(progress),flush=True)
    atomic_json(args.output / 'summary.json',{**counts,'succeeded':counts['complete'],'elapsed_sec':time.monotonic()-started,
        'pipeline_sha256':signature,'frame_index':str(index_path),'complete':counts['failed']==0,
        'scope':'selected frames only' if (args.limit or args.frame_id or args.showcase_only) else 'all release frames'})
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
