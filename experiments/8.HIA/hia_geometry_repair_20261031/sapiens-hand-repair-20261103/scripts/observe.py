"""Export immutable observations; never alter the upstream geometry or jobs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

REPO = Path('/home/shangguanrz/project/pic-edit')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source'))
import rerefine_occlusion_clips as base
import rerefine_hidden_hands_v2 as legacy
from sapiens.pose.models import init_model
from sapiens.pose.datasets import UDPHeatmap
from transformers import DetrForObjectDetection, DetrImageProcessor
import smplx

IDS = ['000024_000087', '000035_000029', '000035_000036',
       '000068_000229', '000078_000088', '000085_000215']
DATA = Path('/data/shangguanrz/pic-edit-datasets')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--frames', nargs='+', default=IDS)
    ap.add_argument('--dataset-root', default=str(DATA))
    args = ap.parse_args()
    data_root=Path(args.dataset_root)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=False)
    device = 'cuda:0'
    proc = DetrImageProcessor.from_pretrained(base.DETR_PATH)
    det = DetrForObjectDetection.from_pretrained(base.DETR_PATH).eval().to(device)
    # Keep a second 5B observer within free VRAM alongside the existing v2 job.
    torch.set_default_dtype(torch.bfloat16)
    try:
        sap = init_model(base.CONFIG_PATH, base.CKPT_PATH, device=device)
    finally:
        torch.set_default_dtype(torch.float32)
    codec_cfg = dict(sap.cfg.codec)
    codec_cfg.pop('type')
    codec = UDPHeatmap(**codec_cfg)
    model = smplx.create(base.SMPLX_DIR, model_type='smplx', gender='neutral',
                         use_face_contour=True, use_pca=False,
                         flat_hand_mean=False).to(device).eval()
    params_keys = ['body_pose', 'left_hand_pose', 'right_hand_pose', 'global_orient',
                   'transl', 'betas', 'expression', 'jaw_pose']
    for fid in args.frames:
        cid = fid[:6]
        image = data_root / 'HIA_processed_v2_full_20261027/dense_pool/images' / cid / (fid+'.png')
        dwpath = data_root / 'HIA_processed_v2_full_20261027/dense_pool/poses' / cid / (fid+'.json')
        opath = data_root / 'HIA_geometry_v1_20261029/frames' / cid / fid / 'record.json'
        bpath = data_root / 'HIA_geometry_sapiens2_refined_v1/frames' / cid / fid / 'record.json'
        old = json.loads(opath.read_text())
        ppath = Path(old['artifacts']['smplx_params']['path'])
        if ppath.is_relative_to(DATA):
            ppath=data_root/ppath.relative_to(DATA)
        if sha(ppath)!=old['artifacts']['smplx_params']['sha256']:
            raise RuntimeError(f'{fid}: original parameter SHA256 mismatch')
        d = torch.load(ppath, map_location=device, weights_only=False)
        P = {k:d[k] for k in params_keys}
        rgb = cv2.imread(str(image))
        H, W = rgb.shape[:2]
        fx, fy = d['focal_length_xy'][0].tolist()
        cx, cy = d['princpt'][0].tolist()
        dw = json.loads(dwpath.read_text())
        with torch.inference_mode():
            init = model(**P)
            j3 = init.joints[0].float().cpu().numpy()
            j2 = base.project_joints_2d(init.joints[0],fx,fy,cx,cy).cpu().numpy()
            mesh_error = float((init.vertices-d['mesh_cam']).abs().max())
            ins = proc(images=Image.fromarray(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)),return_tensors='pt').to(device)
            res = proc.post_process_object_detection(det(**ins), target_sizes=torch.tensor([[H,W]],device=device),threshold=.3)[0]
            boxes = res['boxes'][res['labels']==1].cpu().numpy()
            if len(boxes):
                bbox = boxes[np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))]
            else:
                bbox = np.array([0,0,W-1,H-1],dtype=np.float32)
            data = sap.data_preprocessor(sap.pipeline(dict(img=rgb,bbox=bbox[None],bbox_score=np.ones(1,np.float32))))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                heatmaps = sap(data['inputs']).float().cpu().numpy()
            kp, scores = codec.decode(heatmaps[0])
            meta = data['data_samples']['meta']
            kp = (kp/meta['input_size']*meta['bbox_scale']+meta['bbox_center']-.5*meta['bbox_scale'])[0]
        if mesh_error > 1e-4:
            raise RuntimeError(f'{fid}: exported mesh reconstruction mismatch: {mesh_error}')
        dest = root / fid
        dest.mkdir()
        np.savez_compressed(dest/'observations.npz', kp=kp, scores=scores[0],init_j2d=j2,init_j3d=j3, W=W,H=H,bbox=bbox)
        (dest/'dwpose.json').write_text(json.dumps(dw))
        (dest/'baseline_record.json').write_text(bpath.read_text())
        paths = [image,dwpath,opath,ppath,bpath]
        baseline_frame = bpath.parent
        for name in ['normal.png','depth_vis.png','dwpose.png','smplx_params_refined.pt']:
            path = baseline_frame/name
            paths.append(path)
            if path.suffix=='.pt':
                (dest/('baseline_'+name)).write_bytes(path.read_bytes())
            else:
                (dest/('baseline_'+name)).write_bytes(path.read_bytes())
        record = dict(frame_id=fid,image=str(image),params=str(ppath),W=W,H=H,fx=fx,fy=fy,cx=cx,cy=cy,
                      observer_dtype='bfloat16',mesh_reconstruction_max_abs_m=mesh_error,
                      flat_hand_mean=False, inputs={str(p):sha(p) for p in paths},
                      baseline_source_sha256={str(p):sha(p) for p in (Path(__file__).resolve().parents[1]/'source').glob('*.py')})
        (dest/'input.json').write_text(json.dumps(record,indent=2))
        ls,li,rs,ri = legacy.classify_both_hands(dw,kp,scores[0],j2,j3,W,H)
        diagnostic = dict(frame_id=fid,legacy_states=[ls,rs],legacy_info=[li,ri],
            sap_arm_xy=kp[[5,7,62,6,8,41]].round(1).tolist(),
            sap_arm_scores=scores[0][[5,7,62,6,8,41]].round(3).tolist(),
            dw_arm_xy=np.array(dw['candidate'])[[5,6,7,2,3,4]].round(1).tolist(),
            dw_arm_scores=np.array(dw['confidence'])[[5,6,7,2,3,4]].round(3).tolist(),
            mesh_error=mesh_error)
        (dest/'diagnostic.json').write_text(json.dumps(diagnostic,indent=2))
        print(json.dumps(diagnostic),flush=True)


if __name__=='__main__':
    main()
