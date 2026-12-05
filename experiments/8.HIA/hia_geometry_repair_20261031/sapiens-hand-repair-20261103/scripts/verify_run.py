"""Independent artifact reconstruction and upstream-integrity verification."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'source'))
sys.path.insert(0,'/home/shangguanrz/project/pic-edit')
sys.path.insert(0,str(HERE))
import rerefine_occlusion_clips as base
from input_paths import frozen_input


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True)
    ap.add_argument('--observations',required=True)
    ap.add_argument('--expected-frames',nargs='+',help='exact frame ids; defaults to observation cache frame ids')
    ap.add_argument('--dataset-root',default='/data/shangguanrz/pic-edit-datasets');args=ap.parse_args()
    root=Path(args.run);obsroot=Path(args.observations)
    model=smplx.create(base.SMPLX_DIR,model_type='smplx',gender='neutral',use_pca=False,
                      use_face_contour=True,flat_hand_mean=False).eval()
    torch.set_num_threads(4)
    rows=[];input_count=0
    for frame in sorted((root/'frames').iterdir()):
        cam=json.loads((obsroot/frame.name/'input.json').read_text())
        rec=json.loads((frame/'record.json').read_text())
        for name,expected in cam['inputs'].items():
            frozen_input(name,expected,args.dataset_root)
            input_count+=1
        params=torch.load(frame/'smplx_params_refined.pt',map_location='cpu',weights_only=False)
        original_path=frozen_input(cam['params'],cam['inputs'][cam['params']],args.dataset_root)
        original=torch.load(original_path,map_location='cpu',weights_only=False)
        keys=['body_pose','global_orient','transl','betas','expression','jaw_pose','left_hand_pose','right_hand_pose']
        for key in ['global_orient','transl','betas','expression','jaw_pose']:
            assert torch.equal(params[key],original[key]),f'{frame.name}: {key} changed'
        protected=list(range(45))
        assert torch.equal(params['body_pose'][:,protected],original['body_pose'][:,protected])
        with torch.inference_mode():
            output=model(**{k:params[k] for k in keys})
        mesh_error=float((output.vertices-params['mesh_cam']).abs().max())
        assert mesh_error<1e-4,(frame.name,mesh_error)
        uv=base.project_joints_2d(output.joints[0],cam['fx'],cam['fy'],cam['cx'],cam['cy'])[base.SMPLX_137_MAPPING]
        cw=cam['fx']*192/5000;ch=cam['fy']*256/5000
        crop=params['joint_proj_model'][0]
        restored=torch.stack([cam['cx']-cw/2+crop[:,0]/12*cw,cam['cy']-ch/2+crop[:,1]/16*ch],-1)
        proj_error=float((uv-restored).abs().max())
        assert proj_error<.25,(frame.name,proj_error)
        for filename in ['normal.png','dwpose.png','depth_vis.png']:
            image=cv2.imread(str(frame/filename))
            assert image is not None and image.shape==(cam['H'],cam['W'],3),filename
        depth=np.load(frame/'depth_metric.npy')
        assert depth.shape==(cam['H'],cam['W']) and np.isfinite(depth).all() and depth.min()>=0
        assert rec['refined_torso_drift_px']<=1
        assert rec['refined_dw_body_error_px']<=rec['initial_dw_body_error_px']+2
        for side,state in rec['states'].items():
            if state=='unknown':
                joints=[15,17,19] if side=='left' else [16,18,20]
                for j in joints:
                    assert torch.equal(params['body_pose'][:,j*3:j*3+3],original['body_pose'][:,j*3:j*3+3])
            if state=='occluded_candidate' and any(c['accepted'] for c in rec['hidden_candidates']):
                assert rec['rendered_hand_pixels'][side]==0
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in frame.iterdir() if p.is_file()}
        rows.append(dict(frame_id=frame.name,mesh_reconstruction_error_m=mesh_error,
                         projection_error_px=proj_error,artifact_sha256=hashes))
    expected=set(args.expected_frames) if args.expected_frames else {
        p.name for p in obsroot.iterdir() if p.is_dir() and (p/'observations.npz').is_file()}
    actual={r['frame_id'] for r in rows}
    assert actual==expected,dict(missing=sorted(expected-actual),unexpected=sorted(actual-expected))
    report=dict(status='passed',frames=len(rows),upstream_hashes_checked=input_count,rows=rows,
                scope='saved-artifact consistency and protected-parameter invariance; no 3D ground truth')
    dest=root/'verification.json'
    with dest.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
