"""Arm-local Sapiens refinement with immutable torso/camera and explicit fallback."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import smplx
import nvdiffrast.torch as dr
from scipy.ndimage import distance_transform_edt

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE.parent/'source'))
sys.path.insert(0,'/home/shangguanrz/project/pic-edit')
import rerefine_occlusion_clips as base
import rerefine_hidden_hands_v2 as old
from hand_policy import classify_both_hands,arm_parameter_mask,candidate_is_safe
from input_paths import frozen_input
from src.pose_edit.geometry import smplx137_to_dwpose134,render_poseguide

DW_BODY={0:55,2:17,3:19,4:21,5:16,6:18,7:20,8:2,9:5,10:8,11:1,12:4,13:7,14:56,15:57,16:58,17:59}
ARM={'left':dict(sh=16,el=18,wr=20,ssh=5,sel=7,swr=62,dsh=5,delbow=6,dwr=7,hand=list(range(42,62)),joints=[20]+list(range(25,40))),
     'right':dict(sh=17,el=19,wr=21,ssh=6,sel=8,swr=41,dsh=2,delbow=3,dwr=4,hand=list(range(21,41)),joints=[21]+list(range(40,55)))}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rear_depth(verts,faces,cam,glctx):
    """Rasterize farthest torso surface using reversed clip-space depth."""
    x,y,z=verts.unbind(-1); W,H=cam['W'],cam['H']
    near=max(1e-4,float(z.min())*.5);far=float(z.max())*1.5
    clip=torch.stack([2*cam['fx']/W*x+(2*cam['cx']/W-1)*z,
                      -2*cam['fy']/H*y+(1-2*cam['cy']/H)*z,
                      -((far+near)/(far-near)*z-2*far*near/(far-near)),z],-1)[None].contiguous()
    rast,_=dr.rasterize(glctx,clip,faces,resolution=[H,W])
    depth,_=dr.interpolate(z.view(1,-1,1).contiguous(),rast,faces)
    return torch.flip(rast[0,:,:,3]>0,[0]),torch.flip(depth[0,:,:,0],[0])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--observations',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--frames',nargs='+')
    ap.add_argument('--steps',type=int,default=160)
    ap.add_argument('--hidden-steps',type=int,default=240)
    ap.add_argument('--forward-fingers',action='store_true',help='fit strong Sapiens-only forward hand evidence as an uncertain candidate')
    ap.add_argument('--dataset-root',default='/data/shangguanrz/pic-edit-datasets')
    args=ap.parse_args()
    root=Path(args.out);root.mkdir(parents=True,exist_ok=False)
    (root/'source').mkdir()
    for script in [Path(__file__),HERE/'hand_policy.py',HERE/'input_paths.py']:
        (root/'source'/script.name).write_bytes(script.read_bytes())
    (root/'request.json').write_text(json.dumps(vars(args),indent=2))
    device=torch.device('cuda:0');torch.set_num_threads(4)
    model=smplx.create(base.SMPLX_DIR,model_type='smplx',gender='neutral',use_pca=False,
                       use_face_contour=True,flat_hand_mean=False).to(device).eval()
    for p in model.parameters():p.requires_grad_(False)
    faces_np=model.faces.astype(np.int32)
    faces=torch.from_numpy(faces_np).to(device);fl=faces.long()
    glctx=dr.RasterizeCudaContext()
    dominant=model.lbs_weights.argmax(-1)
    torso_vertices=old.part_vertex_mask(model.lbs_weights,[0,1,2,3,6,9])
    torso_faces=faces[torso_vertices[fl].all(-1)].contiguous()
    summary=[]
    for obsdir in sorted(Path(args.observations).iterdir()):
        fid=obsdir.name
        if args.frames and fid not in args.frames:continue
        started=time.time();cam=json.loads((obsdir/'input.json').read_text())
        for name in ['params','image']:
            original_path=cam[name]
            cam[name]=str(frozen_input(original_path,cam['inputs'][original_path],args.dataset_root))
        obs=np.load(obsdir/'observations.npz');dw=json.loads((obsdir/'dwpose.json').read_text())
        kp=obs['kp'];sc=obs['scores'];W,H=cam['W'],cam['H']
        ls,li,rs,ri=classify_both_hands(dw,kp,sc,obs['init_j2d'],obs['init_j3d'],W,H)
        states={'left':ls,'right':rs};infos={'left':li,'right':ri}
        d=torch.load(cam['params'],map_location=device,weights_only=False)
        P={k:d[k].detach().clone() for k in ['body_pose','left_hand_pose','right_hand_pose','global_orient','transl','betas','expression','jaw_pose']}
        project=lambda j:base.project_joints_2d(j,cam['fx'],cam['fy'],cam['cx'],cam['cy'])
        def forward(body,lh,rh):
            return model(**{**P,'body_pose':body,'left_hand_pose':lh,'right_hand_pose':rh})
        with torch.no_grad():
            initial=forward(P['body_pose'],P['left_hand_pose'],P['right_hand_pose'])
            orig_uv=project(initial.joints[0])
            reconstruct_error=float((initial.vertices-d['mesh_cam']).abs().max())
        if reconstruct_error>1e-4:raise RuntimeError(f'{fid}: bad mesh convention {reconstruct_error}')
        # The evaluation set is selected once from independent DWPose body points.
        # Foreshortened arms with conflicting detections are excluded before any fit.
        dc=np.array(dw['confidence']);dx=np.array(dw['candidate'])
        eval_d=[];eval_s=[]
        for di,si in DW_BODY.items():
            if dc[di]<.5 or not (0<=dx[di,0]<W and 0<=dx[di,1]<H):continue
            conflict=False
            for side,a in ARM.items():
                if di in [a['delbow'],a['dwr']] and infos[side]['reason']=='strong_sapiens_forward_hand_dw_fingers_missing':conflict=True
            if not conflict:eval_d.append(di);eval_s.append(si)
        eval_t=torch.tensor(dx[eval_d,:2],device=device,dtype=torch.float32)
        eval_idx=torch.tensor(eval_s,device=device)
        torso_idx=torch.tensor([0,1,2,3,6,9,12,16,17],device=device)
        def body_error(out):
            return float((project(out.joints[0])[eval_idx]-eval_t).norm(dim=-1).mean())
        initial_error=body_error(initial)
        # Local optimization makes torso preservation exact, rather than a soft loss.
        mask=np.zeros(63,np.float32)
        for side,state in states.items():
            if state in ('visible','wrist_only'):mask=np.maximum(mask,arm_parameter_mask(side))
        mt=torch.tensor(mask,device=device)[None]
        delta=torch.nn.Parameter(torch.zeros_like(P['body_pose']))
        lh=torch.nn.Parameter(P['left_hand_pose'].clone(),requires_grad=ls=='visible')
        rh=torch.nn.Parameter(P['right_hand_pose'].clone(),requires_grad=rs=='visible')
        parameters=[delta]+[h for h in [lh,rh] if h.requires_grad]
        opt=torch.optim.Adam(parameters,lr=.015)
        sm=[];targets=[];weights=[]
        for side,state in states.items():
            if state not in ('visible','wrist_only'):continue
            a=ARM[side]
            for si,gi in [(a['el'],a['sel']),(a['wr'],a['swr'])]:
                if sc[gi]>.3:sm.append(si);targets.append(kp[gi]);weights.append(float(sc[gi]))
            if state=='visible':
                for gi in a['hand']:
                    if sc[gi]>.4:
                        sm.append(base.GOLIATH_TO_SMPLX[gi]);targets.append(kp[gi]);weights.append(float(sc[gi])*.25)
        target=torch.tensor(np.array(targets),device=device,dtype=torch.float32) if targets else None
        wt=torch.tensor(weights,device=device)
        best=(P['body_pose'].clone(),P['left_hand_pose'].clone(),P['right_hand_pose'].clone())
        best_score=float('inf');trace=[]
        if targets:
            for step in range(args.steps):
                opt.zero_grad();body=P['body_pose']+delta*mt
                out=forward(body,lh,rh)
                err=(project(out.joints[0])[sm]-target)/max(W,H)
                # Robust loss + meaningful angle prior; 40 fingers cannot dominate 4 arm anchors.
                reproj=(torch.nn.functional.smooth_l1_loss(err,torch.zeros_like(err),beta=.01,reduction='none').sum(-1)*wt).sum()/wt.sum()
                loss=100*reproj+.2*(delta*mt).square().sum()
                if ls=='visible':loss=loss+.1*(lh-P['left_hand_pose']).square().sum()
                if rs=='visible':loss=loss+.1*(rh-P['right_hand_pose']).square().sum()
                if float(loss.detach())<best_score:
                    best_score=float(loss.detach());best=tuple(v.detach().clone() for v in [body,lh,rh])
                loss.backward();opt.step()
                with torch.no_grad():delta.clamp_(-.8,.8)
            trace.append({'phase':'observed_arms','best_objective':best_score})
        body,lhf,rhf=best
        forward_finger_candidates=[]
        if args.forward_fingers:
            for side,a in ARM.items():
                if infos[side]['reason']!='strong_sapiens_forward_hand_dw_fingers_missing':continue
                gids=[g for g in a['hand'] if sc[g]>.6]
                if len(gids)<16:continue
                smids=[base.GOLIATH_TO_SMPLX[g] for g in gids]
                target_hand=torch.tensor(kp[gids],device=device,dtype=torch.float32)
                fdelta=torch.nn.Parameter(torch.zeros_like(body))
                fmask=torch.zeros_like(body);fmask[:,(a['wr']-1)*3:a['wr']*3]=1
                init_hand=lhf if side=='left' else rhf
                with torch.no_grad():
                    before=forward(body,lhf,rhf)
                    hand_error_before=float((project(before.joints[0])[smids]-target_hand).norm(dim=-1).mean())
                hand=torch.nn.Parameter(init_hand.clone())
                fopt=torch.optim.Adam([fdelta,hand],lr=.02)
                fbest=None;fscore=float('inf')
                for step in range(160):
                    fopt.zero_grad();fb=body+fdelta*fmask
                    fo=forward(fb,hand if side=='left' else lhf,hand if side=='right' else rhf)
                    he=(project(fo.joints[0])[smids]-target_hand)/max(W,H)
                    hl=100*torch.nn.functional.smooth_l1_loss(he,torch.zeros_like(he),beta=.005)
                    hl=hl+.015*(hand-init_hand).square().sum()+.05*(fdelta*fmask).square().sum()
                    if float(hl.detach())<fscore:
                        fscore=float(hl.detach());fbest=(fb.detach().clone(),hand.detach().clone())
                    hl.backward();fopt.step()
                    with torch.no_grad():
                        hand.copy_(torch.maximum(torch.minimum(hand,init_hand+1.2),init_hand-1.2))
                        fdelta.clamp_(-.8,.8)
                with torch.no_grad():
                    fb,fh=fbest
                    fo=forward(fb,fh if side=='left' else lhf,fh if side=='right' else rhf)
                    safe=candidate_is_safe(initial_error,body_error(fo),float((project(fo.joints[0])[torso_idx]-orig_uv[torso_idx]).norm(dim=-1).max()))
                    forward_finger_candidates.append(dict(side=side,accepted=safe,objective=fscore,uncertain=True,
                        hand_target_error_before_px=hand_error_before,
                        hand_target_error_after_px=float((project(fo.joints[0])[smids]-target_hand).norm(dim=-1).mean()),
                        reason='sapiens_only_fingers_no_independent_dw_confirmation'))
                    if safe:
                        body=fb
                        if side=='left':lhf=fh
                        else:rhf=fh
        hidden=[side for side,state in states.items() if state=='occluded_candidate']
        hidden_candidates=[]
        if hidden:
            with torch.no_grad():
                fixed=forward(body,lhf,rhf)
                valid,back=rear_depth(fixed.vertices[0],torso_faces,cam,glctx)
                # Target only the lower half of the actual fixed torso silhouette.
                yy=np.arange(H)[:,None]
                y_min=float(project(fixed.joints[0])[3,1])
                low=valid.cpu().numpy() & (yy>=y_min)
                low=cv2.erode(low.astype(np.uint8),np.ones((9,9),np.uint8))
                _,nearest=distance_transform_edt(low==0,return_indices=True)
                nv=torch.tensor(nearest[0],device=device);nu=torch.tensor(nearest[1],device=device)
            hmask=np.zeros(63,np.float32)
            for side in hidden:hmask=np.maximum(hmask,arm_parameter_mask(side))
            hmt=torch.tensor(hmask,device=device)[None]
            hdelta=torch.nn.Parameter(torch.zeros_like(body));hopt=torch.optim.Adam([hdelta],lr=.025)
            hand_ids={side:torch.nonzero(old.part_vertex_mask(model.lbs_weights,ARM[side]['joints'])).flatten()[::3] for side in hidden}
            hidden_best=None;hidden_score=float('inf')
            for step in range(args.hidden_steps):
                hopt.zero_grad();candidate_body=body+hdelta*hmt
                out=forward(candidate_body,lhf,rhf);v=out.vertices[0];uv=project(v)
                loss=.8*(hdelta*hmt).square().sum()
                for side in hidden:
                    ids=hand_ids[side];q=uv[ids];z=v[ids,2]
                    ix=q[:,0].detach().round().long().clamp(0,W-1);iy=q[:,1].detach().round().long().clamp(0,H-1)
                    tx=nu[iy,ix];ty=nv[iy,ix]
                    dist=torch.sqrt((q[:,0]-tx)**2+(q[:,1]-ty)**2+1e-6).mean()
                    # Behind the REAR surface, rather than 5 cm behind the front skin.
                    loss=loss+dist/max(W,H)*100+350*torch.relu(back[ty,tx]+.025-z).mean()
                    a=ARM[side]
                    # Keep supported elbows near the initial observation while moving hands.
                    el=project(out.joints[0])[a['el']]
                    loss=loss+.02*(el-orig_uv[a['el']]).square().mean()
                if float(loss.detach())<hidden_score:
                    hidden_score=float(loss.detach());hidden_best=candidate_body.detach().clone()
                loss.backward();hopt.step()
                with torch.no_grad():hdelta.clamp_(-1.4,1.4)
            if hidden_best is not None:
                with torch.no_grad():
                    hout=forward(hidden_best,lhf,rhf)
                    drift=float((project(hout.joints[0])[torso_idx]-orig_uv[torso_idx]).norm(dim=-1).max())
                    hidden_error=body_error(hout)
                    safe=candidate_is_safe(initial_error,hidden_error,drift,bool(torch.isfinite(hout.vertices).all()))
                    hidden_candidates.append(dict(body_error=hidden_error,torso_drift_px=drift,accepted=safe,objective=hidden_score))
                    if safe:body=hidden_best
        with torch.no_grad():
            final=forward(body,lhf,rhf)
            drift=float((project(final.joints[0])[torso_idx]-orig_uv[torso_idx]).norm(dim=-1).max())
            ferr=body_error(final)
            safe=candidate_is_safe(initial_error,ferr,drift,bool(torch.isfinite(final.vertices).all()))
            fallback=not safe
            if fallback:
                body=P['body_pose'];lhf=P['left_hand_pose'];rhf=P['right_hand_pose']
                final=initial;ferr=initial_error;drift=0.
            depth,normal,metric=base.render_mesh_nvdiffrast(final.vertices[0],cam['fx'],cam['fy'],cam['cx'],cam['cy'],W,H,glctx,faces,faces_np,device)
            _,orig_normal,_=base.render_mesh_nvdiffrast(initial.vertices[0],cam['fx'],cam['fy'],cam['cx'],cam['cy'],W,H,glctx,faces,faces_np,device)
            oldp=torch.load(obsdir/'baseline_smplx_params_refined.pt',map_location=device,weights_only=False)
            # v2's legacy convention is reproduced only to evaluate its stored result.
            legacy_model=smplx.create(base.SMPLX_DIR,model_type='smplx',gender='neutral',use_pca=False,use_face_contour=True,flat_hand_mean=True).to(device).eval()
            oldout=legacy_model(**{k:oldp[k] for k in P})
            olderr=body_error(oldout)
            olddrift=float((project(oldout.joints[0])[torso_idx]-orig_uv[torso_idx]).norm(dim=-1).max())
            del legacy_model
            xy=smplx137_to_dwpose134(project(final.joints[0])[base.SMPLX_137_MAPPING].cpu().numpy())
            for side,slc in [('left',slice(92,113)),('right',slice(113,134))]:
                if states[side]!='visible':xy[slc]=np.nan
            guide=np.array(render_poseguide(xy,(W,H)))
            tri,_=old.rasterize(final.vertices[0],faces,cam['fx'],cam['fy'],cam['cx'],cam['cy'],W,H,glctx)
            vis=tri[tri>=0]
            pixels={side:int(old.part_vertex_mask(model.lbs_weights,a['joints'])[fl].any(-1)[vis].sum()) for side,a in ARM.items()}
        frame=root/'frames'/fid;frame.mkdir(parents=True)
        cv2.imwrite(str(frame/'normal.png'),cv2.cvtColor(normal,cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(frame/'depth_vis.png'),depth);np.save(frame/'depth_metric.npy',metric)
        cv2.imwrite(str(frame/'dwpose.png'),cv2.cvtColor(guide,cv2.COLOR_RGB2BGR))
        projected=project(final.joints[0])[base.SMPLX_137_MAPPING].cpu()
        crop_w=cam['fx']*192/5000;crop_h=cam['fy']*256/5000
        crop_xy=torch.stack([(projected[:,0]-cam['cx']+crop_w/2)/crop_w*12,
                             (projected[:,1]-cam['cy']+crop_h/2)/crop_h*16],-1)[None]
        saved={**{k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in d.items()},
               'body_pose':body.cpu(),'left_hand_pose':lhf.cpu(),'right_hand_pose':rhf.cpu(),
               'mesh_cam':final.vertices.cpu(),'joint_proj_model':crop_xy}
        torch.save(saved,frame/'smplx_params_refined.pt')
        record=dict(frame_id=fid,states=states,evidence=infos,initial_dw_body_error_px=initial_error,
                    baseline_v2_dw_body_error_px=olderr,refined_dw_body_error_px=ferr,
                    baseline_v2_torso_drift_px=olddrift,refined_torso_drift_px=drift,
                    fallback_to_initial=fallback,hidden_candidates=hidden_candidates,
                    forward_finger_candidates=forward_finger_candidates,
                    rendered_hand_pixels=pixels,mesh_reconstruction_max_abs_m=reconstruct_error,
                    convention='flat_hand_mean=False',evaluation_dw_indices=eval_d,trace=trace,
                    observation_sha256=sha(obsdir/'observations.npz'),
                    code_sha256={p.name:sha(p) for p in [Path(__file__),HERE/'hand_policy.py',HERE/'input_paths.py']},
                    elapsed_sec=time.time()-started)
        (frame/'record.json').write_text(json.dumps(record,indent=2))
        rgb=cv2.imread(cam['image']);oldnormal=cv2.imread(str(obsdir/'baseline_normal.png'))
        panels=[('RGB',rgb),('Original SMPLest-X',cv2.cvtColor(orig_normal,cv2.COLOR_RGB2BGR)),('v2 normal',oldnormal),('Repair normal',cv2.cvtColor(normal,cv2.COLOR_RGB2BGR)),('v2 depth',cv2.imread(str(obsdir/'baseline_depth_vis.png'))),('Repair depth',cv2.cvtColor(depth,cv2.COLOR_GRAY2BGR)),('Repair skeleton',cv2.cvtColor(guide,cv2.COLOR_RGB2BGR))]
        tw=300;th=int(tw*H/W);canvas=np.full((th+70,tw*len(panels),3),24,np.uint8)
        for i,(label,img) in enumerate(panels):
            cv2.putText(canvas,label,(i*tw+8,58),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            canvas[70:,i*tw:(i+1)*tw]=cv2.resize(img,(tw,th))
        title=f'{fid} | L:{ls} R:{rs} | fixed-set DW body px: original {initial_error:.1f}, v2 {olderr:.1f}, repair {ferr:.1f} | fallback:{fallback}'
        cv2.putText(canvas,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.56,(230,255,230),1,cv2.LINE_AA)
        (root/'comparisons').mkdir(exist_ok=True)
        cv2.imwrite(str(root/'comparisons'/(fid+'.jpg')),canvas,[cv2.IMWRITE_JPEG_QUALITY,94])
        summary.append(record);print(json.dumps(record),flush=True)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
