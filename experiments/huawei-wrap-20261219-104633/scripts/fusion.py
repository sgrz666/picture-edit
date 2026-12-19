import sys, json, hashlib, time, importlib
from pathlib import Path
import numpy as np
import torch as t
import smplx,cv2
import nvdiffrast.torch as dr
from scipy.optimize import linear_sum_assignment
sys.path.extend(['/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123/scripts','/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1/scripts'])
import collision as col
fit=importlib.import_module('05_batch_sdpose_opt')
out=Path(sys.argv[1])
out.mkdir(exist_ok=False)
def T(v):
    return t.as_tensor(v,dtype=t.float32,device='cuda')
def N(v):
    return v.detach().cpu().numpy()
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(k,v):
    (out/k).write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False))
assert sha(fit.SMPLX_FILE)=='376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992'
items=json.load(open('index.json'))['images']
n=len(items)
assert n==14
names=[v['image_id'] for v in items]
starts=[Path('start')/(k+'_start.npz') for k in names]
sources=[np.load(p) for p in starts]
def arr(k):
    return T(np.concatenate([s[k] for s in sources]))
shape=arr('betas')
root=arr('root_orient')
trans=arr('trans')
K=T(np.stack([s['K_original'] for s in sources])).repeat_interleave(2,0)
x0=t.cat([arr(k).reshape(2*n,-1,3) for k in ('pose_body','pose_lhand','pose_rhand')],1)
model=smplx.SMPLX(fit.SMPLX_FILE,gender='neutral',use_pca=False,flat_hand_mean=True,num_betas=10,num_expression_coeffs=10,use_face_contour=True,batch_size=2*n).cuda().eval().requires_grad_(False)
faces=model.faces.astype('int32')
skin=N(model.lbs_weights.argmax(1))
def geom(x,tr):
    o=model(betas=shape,global_orient=root,transl=tr,body_pose=x[:,:21].reshape(n*2,-1),left_hand_pose=x[:,21:36].reshape(2*n,-1),right_hand_pose=x[:,36:].reshape(2*n,-1))
    j=o.joints
    k=j[:,fit.IDX.clip(0)].clone()
    k[:,1]=j[:,16:18].mean(1)
    proj=k@K.transpose(1,2)
    return o.vertices,j,proj[:,:,:2]/proj[:,:,2:]
v0,j0,u0=geom(x0,trans)
assert float((v0-arr('vertices_ref')).abs().max())<1e-4
info={}
targets=[]
scores=[]
for i,k in enumerate(names):
    sdpath=Path('sdpose')/(k+('_all.npz' if i in [4,5,9,13] else '_sdpose.npz'))
    sd=np.load(sdpath)
    assert sd['source']==items[i]['sha256']==sha(items[i]['src_path'])
    indices={4:[2,1],5:[1,2]}.get(i,[0,1])
    ids=['p'+str(idx) for idx in indices]
    pts=np.stack([sd[h+'_kp134'] for h in ids])
    sc=np.stack([sd[h+'_score134'] for h in ids])
    valid=(sc>=.3)&np.isfinite(sc)&np.isfinite(pts).all(-1)&(pts>=0).all(-1)&(pts<[items[i]['width'],items[i]['height']]).all(-1)
    dist=np.linalg.norm(N(u0[2*i:2*i+2,None,:18])-pts[None,:,:18],axis=-1)
    cost=np.array([[np.median(row[q][valid[q,:18]]) for q in range(2)] for row in dist])
    match=linear_sum_assignment(cost)[1]
    targets.extend(np.nan_to_num(pts[match]))
    scores.extend(np.where(valid,sc,0)[match])
    info[k]=dict(start=sha(starts[i]),pose=sha(sdpath),match=[ids[q] for q in match],cost=cost.round(1).tolist(),points=valid[match].sum(1).tolist())
dump('inputs.json',dict(samples=info,code=sha(__file__),collision=sha(col.__file__),pose_backend='sdpose',layout='geometry134',threshold=.3))
target=T(np.stack(targets))
sc=T(np.stack(scores))
valid=sc>0
scale=T([1080/rec['width'] for rec in items]).repeat_interleave(2)
# Body pose and hands are scored on a fixed set of target points.
def reproj(u):
    e=(u-target).norm(dim=-1)*scale[:,None]
    w=sc*T(fit.WSLOT)[None]
    return (((e.square()+144).sqrt()-12)*w).sum(1)/w.sum(1).clamp_min(1)

def summarize(v,j,u):
    for i,k in enumerate(names):
        print(k,info[k]['match'],' '.join(str((N(j[2*i+r,[15,16,17,18,19,20,21,25,40]])*1000).round().astype(int).tolist()) for r in (0,1)))
        print('uv', (N(u[2*i:2*i+2,:8])*float(scale[2*i])).round().astype(int).tolist(), 'sd', (N(target[2*i:2*i+2,:8])*float(scale[2*i])).round().astype(int).tolist())
def baseline():
    delta=t.zeros_like(x0,requires_grad=True)
    shift=t.zeros_like(trans,requires_grad=True)
    opt=t.optim.Adam([delta,shift],lr=.012)
    for i in range(100):
        v,j,u=geom(x0+delta,trans+shift*.18)
        loss=reproj(u).sum()+delta.square().sum()*.8+shift.square().sum()*.3
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (50,80): opt.param_groups[0]['lr']*=.35
    return (x0+delta.detach(),trans+shift.detach()*.18)
if __name__=='__main__':
    x,tr=baseline()
    v,j,u=geom(x,tr)
    np.savez(out/'baseline.npz',x=N(x),tr=N(tr),uv=N(u),j=N(j),target=N(target),valid=N(valid),scale=N(scale))
    summarize(v,j,u)
