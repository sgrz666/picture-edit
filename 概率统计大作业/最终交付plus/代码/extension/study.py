"""CPU replication and parameter control. Run from this directory."""
from pathlib import Path
import os,sys,json,hashlib,platform
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
for exp in ('exp01-gaussian','complex-distributions','exp06-smplx-pose'):
    sys.path.insert(0,str(ROOT.parent/'experiments'/exp/'scripts'))
import learning
from learning import fit_model,model_field
from gaussian import integrate,reverse_density
from pose_eval import normalization,exact_velocity_trace,fit_gaussian
from targets import make_target
torch.set_num_threads(1)
SEEDS=[101,211,307,401,503]
def save(path,obj):
    with open(path,'x',encoding='utf8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def verify():
    for name,digest in [('xhs_dual_126d.npz','4d63cd26b38bf93ae994e65b39b72b7c2bad34118119e8514c5d9d58f167c5ef'),('xhs_single_63d.npz','86cbbb333f3d47e90779eebe8b05c074f536c9436868a7f3c4ebb43016e537fc')]:
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    d=np.load(ROOT/'xhs_dual_126d.npz')
    assert len(set(np.concatenate([d[k+'_groups'] for k in ('train','val','test')])))==sum(len(set(d[k+'_groups'])) for k in ('train','val','test'))==1011
    return d
def fit(data,seed,steps,w,source=None):
    class Net(learning.VelocityMLP):
        def __init__(self,d):
            nn.Module.__init__(self)
            self.net=nn.Sequential(nn.Linear(d+1,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,d))
    original=learning.VelocityMLP
    try:
        learning.VelocityMLP=Net
        return fit_model(source,data,seed=seed,steps=steps)
    finally:
        learning.VelocityMLP=original
def density(model,x,n):
    field=exact_velocity_trace(model)
    return np.concatenate([reverse_density(field,x[i:i+48],n,'rk4')[1] for i in range(0,len(x),48)])
def cross(x):
    return np.cov(x.T)[:63,63:]
def dual(job):
    out,seed,w=job
    d=verify()
    train,test,g=d['train'],d['test'],d['test_groups']
    m,s=normalization(train)
    z=np.random.default_rng(seed+8000).normal(size=test.shape)
    samples=[]; scores=[]; history=[]; count=0; checks=[]
    for sl,offset in ([(slice(0,63),1000),(slice(63,None),2000)] if w==0 else [(slice(None),0)]):
        net,log=fit(((train-m)/s)[:,sl],seed+offset,2400,w or 256)
        count+=sum(p.numel() for p in net.parameters())
        history.append(log)
        x=((test-m)/s)[:,sl]
        scores.append(density(net,x,16))
        v=((d['val']-m)/s)[:24,sl]
        checks.append(np.mean(abs(density(net,v,16)-density(net,v,32)))/x.shape[1])
        samples.append(integrate(model_field(net),z[:,sl],0,1,16,'rk4'))
    gen=np.hstack(samples)*s+m
    nll=(np.log(s).sum()-sum(scores))/126
    by=[nll[g==a].mean() for a in np.unique(g)]
    res=dict(seed=seed,width=w,parameters=count,nll=nll.mean(),group=np.mean(by),by_group=by,
        err=np.linalg.norm(cross(gen)-cross(test))/np.linalg.norm(cross(test)),validation_mae=checks,history=history)
    if seed==101: np.save(out/f'gen_{w}.npy',gen)
    save(out/f'dual_{w}_{seed}.json',res)
    return seed,w,res['nll'],res['err']
if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=False)
    save(out/'config.json',dict(seeds=SEEDS,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),steps=2400,batch=256,rk4=16,threads=1))
    with ProcessPoolExecutor(5) as pool:
        for r in pool.map(dual,[(out,seed,w) for w in (256,346,0) for seed in SEEDS]): print(r,flush=True)
