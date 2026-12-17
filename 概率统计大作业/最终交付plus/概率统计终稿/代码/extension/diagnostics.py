"""Recompute all distribution diagnostics without neural training. Input and output are separate."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import numpy as np,json,sys
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist,squareform
from pathlib import Path
ROOT=Path(__file__).resolve().parent
R=ROOT.parents[1]/'实验记录'
SEEDS=[101,211,307,401,503]
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):
    with open(p,'x',encoding='utf8') as f:json.dump(x,f,indent=1,allow_nan=False)
def stat(x):return np.stack((np.mean(x,0),np.std(x,0,ddof=1)),axis=-1).tolist()
def principal(x):
    rv=x.reshape(-1,3)
    return Rotation.from_rotvec(rv).as_rotvec().reshape(x.shape)
def outside(x):return int((np.linalg.norm(x.reshape(len(x),-1,3),axis=-1)>np.pi).any(1).sum())
def angles(x):
    a=np.degrees(np.linalg.norm(principal(x).reshape(len(x),-1,3),axis=-1))
    return np.column_stack([a.mean(0),a.std(0,ddof=1)])
def kernel(x):
    d=pdist(x,'euclidean')
    sigma=np.median(d)
    if not sigma>0:raise ValueError('median distance is zero')
    K=np.exp(-squareform(d)**2/(2*sigma*sigma))
    return K-K.mean(0)-K.mean(1)[:,None]+K.mean(),sigma
def hsic(x,y,B,seed):
    K,u=kernel(x);L,v=kernel(y)
    n=len(K);r=np.random.default_rng(seed)
    def score(A):return float(np.sum(K*A)/(n-1)**2)
    h=score(L)
    def sample():
        p=r.permutation(n)
        return score(L[np.ix_(p,p)])
    null=np.array([sample() for _ in range(B)])
    return dict(n=n,h=h,sigma=[u,v],B=B,seed=seed,exceed=int(sum(null>=h)),p=float((1+sum(null>=h))/(1+B)),nullmean=null.mean(),null95=np.quantile(null,.95))
def weight(train):
    S=np.cov(train.T,bias=True)
    S+=.005*np.diag(S.diagonal())
    return -np.linalg.inv(S)[:63,63:]
def gap(x,W):
    z=x-x.mean(0)
    return np.sum((z[:,:63]@W)*z[:,63:])/len(x)
def cross(x):return np.cov(x.T)[:63,63:]
def run(P):
    d=np.load(ROOT/'xhs_dual_126d.npz')
    test=d['test'];tr=d['train'];W=weight(tr);C=cross(test)
    selected=test[read(R/'controls/permutation.json')['indices']]
    mu=tr.mean(0);sd=tr.std(0)
    def test_joint(x,b,seed):
        t=(x-mu)/sd
        return hsic(t[:,:63],t[:,63:],b,seed)
    real=test_joint(selected,9999,20261217)
    results=dict(real=real,real_gap=gap(test,W),dual={},outside_real=outside(test))
    for w in [0,256,346]:
        rows=[]
        for s in SEEDS:
            a=np.load(P/f'dual_{w}_{s}.npy')
            b=principal(a)
            def err(t):return np.linalg.norm(cross(t)-C)/np.linalg.norm(C)
            assert np.isclose(err(a),read(R/f'dual/dual_{w}_{s}.json')['err'])
            rows.append(dict(seed=s,bad=outside(a),raw_err=err(a),folded_err=err(b),raw_gap=gap(a,W),folded_gap=gap(b,W),hsic=test_joint(b[:101],999,s+74000)))
        stats={k:stat([x[k] for x in rows]) for k in ['bad','raw_err','folded_err','raw_gap','folded_gap']}
        stats['hsic']=stat([x['hsic']['h'] for x in rows])
        stats['p']=[x['hsic']['p'] for x in rows]
        results['dual'][w]=dict(repeats=rows,summary=stats)
    tt=np.load(ROOT.parent/'experiments/exp06-smplx-pose/data/tiktok-smplx-v1/poses.npz')
    true=angles(tt['test'])
    xs=[np.load(P/f'single_{s}.npy') for s in SEEDS]
    sim=np.array([angles(x) for x in xs])
    results['single']=dict(real=true.tolist(),real_bad=outside(tt['test']),bad=[outside(x) for x in xs],gen=stat(sim),by_seed=sim.tolist(),variance_ratio=stat((sim[:,:,1]/true[:,1])**2))
    # Bootstrap the 101 group means, averaging the five seeds before group resampling.
    def group(w):return np.mean([read(R/f'dual/dual_{w}_{s}.json')['by_group'] for s in SEEDS],0)
    delta=group(346)-group(0)
    boot=np.random.default_rng(3301).choice(delta,(10000,len(delta))).mean(1)
    results['group_gap']=dict(mean=delta.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),wins=int(sum(delta<0)),raw=delta.tolist())
    controls=[]
    for s in SEEDS:
        rng=np.random.default_rng(np.random.SeedSequence([s,99]))
        x,e=rng.normal(size=(2,10000))
        y=.9*rng.choice([-1.,1.],len(x))*x+np.sqrt(.19)*e
        controls.append([hsic(x[:101,None],a[:101,None],999,s+311) for a in [e,y]])
    results['examples']=controls
    return results
if __name__=='__main__':
    res=run(Path(sys.argv[1]));write(sys.argv[2],res)
    print(res['real'])
    for w,v in res['dual'].items():print(w,v['summary'])
