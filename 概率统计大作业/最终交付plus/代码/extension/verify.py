"""Audit the submission, using NumPy only. Run with python -B verify.py."""
from pathlib import Path
import hashlib,json
import numpy as np
BASE=Path(__file__).resolve().parent
D=BASE.parents[1]; R=D/'实验记录'
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    if not __debug__: raise RuntimeError('Run without -O')
    if (D/'SHA256SUMS.txt').exists():
        lines=(D/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
        for ln in lines:
            h,f=ln.split('  ',1)
            assert sha(D/f)==h,f
        print('Manifest OK:',len(lines))
    E=BASE.parent/'experiments'
    one=E/'exp06-smplx-pose'
    orig=load(one/'output/main-20261201-v1/results.json')
    assert sha(one/'data/tiktok-smplx-v1/poses.npz')==orig['data_sha256']
    for row in orig['trials']:
        assert sha(BASE/'frozen'/('fm-seed-%d.pt'%row['seed']))==row['checkpoint_sha256']
    print('Frozen EXP-06 source and 5 checkpoints OK')
    stats=load(R/'figures/statistics.json')
    d=np.load(BASE/'xhs_dual_126d.npz')
    assert sha(BASE/'xhs_dual_126d.npz')==load(BASE/'xhs_dual_manifest.json')['archive_sha256']
    assert sha(BASE/'xhs_single_63d.npz')=='86cbbb333f3d47e90779eebe8b05c074f536c9436868a7f3c4ebb43016e537fc'
    groups=set()
    for k,n,m in zip(('train','val','test'),(6008,751,751),(809,101,101)):
        a=d[k];g=set(d[k+'_groups'])
        assert a.shape==(n,126) and len(g)==m and not groups&g
        assert np.max(np.linalg.norm(a.reshape(-1,3),axis=1))<np.pi+1e-6
        groups.update(g)
    v=load(R/'controls/permutation.json')
    y=d['test'][v['indices']]
    assert len(set(d['test_groups'][v['indices']]))==101
    assert np.array_equal(np.sort(y[:,63:],0),np.sort(y[v['permutation'],63:],0))
    tr=d['train']
    S=np.cov(tr.T,bias=True); S+=.005*np.diag(S.diagonal())
    def ld(s):return np.linalg.slogdet(s)[1]
    info=(ld(S[:63,:63])+ld(S[63:,63:])-ld(S))/2
    assert abs(info-v['model_mi'])<1e-9
    def q(s,x):return np.einsum('ij,ji->i',x,np.linalg.solve(s,x.T))
    def gain(a):
        a=a-tr.mean(0)
        return info+.5*(q(S[:63,:63],a[:,:63])+q(S[63:,63:],a[:,63:])-q(S,a))
    assert abs(gain(y).mean()-v['obs'])<1e-8
    assert abs(gain(d['test']).mean()-v['frame'])<1e-8
    assert len(v['null'])==9999 and (1+np.count_nonzero(np.array(v['null'])>=v['obs']))/10000==v['p']
    print('Groups, permutation, Gaussian MI and held-out gain OK',info,v['frame'],v['p'])
    seeds=[101,211,307,401,503]
    for j,w in enumerate([256,346,0]):
        rows=[load(R/f'dual/dual_{w}_{s}.json') for s in seeds]
        assert all(len(r['by_group'])==101 and r['parameters']==[196734,328134,328830][j] for r in rows)
        for key in ['nll','err','group']:
            vals=[r[key] for r in rows]
            np.testing.assert_allclose([np.mean(vals),np.std(vals,ddof=1)],stats['dual'][j][key])
    for i in range(4):
        vals=[load(R/f'controls/high_{s}.json')[i] if i<3 else load(R/f'shared/shared_{s}.json') for s in seeds]
        for key in ['kl','moment']:
            np.testing.assert_allclose(np.mean([a[key] for a in vals]),stats['high'][i][key][0])
    for j,row in enumerate(stats['rho']):
        x=np.linspace(0,1,10001);r=j/4
        z=4*(1-r*r)/((1-x)**2+4*r*x*(1-x)+4*x*x)
        assert abs((z[:-1]+z[1:]).mean()/2-row['floor'][0])<1e-7
        vals=[load(R/f'controls/rho_{s}.json')[j] for s in seeds]
        for k in ['raw','oracle','field','endpoint']:
            np.testing.assert_allclose(np.mean([a[k] for a in vals]),row[k][0])
    sc=np.load(R/'cross/scores.npz')
    assert sc['fm'].shape==(5,7200)
    ref=load(BASE/'xhs_single_cross_domain.json')
    for k,name in [('fm','flow_matching'),('gauss','gaussian'),('gmm','gmm'),('rnvp','realnvp')]:
        assert abs(sc[k].mean()-ref[name]['frame_weighted_mean'])<.0001
    g=np.load(BASE/'xhs_single_63d.npz')['clips']
    values=sc['fm'].mean(0)-sc['gauss']
    assert sum(values[g==k].mean()<0 for k in np.unique(g))==1043
    print('5-seed tables, numerical integrals and 7200-frame cross-domain checks OK')
if __name__=='__main__':check()
