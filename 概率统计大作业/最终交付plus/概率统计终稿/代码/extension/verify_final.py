"""Recompute new tables and check grouped external inference."""
from diagnostics import *
import hashlib
def compare(a,b):
    if isinstance(a,dict):
        a={str(k):v for k,v in a.items()}
        assert set(a)==set(b)
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,float):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
    else:assert a==b
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Please run without -O')
    t=run(R/'replay')
    compare(t,read(R/'diagnostics.json'))
    for w in (0,256,346):
        np.testing.assert_allclose(np.load(R/f'dual/gen_{w}.npy'),np.load(R/f'replay/dual_{w}_101.npy'),atol=1e-7)
    print('Rotation, single-joint variance, HSIC permutations, pairing and group bootstrap OK')
    a=read(R/'external.json')
    assert len(a['runs'])==15 and len(a['pairs'])==10 and len(set(a['actions']))==30
    for w in [0,256,346]:
        assert [s for model,s,scores in a['runs'] if model==w]==SEEDS
        values=np.array([scores for model,s,scores in a['runs'] if model==w])
        assert values.shape==(5,30)
        pair=np.array([u.split('/')[0] for u in a['actions']])
        assert all(sum(pair==k)==3 for k in a['pairs'])
        means=[values[:,pair==k].mean() for k in a['pairs']]
        compare(dict(mean=values.mean(),sd=values.mean(1).std(ddof=1),pair_means=means),a[str(w)])
    delta=np.subtract(a['346']['pair_means'],a['0']['pair_means'])
    compare(dict(mean=delta.mean(),ci=np.quantile(np.random.default_rng(3302).choice(delta,(10000,10)).mean(1),[.025,.975]).tolist(),wins=int(sum(delta<0))),a['diff'])
    print('External per-frame scores to 10 pair means OK',a['diff'])
