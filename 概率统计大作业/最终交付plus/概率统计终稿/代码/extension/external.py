"""External diagnostic; choose a frame by time only. Never learn from Hi4D."""
from study import *
from diagnostics import gap,weight,read
R=ROOT.parents[1]/'实验记录'
def test(job):
    w,seed,x=job
    d=verify();train=d['train'];m,s=normalization(train)
    hashes=read(R/f'replay/run_{w}_{seed}.json')['sha256_parameters']
    lp=0
    for i,(sl,offset) in enumerate([(slice(0,63),1000),(slice(63,None),2000)] if w==0 else [(slice(None),0)]):
        net,log=fit(((train-m)/s)[:,sl],seed+offset,2400,w or 256)
        digest=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
        assert digest==hashes[i], 'Reproduction differs from frozen model; check CPU and software version'
        lp+=density(net,((x-m)/s)[:,sl],16)
    return (w,seed,((np.log(s).sum()-lp)/126).tolist())
if __name__=='__main__':
    d=verify();h=np.load(sys.argv[1])
    a=h['X'];pair=h['pairs'];act=h['actions']
    assert hashlib.sha256(a.tobytes()).hexdigest()=='db634c957d6ba607bf8b81764642c753da464cc91908157232e9aa329af014b4'
    assert not set(map(bytes,a)).intersection(map(bytes,np.vstack([d[k] for k in ('test','val','train')])))
    ids=[]
    for v in np.unique(act):
        choices=np.flatnonzero(act==v)
        assert len(choices)==50
        ids.append(int(choices[np.argsort(h['frames'][choices])[24]]))
    W=weight(d['train'])
    pairs=np.unique(pair)
    assert all(len(set(act[pair==v]))==3 for v in pairs)
    res=dict(ids=ids,actions=act[ids].tolist(),frames=h['frames'][ids].tolist(),pairs=pairs.tolist(),pooled=gap(a,W),by_pair=[gap(a[pair==v],W) for v in pairs])
    with ProcessPoolExecutor(5) as pool:
        runs=list(pool.map(test,[(w,s,a[ids]) for w in (256,346,0) for s in SEEDS]))
    res['runs']=runs
    for w in (256,346,0):
        t=np.array([x for width,s,x in runs if width==w])
        res[str(w)]=dict(mean=t.mean(),sd=t.mean(1).std(ddof=1),pair_means=[t[:,pair[ids]==v].mean() for v in pairs])
    delta=np.subtract(res['346']['pair_means'],res['0']['pair_means'])
    res['diff']=dict(mean=delta.mean(),ci=np.quantile(np.random.default_rng(3302).choice(delta,(10000,10)).mean(1),[.025,.975]).tolist(),wins=int(sum(delta<0)))
    save(sys.argv[2],res)
    print(res['diff'],res['pooled'],res['by_pair'])
