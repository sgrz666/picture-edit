from study import *
from likelihood import hutchinson_field
from scipy.stats import norm
def rng(seed,k): return np.random.default_rng(np.random.SeedSequence([seed,k]))
def coupling(out,seed):
    rows=[]
    for rho in (0,.25,.5,.75,1):
        def draw(n,k):
            x,e,t=rng(seed,k).normal(size=(3,n,1))
            return x,3+2*(rho*x+np.sqrt(1-rho**2)*e),norm.cdf(t)
        a,b,_=draw(16384,10)
        model,h=fit(b,seed,1000,64,a)
        x,y,t=draw(32768,11)
        xt=x+t*(y-x)
        S=(1-t)**2+4*t*t+4*rho*t*(1-t)
        v=3+(5*t-1+2*rho*(1-2*t))*(xt-3*t)/S
        with torch.no_grad():
            pred=model(torch.Tensor(xt),torch.Tensor(t)).numpy()
        z=rng(seed,12).normal(size=(4096,1))
        gen=integrate(model_field(model),z,0,1,32,'rk4')
        rows.append(dict(rho=rho,floor=2*np.sqrt(1-rho**2)*np.arccos(rho),
            oracle=np.mean((v-y+x)**2),raw=np.mean((pred-y+x)**2),field=np.mean((pred-v)**2),
            endpoint=np.sqrt(np.mean((gen-3-2*z)**2)),history=h))
    save(out/f'rho_{seed}.json',rows)
def high(out,seed):
    p=make_target('banana',128)
    train=p.sample(rng(seed,0),10000)
    test=p.sample(rng(seed,2),512)
    m,s=normalization(train)
    z=rng(seed,5).normal(size=(2048,128))
    rows=[]
    for w,n in [(256,1200),(256,4800),(512,1200)]:
        model,h=fit((train-m)/s,seed,n,w)
        field=hutchinson_field(model,rng(seed,6),512,128)
        lp=reverse_density(field,(test-m)/s,32,'rk4')[1]-np.log(s).sum()
        x=integrate(model_field(model),z,0,1,16,'rk4')*s+m
        rows.append(dict(width=w,steps=n,kl=np.mean(p.logpdf(test)-lp)/128,
          moment=np.mean((x[:,::2]**2-1)*x[:,1::2]),history=h))
        if seed==101: np.save(out/f'block_{w}_{n}.npy',x[:,:2])
    save(out/f'high_{seed}.json',rows)
def shuffle(out):
    d=verify()
    X=d['test']; g=d['test_groups']
    # One uniform draw per source. The statistic and matching rule do not use outcomes.
    r=np.random.default_rng(1217)
    idx=np.array([r.choice(np.flatnonzero(g==v)) for v in np.unique(g)])
    x=X[idx]; n=len(x)
    j=fit_gaussian(d['train']); l=fit_gaussian(d['train'][:,:63]); b=fit_gaussian(d['train'][:,63:])
    def gain(x):return j.logpdf(x)-l.logpdf(x[:,:63])-b.logpdf(x[:,63:])
    grid=np.column_stack([np.repeat(x[:,:63],n,0),np.tile(x[:,63:],(n,1))])
    A=gain(grid).reshape(n,n)
    t=A.diagonal().mean()
    null=np.array([A[np.arange(n),r.permutation(n)].mean() for i in range(9999)])
    I=sum(np.log(k.chol.diagonal()).sum() for k in (l,b))-np.log(j.chol.diagonal()).sum()
    a=gain(X); groups=np.array([a[g==k].mean() for k in np.unique(g)])
    boot=r.choice(groups,(10000,n)).mean(1)
    perm=r.permutation(n)
    xp=np.column_stack([x[:,:63],x[perm,63:]])
    assert np.array_equal(np.sort(x,axis=0),np.sort(xp,axis=0))
    save(out/'permutation.json',dict(indices=idx.tolist(),permutation=perm.tolist(),model_mi=I,
        frame=a.mean(),group=groups.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),obs=t,
        null_mean=null.mean(),p=(1+sum(null>=t))/10000,null=null.tolist()))
    # Same Gaussian margins, uncorrelated under either law
    rows=[]
    for seed in SEEDS:
        r=rng(seed,99)
        u,e=r.normal(size=(2,10000))
        v=.9*r.choice([-1.,1.],len(u))*u+np.sqrt(.19)*e
        def stats(y):return [y.mean(),y.var(),np.corrcoef(u,y)[0,1],np.cov(u*u,y*y)[0,1]]
        rows.append(dict(seed=seed,independent=stats(e),mixture=stats(v)))
    save(out/'hidden.json',rows)
def run(job):
    out,seed=job
    coupling(out,seed)
    high(out,seed)
    return seed
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    shuffle(out)
    with ProcessPoolExecutor(4) as pool:
        for s in pool.map(run,[(out,s) for s in SEEDS]):print(s,flush=True)
