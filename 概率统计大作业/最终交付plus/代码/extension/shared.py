from study import *
from controls import rng
def trial(job):
    out,seed=job
    p=make_target('banana',128)
    x=p.sample(rng(seed,0),10000).reshape(-1,2)
    test=p.sample(rng(seed,2),512)
    m,s=normalization(x)
    net,h=fit((x-m)/s,seed,1200,64)
    z=rng(seed,5).normal(size=(2048,128)).reshape(-1,2)
    gen=np.vstack([integrate(model_field(net),chunk,0,1,16,'rk4')*s+m for chunk in np.array_split(z,32)])
    ll=reverse_density(model_field(net,True),(test.reshape(-1,2)-m)/s,32,'rk4')[1]-np.log(s).sum()
    if seed==101:np.save(out/'shared.npy',gen[::64])
    save(out/f'shared_{seed}.json',dict(kl=np.mean(p.logpdf(test)-ll.reshape(-1,64).sum(1))/128,
        moment=np.mean((gen[:,0]**2-1)*gen[:,1]),history=h))
    return seed
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        for i in pool.map(trial,[(out,s) for s in SEEDS]): print(i)
