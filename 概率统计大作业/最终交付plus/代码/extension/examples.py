from study import *
from controls import rng
out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
for name in ('gmm','moons','spiral'):
    p=make_target(name)
    tr=p.sample(rng(101,0),100000 if name=='gmm' else 10000)[:10000]
    m,s=normalization(tr)
    net,h=fit((tr-m)/s,101,1200,256)
    z=rng(101,5).normal(size=(2048,2))
    gen=integrate(model_field(net),z,0,1,16,'rk4')*s+m
    np.savez_compressed(out/(name+'.npz'),target=p.sample(rng(101,3),2048),fm=gen)
    save(out/(name+'.json'),h)
