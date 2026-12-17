"""Exact replay of the table 9-A training; retain every generated pair."""
from study import *
D=ROOT.parents[1]/'实验记录'
def run(job):
    out,seed=job
    d=verify()
    for width in (256,346,0):
        train=d['train'];m,s=normalization(train)
        z=np.random.default_rng(seed+8000).normal(size=d['test'].shape)
        raw=[];losses=[];hashes=[]
        for sl,offset in ([(slice(0,63),1000),(slice(63,None),2000)] if width==0 else [(slice(None),0)]):
            net,log=fit(((train-m)/s)[:,sl],seed+offset,2400,width or 256)
            hashes.append(hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest())
            losses.append(log)
            raw.append(integrate(model_field(net),z[:,sl],0,1,16,'rk4'))
        gen=np.hstack(raw)*s+m
        old=json.loads((D/f'dual/dual_{width}_{seed}.json').read_text())
        err=np.linalg.norm(cross(gen)-cross(d['test']))/np.linalg.norm(cross(d['test']))
        assert abs(err-old['err'])<1e-6
        if seed==101:np.testing.assert_allclose(gen,np.load(D/f'dual/gen_{width}.npy'),atol=1e-7)
        np.save(out/f'dual_{width}_{seed}.npy',gen)
        save(out/f'run_{width}_{seed}.json',dict(seed=seed,width=width,sha256_parameters=hashes,history=losses,old_error=old['err'],err=err))
        print(seed,width,err,flush=True)
    path=ROOT/f'frozen/fm-seed-{seed}.pt'
    dig=hashlib.sha256(path.read_bytes()).hexdigest()
    assert dig+'  '+path.name in (path.parent/'SHA256SUMS').read_text().splitlines()
    c=torch.load(path,map_location='cpu',weights_only=True)
    net=learning.VelocityMLP(63);net.load_state_dict(c['state_dict'],strict=True)
    z=np.random.default_rng(70000+seed).normal(size=(703,63))
    a=integrate(model_field(net.eval()),z,0,1,32,'rk4')*c['scale'].numpy()+c['mean'].numpy()
    np.save(out/f'single_{seed}.npy',a)
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    save(out/'settings.json',dict(seeds=SEEDS,single_rk4=32,single_noise_offset=70000,dual_noise_offset=8000,dual_rk4=16,steps=2400,batch=256,torch=torch.__version__,numpy=np.__version__,python=sys.version))
    with ProcessPoolExecutor(5) as pool:list(pool.map(run,[(out,i) for i in SEEDS]))
