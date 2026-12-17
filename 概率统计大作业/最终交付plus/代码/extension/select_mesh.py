from study import *
out=Path(sys.argv[1]); out.mkdir(exist_ok=False)
data=verify()
rows=json.loads((out.parent/'controls/permutation.json').read_text())['indices']
x=data['test'][rows[:3]]
sh=np.c_[x[:,:63],np.roll(x[:,63:],-1,axis=0)]
gen=np.load(out.parent/'dual/gen_256.npy')[:3]
file=ROOT/'frozen/fm-seed-101.pt'
assert hashlib.sha256(file.read_bytes()).hexdigest()=='28345ccad827bd535b79fdf9b6b95a17b148637492d71b539e8440cbfc303fec'
ck=torch.load(file,weights_only=True,map_location='cpu')
net=learning.VelocityMLP(63)
net.load_state_dict(ck['state_dict'])
z=np.random.default_rng(1217).normal(size=(6,63))
single=integrate(model_field(net.eval()),z,0,1,32,'rk4')*ck['scale'].numpy()+ck['mean'].numpy()
np.savez(out/'poses_plot.npz',paired=x,cycle=sh,generated=gen,single=single)
