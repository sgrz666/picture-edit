from refine import *
from scipy.spatial import cKDTree
# Use the first successful depth/contact routes as the per-image starting point.
parents=[Path(f'fit0{i}/stage3.npz') for i in range(1,5)]
choice=[4,2,3,4,1,4,4,1,4,4,4,4,4,4]
sources2=[np.load(p) for p in parents]
def stitch(key):
    return T(np.concatenate([sources2[c-1][key][2*i:2*i+2] for i,c in enumerate(choice)]))
x1=stitch('x')
tr1=stitch('tr')
v1,j1,u1=geom(x1,tr1)
origin=Path('fit05/stage3.npz')
z=np.load(origin)
x1=T(z['x'])
tr1=T(z['tr'])
print(sha(origin))
dump('parents.json',dict(sha=[sha(p) for p in parents],choice=choice))
left=np.flatnonzero(np.isin(skin,[18,20,*range(25,40)]))
right=np.flatnonzero(np.isin(skin,[19,21,*range(40,55)]))
trunk=np.flatnonzero(np.isin(skin,[0,3,6,9,12,13,14,15,22,23,24]))
def barriers(v):
    arr=N(v)
    result=[]
    for i,a in enumerate(arr):
        aa,bb,cc=a[faces].transpose(1,0,2)
        normals=np.cross(bb-aa,cc-aa)
        vn=np.zeros_like(a)
        for colid in faces.T: np.add.at(vn,colid,normals)
        vn/=np.maximum(np.linalg.norm(vn,axis=-1,keepdims=True),1e-10)
        for src,dst in [(np.r_[left,right],trunk),(left,right),(right,left)]:
            dist,ids=cKDTree(a[dst]).query(a[src])
            j=dst[ids]
            delta=a[src]-a[j]
            signed=(delta*vn[j]).sum(1)
            use=(dist<.110)&(signed<.020)&(abs(signed)>.3*dist)
            if use.any():
                # The palm may be completely inside the chest. Use the nearest outward normal.
                result.append(np.column_stack([i*len(a)+src[use],i*len(a)+j[use],vn[j[use]]]))
    rows=np.vstack(result) if result else np.empty((0,5))
    return t.as_tensor(rows[:,:2],device='cuda',dtype=t.long),T(rows[:,2:])
def selfloss(v,cb):
    ids,direction=cb
    vf=v.flatten(0,1)
    dd=((vf[ids[:,0]]-vf[ids[:,1]])*direction).sum(-1)*1000
    return t.relu(10-dd).square().sum()/250
d=t.zeros_like(x1,requires_grad=True)
s=t.zeros_like(tr1,requires_grad=True)
tar=T([g[2] for g in goals if g])
for stage,(steps,lr) in enumerate([(40,.0015),(36,.0008),(32,.00045),(24,.00018)]):
    opt=t.optim.Adam([d,s],lr=lr)
    for it in range(steps):
        v,j,u=geom(x1+d,tr1+s*.18)
        if it%4==0: near=closest(v)
        if it%[7,6,4,3][stage]==0: active,_=pairs(v); cb=barriers(v)
        delta=((u-u1).norm(dim=-1)*scale[:,None]).square()
        anchor=(delta[:,:24].sum()+delta[:,92:].sum()*.35)/3200
        contact=(gaps(v,near)-tar).square().sum()/55
        loss=anchor*1.6+contact+(repel(v,active)*2+selfloss(v,cb))*[.6,2,5,12][stage]+(d.square().sum()+s.square().sum())*8
        opt.zero_grad()
        loss.backward()
        opt.step()
    with t.no_grad():
        y=x1+d
        tr2=tr1+s*.18
        dump(f'stage{stage}.json',metrics(*geom(y,tr2)))
        np.savez(out/f'stage{stage}.npz',x=N(y),tr=N(tr2))
        print(stage,float(loss.detach()),flush=True)
dump('before.json',metrics(vs,js,us))
