from fusion import *
from audit_wrap import count
import warp as wp
wp.init()
cache=Path('baseline01/baseline.npz')
b=np.load(cache)
x=T(b['x'])
tr=T(b['tr'])
assert np.array_equal(b['valid'],N(valid))
vs,js,us=geom(x,tr)
assert np.allclose(N(us),b['uv'],atol=.01)
def query(src,dst):
    g=col.query_signed(src,dst,faces,10.)
    assert g['hit'].all()
    a,b=g['u'],g['v']
    bary=np.stack([a,b,1-a-b],1)
    tri=faces[g['face']]
    diff=src-(dst[tri]*bary[:,:,None]).sum(1)
    dist=np.linalg.norm(diff,axis=1)
    sign=g['sign']
    return dist*sign,tri,bary,diff*sign[:,None]/np.maximum(1e-8,dist[:,None])
def pairs(v):
    vv=N(v)
    constraints=[]
    metrics=[]
    for i in range(n*2):
        dist,tri,bary,normal=query(vv[i],vv[i^1])
        sel=np.flatnonzero(dist<.014)
        if len(sel):
            constraints.append(np.column_stack([sel+i*len(dist),tri[sel]+(i^1)*len(dist),bary[sel],normal[sel]]))
        metrics.append([int((dist<0).sum()),max(0,-float(dist.min())*1000)])
    rows=np.concatenate(constraints) if constraints else np.zeros((0,10))
    return (t.as_tensor(rows[:,:4],device='cuda',dtype=t.long),T(rows[:,4:7]),T(rows[:,7:])),np.array(metrics).reshape(n,2,2)
def repel(v,cache):
    ids,wt,norm=cache
    v=v.flatten(0,1)
    diff=v[ids[:,0]]-(v[ids[:,1:]]*wt[:,:,None]).sum(1)
    signed=(diff*norm).sum(-1)*1000
    return t.relu(4-signed).square().sum()/140
parts={'L':[20,*range(25,40)],'R':[21,*range(40,55)],'head':[15,22,23,24],'LS':[13,16],'RS':[14,17],'LA':[16,18],'RA':[17,19],'body':[3,6,9],'RF':[19,21],'LF':[18,20]}
groups={k:np.flatnonzero(np.isin(skin,v)) for k,v in parts.items()}
# Left/right in part codes are anatomical. Tuple order follows image left, right.
goals=[
 ('LA','R',3),None,('head','head',9),('R','R',3),('RS','R',4),
 ('LS','RS',20),('RS','R',7),('LS','RS',10),('R','L',65),
 ('LA','R',4),('head','head',3),('L','R',65),('LS','RS',10),('LA','R',5)]
# Do not force literal contact across clothing or in air.
def route(j):
    terms=[]
    for i in range(n):
        a,b=j[2*i:2*i+2]*1000
        if i==0: r=[t.relu(35+b[21,2]-a[18,2]),t.relu(35+b[20,2]-a[18,2])]
        if i==1: r=[t.relu(1050+a[15,2]-b[15,2]),t.relu(120+a[21,2]-a[15,2])]
        if i==2: r=[t.relu(60+b[15,2]-a[15,2])]
        if i==3: r=[(a[40:52:3].mean(0)-b[40:52:3].mean(0)).norm()-57,t.relu(80+b[21,2]-b[17,2])]
        if i in [4,6,7]: r=[t.relu(105+a[9,2]-b[19,2]),t.relu(20+b[21,2]-a[9,2])]
        if i==5:r=[t.relu(85+a[9,2]-b[9,2]),t.relu(65+a[20,2]-a[9,2]),t.relu(65+a[21,2]-a[9,2])]
        if i==8:r=[t.relu((a[21,2]-b[20,2]).abs()-60),t.relu(100+a[21,1]-a[15,1]),t.relu(100+b[20,1]-b[15,1])]
        if i==9:r=[t.relu(35+b[21,2]-a[16,2])]
        if i==10:r=[t.relu(75+a[15,1]-b[15,1])]
        if i==11:r=[t.relu((a[20,2]-b[21,2]).abs()-80)]
        if i==12:r=[t.relu(90+b[20,2]-b[16,2])]
        if i==13:r=[t.relu(45+b[21,2]-a[16,2]),t.relu(90+a[11,1]-a[10,1]),t.relu(90+b[10,1]-b[11,1])]
        terms.append(t.stack(r).square().sum()/160)
    return t.stack(terms)
def closest(v):
    points=N(v)
    from scipy.spatial import cKDTree
    ii=[];jj=[]
    for i,pair in enumerate(goals):
        if not pair: continue
        l,r=map(groups.get,pair[:2])
        dist,idx=cKDTree(points[2*i+1,r]).query(points[2*i,l])
        sel=dist.argmin()
        ii.append(l[sel]+2*i*len(skin))
        jj.append(r[idx[sel]]+(2*i+1)*len(skin))
    return (ii,jj)
def gaps(v,p):
    v=v.flatten(0,1)
    return (v[p[0]]-v[p[1]]).norm(dim=-1)*1000
def metrics(v,j,u):
    _,m=pairs(v)
    distances=iter(N(gaps(v,closest(v))).tolist())
    e=(u-target).norm(dim=-1)*scale[:,None]
    outm=[]
    for i in range(n):
        sl=slice(i*2,i*2+2)
        def err(r):
            vals=e[sl,r][valid[sl,r]]
            return round(float(vals.mean()),2) if len(vals) else None
        outm.append(dict(id=names[i],inside=int(m[i,:,0].sum()),mm=round(float(m[i,:,1].max()),2),body=err(slice(0,24)),hands=err(slice(92,134)),relation=goals[i],gap=round(next(distances),2) if goals[i] else None,route=round(float(route(j)[i]),3)))
    return outm
def refine():
    d=t.zeros_like(x,requires_grad=True)
    # Change the initial relative depth while preserving projected pelvis.
    z=T([-.23,0,0,0,.125,.24,.33,.18,0,0,0,0,-.18,-.11])
    delta=t.stack([-z/2,z/2],1).reshape(-1,1)
    shift=(tr/tr[:,2:]*delta/.20).detach().requires_grad_(True)
    tar=T([g[2] for g in goals if g])
    for stage,(steps,lr) in enumerate([(75,.009),(60,.0035),(50,.0015),(48,.0004)]):
        opt=t.optim.Adam([d,shift],lr=lr)
        for it in range(steps):
            v,j,u=geom(x+d,tr+shift*.20)
            if it%4==0: near=closest(v)
            if it%[10,6,4,3][stage]==0: active,_=pairs(v)
            contact=(gaps(v,near)-tar).square().sum()/120
            prior=(d.square().sum()+shift.square().sum())*1.6
            loss=reproj(u).sum()*4+prior+route(j).sum()*.65+contact*.5+repel(v,active)*[.5,1,3,10][stage]
            opt.zero_grad()
            loss.backward()
            opt.step()
        print('stage',stage,float(loss.detach()),flush=True)
        with t.no_grad():
            v,j,u=geom(x+d,tr+shift*.20)
            m=metrics(v,j,u)
            dump(f'stage{stage}.json',m)
            np.savez(out/f'stage{stage}.npz',x=N(x+d),tr=N(tr+shift*.2))
if __name__=='__main__':
    print('start',flush=True)
    dump('before.json',metrics(vs,js,us))
    refine()
