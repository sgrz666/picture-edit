from refine import *
p=Path('fit02/stage3.npz')
assert sha(p)=='ea3e43e278d74f56c66eb1518d4e5478751af359657632f7dde27b725de176c7'
z=np.load(p)
x1=T(z['x']); t1=T(z['tr'])
# Separate the right person's outstretched arm from the left person's folded arms.
x1[10:14]=x[10:14]
t1[10:14]=tr[10:14]
t1[11]+=tr[11]/tr[11,2]*.12
t1[13]+=tr[13]/tr[13,2]*.20
d=t.zeros_like(x1,requires_grad=True)
s=t.zeros_like(t1,requires_grad=True)
w=sc*T(fit.WSLOT)
w[11,113:]=0
w[11,[3,4]]=0
w[12,92:]=0
w[12,[3,4,6,7]]=0
w[13,113:]=0
anchors=[(11,19,160,311),(11,21,60,256),(11,40,32,262),
 (12,19,122,449),(12,21,165,336),(12,20,201,335),(12,18,188,446),
 (12,25,212,307),(12,40,157,305),(13,21,114,342),(13,40,101,313),
 (1,21,233,400),(1,40,249,355),(1,20,291,427),(1,25,244,429)]
bidx,kidx,_,_=zip(*anchors)
xy=T(anchors)[:,2:]
def extra(j):
    pts=j[list(bidx),list(kidx)]
    uv=(pts[:,None]@K[list(bidx)].transpose(1,2))[:,0]
    diff=uv[:,:2]/uv[:,2:]*scale[list(bidx),None]/2.25-xy
    v=j*1000
    loss=diff.square().sum()/65
    for i in [10,12]:
        a,b=v[i],v[i+1]
        loss+=t.relu(a[9,2]+115-b[19,2]).square()/90
    a,b=v[12],v[13]
    for hand in [20,21,25,40]:
        loss+=t.relu(a[hand,2]+100-a[15,2]).square()/90
    loss+=t.relu(a[15,2]+45-b[21,2]).square()/90
    loss+=t.relu(v[11,21,1]-v[10,17,1]).square()/80
    loss+=t.relu(v[11,21,2]-v[10,17,2]-165).square()/100
    return loss
tar=T([g[2] for g in goals if g])
for stage,(steps,lr) in enumerate([(95,.029),(80,.008),(60,.002),(55,.0005)]):
    opt=t.optim.Adam([d,s],lr=lr)
    for it in range(steps):
        y=x1+d
        tr2=t1+s*.24
        v,j,u=geom(y,tr2)
        if it%4==0: near=closest(v)
        if it%[10,7,5,4][stage]==0: active,_=pairs(v)
        err=((((u-target).norm(dim=-1)*scale[:,None]).square()+100).sqrt()-10)*w
        contact=(gaps(v,near)-tar).square().sum()/90
        routes=route(j)
        loss=(err.sum(1)/w.sum(1)).sum()*3+extra(j)+contact+routes[[0,5]].sum()+repel(v,active)*[.08,.75,3,13][stage]+(d.square().sum()+s.square().sum())*2
        opt.zero_grad()
        loss.backward()
        opt.step()
    with t.no_grad():
        y=x1+d
        tr2=t1+s*.24
        dump(f'stage{stage}.json',metrics(*geom(y,tr2)))
        np.savez(out/f'stage{stage}.npz',x=N(y),tr=N(tr2))
        print(stage,float(loss.detach()),flush=True)
dump('before.json',metrics(vs,js,us))
