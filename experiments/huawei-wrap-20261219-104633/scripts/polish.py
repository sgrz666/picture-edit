from refine import *
parent=Path('fit02/stage3.npz')
assert sha(parent)=='ea3e43e278d74f56c66eb1518d4e5478751af359657632f7dde27b725de176c7'
z=np.load(parent)
x1=T(z['x']); tr1=T(z['tr'])
# Re-seed h06 with the obscured arm behind the folded arms.
x1[10:12]=x[10:12]
tr1[10:12]=tr[10:12]
tr1[11]+=tr1[11]/tr1[11,2]*.36
w=sc.clone()
w[11,113:]=0
w[11,[3,4]]=0
d=t.zeros_like(x1,requires_grad=True)
s=t.zeros_like(tr1,requires_grad=True)
tar=T([g[2] for g in goals if g])
for stage,(steps,lr) in enumerate([(55,.002),(50,.001),(36,.00045),(30,.00017)]):
    opt=t.optim.Adam([d,s],lr=lr)
    for it in range(steps):
        y=x1+d
        tr2=tr1+s*.2
        v,j,u=geom(y,tr2)
        if it%3==0: near=closest(v)
        if it%[7,5,4,3][stage]==0: active,_=pairs(v)
        a,b=j[10]*1000,j[11]*1000
        behind=t.relu(130+a[9,2]-b[21,2]).square()/100+t.relu(70+a[9,2]-b[19,2]).square()/120
        hold=((j[1,40:52:3].mean(0)-j[0,18]).norm()*1000-84).square()/140
        delta=((u-target).norm(dim=-1)*scale[:,None]).square()
        weight=w*T(fit.WSLOT)[None]
        err=(((delta+100).sqrt()-10)*weight).sum(1)/weight.sum(1)
        contact=(gaps(v,near)-tar).square().sum()/65
        loss=err.sum()*3+behind+hold+contact+route(j).sum()*.45+repel(v,active)*[1,2,4,9][stage]+(d.square().sum()+s.square().sum())*1.6
        opt.zero_grad()
        loss.backward()
        opt.step()
    with t.no_grad():
        y=x1+d
        tr2=tr1+s*.2
        dump(f'stage{stage}.json',metrics(*geom(y,tr2)))
        np.savez(out/f'stage{stage}.npz',x=N(y),tr=N(tr2))
        print(stage,float(loss.detach()),flush=True)
dump('before.json',metrics(vs,js,us))
