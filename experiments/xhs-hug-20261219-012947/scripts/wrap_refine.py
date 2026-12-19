import fit as f
from fit import t, np, T, N, model, skin, K, a, out, sys, faces
from pathlib import Path
p=Path('run01/B5.npz')
assert f.sha(p)=='9e8b91788e1074fecba3692b0596de0f25a79a4ff5ceb04fcecdbcca3c5ea87f'
x=T(np.load(p)['x'])
v0,u0=f.forward(x)
assert np.array_equal(N(v0),np.load(p)['vertices'])
def joints(x):
    return model(betas=T(a['betas']),global_orient=T(a['root_orient']),transl=T(a['trans']),body_pose=x[:,:21].reshape(2,-1),left_hand_pose=x[:,21:36].reshape(2,-1),right_hand_pose=x[:,36:].reshape(2,-1)).joints
j0=joints(x)
if sys.argv[2]=='inspect':
    print(t.cuda.mem_get_info())
    for i in (0,1):
        for k in (0,3,6,9,13,14,16,17,18,19,20,21,25,40):
            pt=j0[i,k]
            print(i,k,N(pt*1000).round(),N((K@pt)[:2]/pt[2]).round())
    for y in range(100,426,50):
        b=v0[1,((v0[1,:,1]*1000-y).abs()<20)&(skin<16)]
        print(y,N(b.amin(0)*1000).round(),N(b.amax(0)*1000).round())
    for i,g in enumerate(f.query(v0)):
        ix=g['sign']<0
        print(i,np.unique(N(skin)[ix],return_counts=True),np.unique(N(skin)[faces[g['face'][ix],0]],return_counts=True))
    print('x',N(x[0,[12,15,17,19]]))
    sys.exit()
from fit import gap
import json
# Original pixel anchors and camera-space hypotheses (mm). Positive z goes away.
controls=dict(left_hand_edge=[916,1150],right_wrist=[724,1204],
              elbow_behind=[207,191,1218],left_wrist_side=[306,338,1025],
              left_palm=[273,367,924],right_palm=[218,339,871],
              torso_shift=[-55,0,-42])
d=t.zeros_like(x,requires_grad=True)
shift=t.zeros(3,device='cuda',requires_grad=True)
active=t.zeros_like(x)
active[0,[2,5,8,11,12,13,14,15,16,17,18,19,20]]=1
active[1,[12,13,15,16,18,20]]=1
trans0=T(a['trans'])
def geom(y,s):
    obj=model(betas=T(a['betas']),global_orient=T(a['root_orient']),transl=trans0+t.stack([s*0,s]),body_pose=y[:,:21].reshape(2,-1),left_hand_pose=y[:,21:36].reshape(2,-1),right_hand_pose=y[:,36:].reshape(2,-1))
    j=obj.joints
    k=j[:,f.fit.IDX.clip(0)].clone()
    k[:,1]=j[:,16:18].mean(1)
    z=k@K.T
    return obj.vertices,j,z[:,:,:2]/z[:,:,2:]
def palms(j):
    return t.stack([j[0,[25,28,31,34]].mean(0),j[0,[40,43,46,49]].mean(0)])
def norm2(v):
    return v.square().sum(-1).mean()
def measure(v,j,u):
    q=f.query(v)
    depths=np.concatenate([g['penetration_depth'] for g in q])*1000
    labels=N(skin)
    touched=[]
    for i,g in enumerate(q):
        ix=g['sign']<0
        touched.append([np.unique(labels[ix]).tolist(),np.unique(labels[faces[g['face'][ix],0]]).tolist()])
    dist=q[0]['distance']*1000
    other=labels[faces[q[0]['face'],0]]
    waist=np.isin(other,[0,3,6,9]) & (N(v[0,:,1])>.21) & (N(v[0,:,1])<.44)
    def near(mask):
        return round(float(dist[mask & waist].min(initial=999)),2)
    err=(u-f.target).norm(dim=-1)
    return dict(mm=round(float(depths.max()),3),inside=int((depths>0).sum()),over2=int((depths>=2).sum()),hits=touched,
        errors=[[round(float(err[i,list(r)][f.ok[i,list(r)]].mean()),2) for r in f.fit.GROUPS.values()] for i in (0,1)],
        arm_waist_mm=[near(np.isin(labels,[16,18,20])|((labels>=25)&(labels<40))),near(np.isin(labels,[19,21])|(labels>=40))],
        gap=round(float(gap(v)),3),arm_uv=N(u[0,[5,6,7,4]]).round().tolist(),
        arm_xyz=N(j[0,[16,18,20,19,21]]*1000).round().tolist(),torso=N(j[1,[3,6]]*1000).round().tolist())
def write(tag,y,s):
    with t.no_grad():
        v,j,u=geom(y,s)
        m=measure(v,j,u)
        print(tag,m)
        f.write_json(out/(tag+'.json'),m)
        with open(out/(tag+'.npz'),'xb') as h:
            np.savez_compressed(h,x=N(y),shift=N(s),vertices=N(v),joints=N(j),uv=N(u),K=a['K'],faces=faces,betas=a['betas'],trans=N(trans0+t.stack([0*s,s])),root_orient=a['root_orient'],eligible=N(f.ok),skin=N(skin))
        z=np.load(out/(tag+'.npz'))
        assert t.equal(geom(T(z['x']),T(z['shift']))[0],v)
        f.render(v,u,tag)
        small=np.hstack([f.cv2.resize(f.cv2.imread(str(out/(tag+'_'+k+'.png'))),(330,440)) for k in ['overlay','front','back','side']])
        f.cv2.imwrite(str(out/(tag+'.jpg')),small)
        return m
old=measure(v0,j0,u0)
f.write_json(out/'before.json',old)
print('before',old)
idx=t.tensor(faces,device='cuda',dtype=t.long)
def collision(v):
    total=0
    for i,g in enumerate(f.query(v)):
        ids=np.where((g['distance']<.006)|(g['sign']<0))[0]
        if len(ids):
            dst=(v[1-i,idx[g['face'][ids]]]*T(g['bary'][ids])[:,:,None]).sum(1)
            diff=(v[i,ids]-dst)*1000
            signed=diff.norm(dim=1)*T(g['sign'][ids])
            cost=t.relu(3-signed).square()
            total=total+(cost.sum()/20+cost.max())/35
    return total
w=f.ok.float()
w[:,24:92]*=.25
w[0,6]=0
w[0,92:113]=1
w[1,113]=5
w[0,4]=4
w[0,7]=2
w[1,0]=4
anchors=T([controls[k] for k in ['elbow_behind','left_wrist_side','left_palm','right_palm']])
parent=Path('waist1017/E3.npz')
assert f.sha(parent)=='44cd9caeafbae31f666a37eae1156a716f3995f0c55534125a2aa616d4317aac'
z=np.load(parent)
f.write_json(out/'conditions.json',dict(parent=f.sha(parent),code=f.sha(__file__),controls=controls))
active[:,[0,1,3,4,11,14]]=1
active[1,[2,5,8]]=1
active[0,21:]=1
with t.no_grad():
    d.copy_(T(z['x'])-x)
    shift.copy_(T(z['shift'])*10)
ref=d.detach().clone()
w[0,92:113]*=2
w[:,24:92]*=1.8
w[0,113:]*=1.5
w[1,113]=7
# Repel vertices of opposite hands. Audit triangle crossings independently.
def self_cost(v):
    pairs=t.cdist(v[0,f.hands[0]],v[0,f.hands[1]],compute_mode='donot_use_mm_for_euclid_dist')
    return t.relu(4.-1000*pairs).square().sum()/4
for stage,(steps,lr) in enumerate([(85,.0018),(70,.0008),(60,.00025)]):
    opt=t.optim.Adam([d,shift],lr=lr)
    best=None
    for it in range(steps):
        opt.zero_grad()
        y=x+active*d
        s=shift*.1
        v,j,u=geom(y,s)
        px=((u-f.target).norm(dim=-1).square()+64).sqrt()-8
        data=(w*px).sum()/42
        order=t.relu(144+(j[1,6,2]-j[0,18,2])*1000).square()/15+t.relu(128+(j[1,3,0]-j[0,20,0])*1000).square()/15
        prior=4*(d-ref).square().sum()+32*(d[0,21:]**2).sum()+30*(d[1,[2,5,8]]**2).sum()
        loss=data+order+prior+collision(v)*[2,4,10][stage]+self_cost(v)*[1,2,4][stage]+1.5*(gap(v)-2.5).abs()
        if best is None or float(loss.detach())<best[0]:
            best=(float(loss.detach()),d.detach().clone(),shift.detach().clone())
        loss.backward()
        opt.step()
    with t.no_grad():
        d.copy_(best[1])
        shift.copy_(best[2])
        write('F'+str(stage),x+active*d,shift*.1)

