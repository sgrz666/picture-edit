import sys, json, hashlib, time, importlib
from pathlib import Path
import numpy as np
import torch as t
import smplx, cv2
import nvdiffrast.torch as dr

base = Path('/data/shangguanrz/pic-edit-experiments/姿态估计/xiaohongshu_two_pose_opt_20261123')
geo = base/'pic_v6_geo'
name = 'a_685296d4000000002400a21b_1'
sys.path.extend([str(base/'scripts'), '/home/shangguanrz/project/pic-edit/experiments/9.hi4d/mete-test/dual_mesh_refine_20261103_v1/scripts'])
fit = importlib.import_module('05_batch_sdpose_opt')
import collision as col
out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
paths = [geo/k/(name+'_'+v+'.npz') for k,v in [('sdpose_opt_pen','opt'),('sdpose','sdpose'),('step4_ours','start')]]
impath = Path(json.load(open(base/'image_index_pic_v6.json'))['images'][0]['src_path'])
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = paths+[impath,fit.SMPLX_FILE,fit.__file__,base/'scripts/04_batch_sdpose.py',col.__file__,__file__]
hashes = {str(p):sha(p) for p in files}
assert list(hashes.values())[:7] == """b24e2a1d0f050557d2923765852b1515f549888cb2662217c5d33803c83926de
7271c4863155683d274b42a971748e17ea94a29ba43c2d69ecd333606e793dac
16b98b7d5c578a3f09ad4dc061cef539a1f7ffaf358fb517c732c2219fe8e348
dd42c5d28f017dba85ae30c2cb7882144fe9402a05fe60354ac0777fddccf322
376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992
5c8c1bb4ede32951c4a65501df835c602cedebb5a4c29eda3f24cc46f8908da6
f526a5ec8c42bcbf66a9675b44b786a10d8b9eb34e149ac65a5a3da93c54371b""".split()
a,sd,start = map(np.load,paths)
image = cv2.imread(str(impath))
H,W = image.shape[:2]
def T(x):
    return t.as_tensor(x,device='cuda',dtype=t.float32)
def N(x):
    return x.detach().cpu().numpy()
model = smplx.SMPLX(fit.SMPLX_FILE,gender='neutral',use_pca=False,flat_hand_mean=True,num_betas=10,num_expression_coeffs=10,use_face_contour=True,batch_size=2).cuda().eval().requires_grad_(False)
faces = model.faces.astype(np.int32)
K=T(a['K'])
def params(z):
    return t.cat([T(z[k]).reshape(2,-1,3) for k in ('pose_body','pose_lhand','pose_rhand')],1)
x0=params(a)
def forward(x,z=a):
    o=model(betas=T(z['betas']),global_orient=T(z['root_orient']).reshape(2,3),transl=T(z['trans']).reshape(2,3),body_pose=x[:,:21].reshape(2,-1),left_hand_pose=x[:,21:36].reshape(2,-1),right_hand_pose=x[:,36:].reshape(2,-1))
    j=o.joints[:,fit.IDX.clip(0)].clone()
    j[:,1]=o.joints[:,16:18].mean(1)
    p=j@K.T
    return o.vertices,p[:,:,:2]/p[:,:,2:]
def stack(key):
    return T(np.stack([sd[f'p{i}_{key}'] for i in range(2)]))
target=stack('kp134')
score=stack('score134')
def valid(q):
    return ((q>=0)&(q<T([W,H]))).all(-1)
ok=valid(target)&valid(forward(params(start),start)[1])&(score>=.3)&t.isfinite(score)
target=target.nan_to_num()
def nearest(src,dst,f):
    g=col.query_signed(src,dst,f,4.)
    assert g['hit'].all()
    u,v=g['u'],g['v']
    g['bary']=np.stack([u,v,1-u-v],1)
    g['closest']=(dst[f[g['face']]]*g['bary'][:,:,None]).sum(1)
    g['distance']=np.linalg.norm(src-g['closest'],axis=1)
    g['penetration_depth']=np.where(g['sign']<0,g['distance'],0.)
    return g
def query(v):
    return [nearest(N(v[i]),N(v[1-i]),faces) for i in range(2)]

def stats(x):
    v,u=forward(x)
    q=query(v)
    assert all(g['hit'].all() for g in q)
    dep=np.concatenate([g['penetration_depth'] for g in q])*1000
    err=(u-target).norm(dim=-1)
    return dict(errors=[[round(float(err[i,list(r)][ok[i,list(r)]].mean()),3) for r in fit.GROUPS.values()] for i in range(2)],mm=round(float(dep.max()),3),inside=int((dep>0).sum()),over2=int((dep>=2).sum()),deepest=N(v).reshape(-1,3)[dep.argmax()].tolist(),who=int(dep.argmax()//v.shape[1]),joint=int(skin[dep.argmax()%v.shape[1]]),gap=round(float(gap(v)),3))
def check():
    tetra=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
    test=nearest(np.array([[.1,.15,.2],[-.1,.15,.2]]),tetra,np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]]))
    assert np.allclose(test['penetration_depth'],[.1,0])
    v,u=forward(x0)
    print(stats(x0),fit.measure_pair_pen(v,t.tensor(faces,device='cuda')),N(ok.sum(1)),W,H)
    print('delta',abs(N(v)-a['vertices_ref']).max())
    for i in range(2):
        for r in [0,2,3,4,5,6,7,92,113]:
            print(i,r,N(u[i,r]).round(),N(target[i,r]).round(),round(float(score[i,r]),2),bool(ok[i,r]))
        for j in (92,113):
            print('valid',N(ok[i,j:j+21]).sum(),'center',N(target[i,j:j+21][ok[i,j:j+21]].mean(0)))
    print('deepest pixel',N(K@T(stats(x0)['deepest'])))
    print('shapes',a['faces'].shape,a['betas'].shape)


def render(v,u,tag):
    ctx=dr.RasterizeCudaContext()
    tri=t.tensor(np.vstack([faces,faces+v.shape[1]]),device='cuda',dtype=t.int32)
    def raster(pts,photo=False):
        xyz=pts.reshape(-1,3)
        if photo:
            p=xyz@K.T
            w=p[:,2]
            xy=p[:,:2]/T([W,H])*2-w[:,None]
            clip=t.column_stack([xy,w-.4,w])
            size=(H+(8-H%8)%8,W+(8-W%8)%8)
            clip[:,:2]=(clip[:,:2]+w[:,None])*T([W/size[1],H/size[0]])-w[:,None]
        else:
            clip=t.cat([xyz,t.ones_like(xyz[:,:1])],1)
            size=(768,640)
        rast=dr.rasterize(ctx,clip[None].contiguous(),tri,resolution=size)[0]
        ids=rast[0,:,:,3].long()-1
        fg=ids>=0
        p,q,r=xyz[tri.long()].unbind(1)
        normal=t.nn.functional.normalize(t.linalg.cross(q-p,r-p),dim=1)[ids]
        rgb=T([[44,143,209],[237,132,66]])[(ids>=len(faces)).long()]
        shade=(normal@T([-.35,-.45,-.82])).clamp(0,1)
        mesh=rgb*(.43+.57*shade[:,:,None])
        mesh[~fg]=246
        def byte(x):
            return N(x.clamp(0,255)).astype('uint8')
        if photo:
            depth=dr.interpolate(xyz[None,:,2:].contiguous(),rast,tri)[0][0,:,:,0]
            depth[~fg]=0
            norm=(normal+1)*127.5
            norm[~fg]=0
            mask=fg.int()*(1+(ids>=len(faces)).int())
            for key,im in [('normal',byte(norm)[:,:,::-1]),('depth',N(depth*1000).round().astype('uint16')),('mask',byte(mask))]:
                assert cv2.imwrite(str(out/f'{tag}_{key}.png'),im[:H,:W])
            return byte(mesh)[:H,:W,::-1]
        return byte(mesh)[:,:,::-1]
    mesh=raster(v,True)
    sk=image.copy()
    for i,color in enumerate([(209,143,44),(66,132,237)]):
        xy=N(u[i]).round().astype(int)
        for chain in [[4,3,2,1,5,6,7],[10,9,8,2],[13,12,11,5],[0,1]]+[[h]+list(range(h+k,h+k+4)) for h in [92,113] for k in [1,5,9,13,17]]:
            cv2.polylines(sk,[xy[chain]],False,color,4,cv2.LINE_AA)
        for j in np.where(N(ok[i]))[0]:
            if j<24 or j>=92:
                cv2.circle(sk,tuple(N(target[i,j]).astype(int)),4,(70,255,100),-1)
    for k,im in [('front',mesh),('overlay',sk)]:
        assert cv2.imwrite(str(out/f'{tag}_{k}.png'),im)
    for k,angle in [('side',np.pi/2),('back',np.pi)]:
        rot=T(fit.R.from_euler('y',angle).as_matrix())
        pts=(v-center)@rot.T
        assert cv2.imwrite(str(out/f'{tag}_{k}.png'),raster(pts/T([span*5/6,span,span*2])))

v0,u0=forward(x0)
center=(v0.amax((0,1))+v0.amin((0,1)))/2
span=float((v0-center).abs().max())*1.1
# Visible contact between the two hands of the person in blue.
skin=model.lbs_weights.argmax(1)
hands=[((skin==j)|((skin>=lo)&(skin<lo+15))).nonzero().flatten() for j,lo in [(20,25),(21,40)]]
def gap(v):
    return 1000*t.cdist(v[0,hands[0]],v[0,hands[1]],compute_mode='donot_use_mm_for_euclid_dist').min()
print('hand gap',float(gap(v0)))
if sys.argv[2]=='preview':
    render(v0,u0,'init')
    sys.exit()

if sys.argv[2]=='check':
    check()
    sys.exit()

def write_json(path,obj):
    with open(path,'x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
def read(tag):
    return T(np.load(out/(tag+'.npz'))['x'])
def save(tag,x):
    v,u=forward(x)
    with open(out/(tag+'.npz'),'xb') as f:
        np.savez_compressed(f,x=N(x),vertices=N(v),uv=N(u),K=a['K'],faces=faces,betas=a['betas'],trans=a['trans'],root_orient=a['root_orient'],eligible=N(ok))
    m=stats(x)
    assert stats(read(tag))==m
    assert t.equal(forward(read(tag))[0],v)
    write_json(out/(tag+'.json'),m)
    print(tag,m)
    return m
def rank(m):
    (b,f,l,r),(b1,f1,l1,r1)=m['errors']
    return m['mm']+m['over2']*.025+.22*r1+.35*(b+b1)+.5*(l+r+l1)+.2*(f+f1)+max(m['gap']-5,0)*.3
def step(arm,i,code,lr,pen,wr):
    tick=time.perf_counter()
    prior='A' if i==1 else arm+str(i-1)
    x=read(prior)
    mask=t.zeros_like(x)
    if code=='all':
        mask.fill_(1)
    else:
        for segment in code.split('_'):
            person,*j=map(int,segment.split('-'))
            mask[person,[k-1 for k in j]]=1
    delta=t.zeros_like(x,requires_grad=True)
    opt=t.optim.Adam([delta],lr=lr)
    rows=[]
    options=[]
    w=ok.float()*score.nan_to_num()
    w[:,24:92]*=.1
    w[1,113]*=wr
    for it in range(10):
        opt.zero_grad()
        v,u=forward(x+delta*mask)
        e=(u-target).norm(dim=-1)
        loss=((t.sqrt(100+e.square())-10)*w).sum()/100+2*(x+delta*mask-x0).square().sum()
        for p,g in enumerate(query(v)):
            inside=g['sign']<0
            if inside.any():
                dst=(v[1-p,t.as_tensor(faces[g['face'][inside]],device='cuda').long()]*T(g['bary'][inside])[:,:,None]).sum(1)
                d=(v[p,inside]-dst).norm(dim=1)*1000
                loss=loss+pen*(d.square().sum()/10000+d.max()*.12)
        if arm=='D':
            loss=loss+.25*(gap(v)-2).abs()
        loss.backward()
        opt.step()
        candidate=(x+delta.detach()*mask).clone()
        assert t.equal(candidate[mask==0],x[mask==0])
        options.append(candidate)
        rows.append(stats(candidate))
    best=min(range(10),key=lambda j:rank(rows[j]))
    accepted=rank(rows[best])<rank(stats(x))
    tag=arm+str(i)
    y=options[best] if accepted else x
    m=save(tag,y)
    assert m==(rows[best] if accepted else stats(x))
    write_json(out/(tag+'_steps.json'),dict(control=[code,lr,pen,wr],selected=best+1 if accepted else 0,steps=rows,seconds=time.perf_counter()-tick))
    if arm=='C':
        render(*forward(y),tag)
    return y

cmd=sys.argv[2]
if cmd=='start':
    check()
    assert t.equal(v0,T(a['vertices_ref']))
    write_json(out/'inputs.json',dict(sha256=hashes,pose_backend='sdpose',threshold=.30,layout='geometry134',count=N(ok.sum(1)).tolist(),groups=list(fit.GROUPS)))
    save('A',x0)
    render(v0,u0,'A')
    assert cv2.imwrite(str(out/'original.png'),image)
    step('C',1,'1-17-19',.012,.6,14)
elif cmd=='C':
    step('C',int(sys.argv[3]),sys.argv[4],*map(float,sys.argv[5:]))
elif cmd in ['B','D']:
    for i in range(1,6):
        ctrl=['all',.003,1,6] if cmd=='B' else json.load(open(out/f'C{i}_steps.json'))['control']
        y=step(cmd,i,*ctrl)
    render(*forward(y),cmd+'5')

