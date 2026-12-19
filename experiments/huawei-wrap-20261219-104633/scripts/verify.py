from refine import *
ctx=dr.RasterizeCudaContext()
def render(v,tag,i,center,span):
    W,H=480,640
    cam=K[i*2].clone()
    cam[0]*=W/items[i]['width']
    cam[1]*=H/items[i]['height']
    tri=t.tensor(np.vstack([faces,faces+v.shape[1]]),device='cuda',dtype=t.int32)
    def raster(pts,photo=False):
        xyz=pts.reshape(-1,3)
        if photo:
            p=xyz@cam.T
            w=p[:,2]
            xy=p[:,:2]/T([W,H])*2-w[:,None]
            clip=t.column_stack([xy,w-.4,w])
            size=(H+(8-H%8)%8,W+(8-W%8)%8)
            clip[:,:2]=(clip[:,:2]+w[:,None])*T([W/size[1],H/size[0]])-w[:,None]
        else:
            clip=t.cat([xyz,t.ones_like(xyz[:,:1])],1)
            size=(640,480)
        rast=dr.rasterize(ctx,clip[None].contiguous(),tri,resolution=size)[0]
        ids=rast[0,:,:,3].long()-1
        fg=ids>=0
        p,q,r=xyz[tri.long()].unbind(1)
        normal=t.nn.functional.normalize(t.linalg.cross(q-p,r-p),dim=1)[ids]
        rgb=T([[44,143,209],[237,132,66]])[(ids>=len(faces)).long()]
        shade=(normal@T([-.35,-.45,-.82])).clamp(0,1)
        mesh=rgb*(.55+.45*shade[:,:,None])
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

    imgs=[mesh]
    for angle in [np.pi/2,np.pi]:
        rot=T(fit.R.from_euler('y',angle).as_matrix())
        pts=(v-center)@rot.T
        imgs.append(raster(pts/T([span*.75,span,span*2])))
    assert cv2.imwrite(str(out/f'{tag}.jpg'),np.hstack(imgs),[cv2.IMWRITE_JPEG_QUALITY,92])

assert sha(cache)=='9153a29f9b509f2c978df0acb87d4a574cebc4e663925abf47bc744ff7cc0c95'
path=Path(sys.argv[2])
final=np.load(path/'stage3.npz')
y=T(final['x'])
translations=T(final['tr'])
vt,jt,ut=geom(y,translations)
ms=json.load(open(path/'before.json'))
mt=json.load(open(path/'stage3.json'))
assert json.loads(json.dumps(metrics(vt,jt,ut)))==mt
assert json.loads(json.dumps(metrics(vs,js,us)))==ms
def arm_cross(v):
    lab=skin[faces]
    left=((lab==20)|((lab>=25)&(lab<40))).any(1)
    right=((lab==21)|(lab>=40)).any(1)
    return count(v[faces[left]],v[faces[right]])
def checks(v,m):
    a,b=N(v).astype('float64')
    m['cross']=count(a[faces],b[faces])
    m['selfHands']=[arm_cross(a),arm_cross(b)]
def project_overlay(im,u,i):
    for p,color in enumerate([(209,143,44),(66,132,237)]):
        xy=(N(u[p])*[480/items[i]['width'],640/items[i]['height']]).round().astype(np.int32)
        for chain in [[4,3,2,1,5,6,7],[10,9,8,2],[13,12,11,5],[0,1]]+[[h]+list(range(h+k,h+k+4)) for h in [92,113] for k in [1,5,9,13,17]]:
            cv2.polylines(im,[xy[chain]],False,color,2,cv2.LINE_AA)
    return im
for i,k in enumerate(names):
    sl=slice(i*2,i*2+2)
    full=t.cat([vs[sl],vt[sl]]).reshape(-1,3)
    center=(full.amax(0)+full.amin(0))/2
    span=max(float((full-center).abs().amax(0)[1])*1.06,float((full-center)[:,[0,2]].abs().max())*1.45)
    rgb=cv2.resize(cv2.imread(items[i]['src_path']),(480,640),interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out/f'{k}_rgb.jpg'),rgb)
    for label,v,j,u,m in [('A',vs,js,us,ms[i]),('G',vt,jt,ut,mt[i])]:
        checks(v[sl],m)
        render(v[sl],k+label,i,center,span)
        cv2.imwrite(str(out/f'{k}{label}_pose.jpg'),project_overlay(rgb.copy(),u[sl],i))
    np.savez_compressed(out/f'{k}.npz',x=N(y[sl]),trans=N(translations[sl]),root_orient=N(root[sl]),betas=N(shape[sl]),K=N(K[i*2]),faces=faces,vertices=N(vt[sl]),uv=N(ut[sl]),j=N(jt[sl]),valid=N(valid[sl]),target=N(target[sl]),baseline_vertices=N(vs[sl]),baseline_uv=N(us[sl]))
    print(k,*[str([a['cross'],a['inside'],a['gap'],a['body'],a['hands'],a['selfHands']]) for a in [ms[i],mt[i]]],flush=True)
dump('metrics.json',dict(A=ms,G=mt))
dump('sha.json',{str(p):sha(p) for p in [cache,path/'stage3.npz',*Path('scripts').glob('*.py'),*out.glob('*.*')]})
