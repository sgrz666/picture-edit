import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]
geo=Path('/data/shangguanrz/datasets/xiaohognshu(two-rl)/geometry')
rl=root.parent/'group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z'
prev=root.parent/'双人RL样本原生Qwen骨架与深度图对照-20261227'/'output/paired'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def prepare(group):
    cond=rl/'conditions'/group
    m=read(cond/'manifest.json')
    g=m['groups'][0]
    pair=m['provenance']['pair']
    assert m['pose_backend']=='sdpose' and g['group_id']==pair['pair_id']==group
    rect=m['canvas']['target']['valid_rect']
    assert rect==m['canvas']['source']['valid_rect'] and rect[:2]==[0,0]
    w,h=rect[2:]
    files={}
    for key in ['source','pose','target']:
        p=cond/(key+'.png')
        assert sha(p)==g[key]['sha256']
        files[key]=str(p)
        im=Image.open(p).convert('RGB')
        assert im.size==tuple(m['hw'][::-1])
        if key!='pose':
            raw=Image.open(pair[key+'_rgb_path']).convert('RGB')
            assert raw.size==(w,h) and raw.tobytes()==im.crop(rect).tobytes(),key
    f=pair['target_frame_id']
    rec=read(geo/f'records/{f}.json')
    mesh=geo/f'sdpose_opt_pen/{f}_opt.npz'
    z=np.load(mesh,allow_pickle=False)
    assert z['vertices_ref'].shape==(2,10475,3) and z['K'].shape==(3,3)
    assert np.isfinite(z['vertices_ref']).all() and np.isfinite(z['K']).all()
    assert rec['fid']==f and (rec['width'],rec['height'])==(w,h)
    paths=[geo/f'depth/sdpose_opt_pen/{key}/{f}_depth.png' for key in ['p0','p1','combined']]
    ownerfile=geo/f'part/sdpose_opt_pen/owner/{f}_owner.png'
    owner=np.array(Image.open(ownerfile))
    a,b,c=[np.array(Image.open(p),dtype=np.int32) for p in paths]
    mask=c>0
    assert c.shape==(h,w) and np.array_equal(mask,owner>0)
    assert [int((owner==k).sum()) for k in [1,2]]==[rec['owner_p0_pixels'],rec['owner_p1_pixels']]
    assert np.array_equal(mask,(a>0)|(b>0))
    nearest=np.minimum(np.where(a,a,65536),np.where(b,b,65536))
    delta=int(np.abs(nearest[mask]-c[mask]).max())
    assert delta<=1,delta
    lo,hi=int(c[mask].min()),int(c.max())
    assert 0<lo<hi<65535
    gray=np.zeros(m['hw'],dtype=np.uint8)
    gray[:h,:w][mask]=np.rint(32+223*(hi-c[mask])/(hi-lo)).astype(np.uint8)
    assert np.count_nonzero(gray)==rec['fg_pixels']==int(mask.sum())
    entry=audit[group]
    old=entry['prompt']
    assert old.count('skeleton')==2
    prompt=old.replace('Follow the skeleton', 'Use <image2> only for pose. If it shows a colored skeleton, follow its joints. If it shows a grayscale depth map, brighter means closer and darker means farther. Follow the depicted pose').replace('Keep the skeleton invisible','Keep the control map invisible')
    assert 'skeleton invisible' not in prompt and 'Follow the depicted pose' in prompt
    case=group.split('_')[-2]
    reuse=case in ('1291','1410')
    if reuse:
        past=read(prev/case/'case.json')
        assert past['prompt']==prompt and past['group']==group and past['manifest']==m['manifest_sha256']
    d=root/'data'/case
    d.mkdir()
    for k,p in files.items():
        shutil.copyfile(p,d/(k+'.png'))
    Image.fromarray(gray).convert('RGB').save(d/'depth.png')
    hashes={k:sha(d/(k+'.png')) for k in ['source','pose','target','depth']}
    meta=dict(group=group,frame=f,files=files,hashes=hashes,reuse=reuse,rect=rect,prompt=prompt,
              split=entry['split'],manifest=m['manifest_sha256'],depth_mm=[lo,hi],fg_frac=rec['fg_frac'],
              overlap=int(((a>0)&(b>0)).sum()),max_diff_mm=delta,background_nonzero=int(np.count_nonzero(gray[:h,:w][~mask])),
              geometry_sha={str(p):sha(p) for p in [mesh,*paths,ownerfile]})
    (d/'case.json').write_text(json.dumps(meta,indent=2))
    print(case,lo,hi,delta,meta['overlap'],flush=True)


audit=read(rl.parent/'two-image-q4-20261219T032337Z/audit.json')['rows']
pool=read(root/'data/pool.json')
for i in sys.argv[1:]:
    try:
        prepare(pool[int(i)][1])
    except Exception as exc:
        print('EXCLUDED',i,pool[int(i)][1],type(exc).__name__,exc,flush=True)
