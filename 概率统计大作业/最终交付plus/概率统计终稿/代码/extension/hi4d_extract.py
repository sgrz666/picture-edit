"""Read the existing official SMPL arrays only. Requires the Hi4D pilot archive."""
from pathlib import Path
import numpy as np,json,hashlib,sys
from scipy.spatial.transform import Rotation
src=Path(sys.argv[1])
def read(name,digest):
    p=src/('processed_'+name+'_1500.jsonl')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    return [json.loads(x) for x in p.read_text().splitlines()]
seq=read('sequences','e2bb914e169d1dc9d507a6e26625b70832c247e2d75aa6e04b8c1ccfe4f014f3')
cams={(j['pair'],j['action']):j for j in seq}
rows=[];pairs=[];actions=[];frames=[]
for x in read('frames','7fb296a88bec776bbfc6ba34f4336cf77c8b782a4517504132bc78f6ec879952'):
    p,a=x['pair'],x['action'];cam=cams[p,a]
    assert cam['camera_id']==x['camera_id'] and cam['extrinsic_mode']=='direct'
    with np.load(src/'raw'/p/a/'smpl'/Path(x['official_smpl']).name) as d:
        horizontal=(d['verts'].mean(1)@np.array(cam['R_world_to_camera']).T+cam['t_world_to_camera'])[:,0]
        v=d['body_pose'][np.argsort(horizontal),:63]
        rows.append(Rotation.from_rotvec(v.reshape(-1,3)).as_rotvec().reshape(126))
        pairs.append(p);actions.append(p+'/'+a);frames.append(x['frame_id'])
X=np.array(rows)
assert X.shape==(1500,126) and np.isfinite(X).all() and len(set(pairs))==10 and len(set(actions))==30
with open(sys.argv[2],'xb') as f:np.savez_compressed(f,X=X,pairs=pairs,actions=actions,frames=frames)
print(X.shape,hashlib.sha256(X.tobytes()).hexdigest())
