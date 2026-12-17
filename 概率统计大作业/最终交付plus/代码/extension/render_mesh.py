"""Render statistical samples only. Requires a licensed neutral SMPL-X file."""
from pathlib import Path
import numpy as np,sys,hashlib
from pose_mesh import _decode_poses,_mesh_faces_for_plot
from matplotlib.figure import Figure
from matplotlib.collections import PolyCollection
import torch
torch.set_num_threads(3)
model=Path(sys.argv[1])
assert hashlib.sha256(model.read_bytes()).hexdigest()=='376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992'
d=np.load('poses_plot.npz')
for key in d:
    V,F=_decode_poses(d[key].reshape(6,63).astype('float32'),model,'cpu')
    fig=Figure(figsize=(10,2.14))
    for i,vert in enumerate(V):
        ax=fig.add_axes([(i//2)/3+.156*(i%2),0,.155,1])
        p,c=_mesh_faces_for_plot(vert,F)
        color=[.25,.68,.72] if i%2==0 or key=='single' else [1.,.53,.22]
        ax.add_collection(PolyCollection(p,facecolors=np.clip(c.mean(1)[:,None]*1.38*color,0,1),edgecolors='none',antialiased=False))
        a,b=vert[:,:2].min(0),vert[:,:2].max(0)
        x,y=(a+b)/2
        h=max((b-a)*[1.38,1])*.53
        ax.set(aspect='equal',xlim=(x-h/1.38,x+h/1.38),ylim=(y-h,y+h))
        ax.axis('off')
    fig.savefig(key+'.png',dpi=205)
    print(key,V.shape)
