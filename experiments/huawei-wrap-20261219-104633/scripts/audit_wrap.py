"""Independent edge vs triangle tests in camera coordinates, distances in metres."""
from scipy.spatial import cKDTree
import numpy as np
import json,sys
from pathlib import Path

def count(a,b):
    center=b.mean(1)
    rad=np.linalg.norm(b-center[:,None],axis=-1).max()
    tree=cKDTree(center)
    total=0
    for batch in np.array_split(a,32):
        mid=batch.mean(1)
        hits=tree.query_ball_point(mid,np.linalg.norm(batch-mid[:,None],axis=-1).max(1)+rad)
        if not any(hits):
            continue
        ii=np.repeat(np.arange(len(batch)),list(map(len,hits)))
        jj=np.concatenate(hits).astype(int)
        x,y=batch[ii],b[jj]
        ok=((x.min(1)<=y.max(1))&(y.min(1)<=x.max(1))).all(1)
        x,y=x[ok],y[ok]
        cross=np.zeros(len(x),bool)
        dot=lambda l,r: (l*r).sum(-1)
        for s,t in ((x,y),(y,x)):
            e1,e2=t[:,1]-t[:,0],t[:,2]-t[:,0]
            for k in range(3):
                d=s[:,k-1]-s[:,k]
                h=np.cross(d,e2)
                det=dot(e1,h)
                delta=s[:,k]-t[:,0]
                q=np.cross(delta,e1)
                inv=np.divide(1.,det,where=abs(det)>1e-15,out=np.zeros_like(det))
                u,v,r=dot(delta,h)*inv,dot(d,q)*inv,dot(e2,q)*inv
                cross|=(r>0)&(r<1)&(u>=0)&(v>=0)&(u+v<=1)
        total+=int(cross.sum())
    return total
