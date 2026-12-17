"""Audit original photographic examples and compare joint scores before and after re-pairing."""
from pathlib import Path
import json,sys
import numpy as np
R=Path(__file__).resolve().parents[2]/'实验记录'
D=Path(__file__).resolve().parent
def read(f):return json.loads((R/f).read_text(encoding='utf-8'))
def angles(x):
    return np.rad2deg(np.linalg.norm(x.reshape(-1,21,3),axis=2))[:,[0,1,3,4,15,16,17,18]]
def audit():
    s=np.load(D/'xhs_single_63d.npz');d=np.load(D/'xhs_dual_126d.npz');scores=np.load(R/'cross/scores.npz')
    result={'angle_order':['L_hip','R_hip','L_knee','R_knee','L_shoulder','R_shoulder','L_elbow','R_elbow']}
    for key in ('single','dual'):
        result[key]=[]
        for row in read(key+'_rows.json'):
            fid=row['fid']
            if key=='single':
                j,=np.flatnonzero(s['frame_ids']==fid)
                x=s['poses'][j];split='external'
                row['nll']={k:float(scores[k][...,j].mean()) for k in scores}
            else:
                (split,j),=[(u,i) for u in ('train','val','test') for i in np.flatnonzero(d[u+'_fids']==fid)]
                x=d[split][j]
            assert abs(np.linalg.norm(x)-row['pose_norm'])<1e-9
            row.update(index=int(j),split=split,angles_deg=angles(x).tolist())
            result[key].append(row)
    train=d['train'];m=train.mean(0)
    S=np.cov(train.T,bias=True);S+=.005*np.diag(S.diagonal())
    W=-np.linalg.inv(S)[:63,63:]
    def compare(a):
        # In log q_J - log q_L - log q_R, only the interaction term changes
        # after averaging over a permutation. The full all-pairs mean is exact.
        l,r=(a-m)[:,:63],(a-m)[:,63:]
        B=(l@W)@r.T
        return dict(n=len(a),matched_minus_all=float(np.trace(B)/len(a)-B.mean()))
    result['scores']={'one_per_group':compare(d['test'][read('controls/permutation.json')['indices']]),'all_test':compare(d['test'])}
    for w in (256,346,0):
        result['scores'][str(w)]=compare(np.load(R/f'dual/gen_{w}.npy'))
    return result
if __name__=='__main__':
    data=audit()
    if len(sys.argv)>1:
        with open(sys.argv[1],'x',encoding='utf8') as f:json.dump(data,f,indent=2)
    else:
        def compare(a,b):
            if isinstance(a,dict):
                assert set(a)==set(b)
                for k in a:compare(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):compare(x,y)
            elif isinstance(a,float):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
            else:assert a==b
        compare(data,read('fit_audit.json'))
    print(data['scores'])
