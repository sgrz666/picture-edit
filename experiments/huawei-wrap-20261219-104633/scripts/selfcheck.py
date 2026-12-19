from audit_wrap import count, np, Path, json
import sys
from scipy import sparse
path=Path('/data/shangguanrz/nihaochen/pose_1114/models/SMPLX_NEUTRAL_smplestx.npz')
skin=np.load(path)['weights'].argmax(1)
def audit(z):
    v=z['vertices'].astype(float)
    faces=z['faces']
    lab=skin[faces]
    body=np.isin(lab,[0,3,6,9,12,13,14,15,22,23,24]).all(1)
    l=np.isin(lab,[18,20,*range(25,40)]).all(1)
    r=np.isin(lab,[19,21,*range(40,55)]).all(1)
    return [[count(a[faces[l|r]],a[faces[body]]),count(a[faces[l]],a[faces[r]])] for a in v]
for folder in sys.argv[1:]:
    p=Path(folder)
    data={f.stem:audit(np.load(f)) for f in sorted(p.glob('h*.npz'))}
    print(folder,data,flush=True)
    with open(p/'self.json','x') as fp: json.dump(data,fp)
