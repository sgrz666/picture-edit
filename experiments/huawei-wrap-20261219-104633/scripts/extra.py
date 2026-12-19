import cv2,numpy as np,json,hashlib
from pathlib import Path
from src.evaluation import sdpose as sd
rt=sd.load_scoring_runtime(device='cuda')
Path('sdpose').mkdir(exist_ok=True)
for rec in json.load(open("index.json"))['images']:
    name=rec['image_id']
    dest=Path('sdpose')/(name+'_sdpose.npz')
    if dest.exists(): continue
    assert hashlib.sha256(Path(rec['src_path']).read_bytes()).hexdigest()==rec['sha256']
    ppl=sd.score_people(cv2.imread(rec['src_path']),rt)
    data=dict(pose_backend='sdpose',order='geometry134',threshold=.30,source=rec['sha256'],code_sha=hashlib.sha256(Path(sd.__file__).read_bytes()).hexdigest())
    for i,p in enumerate(ppl):
        data[f'p{i}_kp134']=p['points']
        data[f'p{i}_score134']=p['scores']
        data[f'p{i}_box']=p['box_xyxy']
    print(name,len(ppl),flush=True)
    if len(ppl)>2:
        print([p['box_xyxy'] for p in ppl],flush=True)
        dest=dest.with_name(name+'_all.npz')
        with dest.open('xb') as fp: np.savez(fp,**data)


