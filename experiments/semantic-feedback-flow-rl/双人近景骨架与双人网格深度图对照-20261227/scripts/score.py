"""Body17 PCK as fraction of the unpadded image diagonal, fixed target denominator."""
import json, sys, hashlib
from pathlib import Path
import time, shutil
import cv2
from PIL import Image
import numpy as np
from src.evaluation import sdpose

out = Path(sys.argv[1])
root=Path(__file__).resolve().parents[1]
prev=root.parent/'双人RL样本原生Qwen骨架与深度图对照-20261227/output/paired'
prior=json.loads((prev/'scores.json').read_text())
assert hashlib.sha256(Path(sdpose.__file__).read_bytes()).hexdigest()==prior['code_sha256']
runtime = sdpose.load_scoring_runtime(device="cuda")
rows = []
for seed in [20261214,20261215]:
  for key in json.loads((root/'data/plan.json').read_text()):
    d=out/key
    d.mkdir(exist_ok=True)
    case=json.loads((root/'data'/key/'case.json').read_text())
    m = json.loads(Path(case['files']['target']).with_name('manifest.json').read_text())
    assert m['manifest_sha256'] == case['manifest']
    targets = m['groups'][0]['target_people']
    assert len(targets) == 2 and m['evaluator']['person_order'] == 'target_left_to_right'
    w,h = case['rect'][2:]
    refs = [sdpose.coco17(t) for t in targets]
    masks = [sdpose.valid_joints(p,s,w,h) for p,s in refs]
    total = sum(int(v.sum()) for v in masks)
    cond=Path(case['files']['target']).parent
    bg=m['background']
    assert bg['status']=='aligned' and bg['mapping']=='identity'
    support=cond/bg['support']['path']
    assert hashlib.sha256(support.read_bytes()).hexdigest()==bg['support']['sha256']
    mask=np.load(support)[:h,:w]
    assert mask.sum()==bg['support_pixels'] and mask.any()
    source=cv2.imread(str(cond/'source.png'))[:h,:w]
    arms=['1_骨架','2_网格深度']
    if case['reuse']:
        arms.append('3_全景深度')
    for arm in arms:
        path=d/f'{arm}_{seed}.png'
        if case['reuse'] and arm!='2_网格深度':
            old=prev/key/path.name.replace('3_全景深度','2_深度')
            record,=[r for r in prior['results'] if r['case']==key and r['image']==old.name]
            assert hashlib.sha256(old.read_bytes()).hexdigest()==record['sha256']
            if not path.exists():
                shutil.copyfile(old,path)
        else:
            for _ in range(600):
                if path.exists():
                    time.sleep(1)
                    break
                time.sleep(2)
        with Image.open(path) as im:
            assert im.format=='PNG' and im.size==(w,h) and im.mode=='RGB'
            im.verify()
        img = cv2.imread(str(path))
        assert img.shape[:2] == (h,w)
        persons = sdpose.score_people(img,runtime)
        top = sorted(persons[:2],key=lambda t: t['box_xyxy'][0]+t['box_xyxy'][2])
        errors = []
        for i,person in enumerate(top):
            p,s = sdpose.coco17(person)
            index = i if len(top)==2 else int(np.argmin([abs(np.mean(t['box_xyxy'][::2])-np.mean(person['box_xyxy'][::2])) for t in targets]))
            valid = masks[index] & sdpose.valid_joints(p,s,w,h)
            errors.extend(np.linalg.norm(p[valid]-refs[index][0][valid],axis=1)/np.hypot(w,h))
        row = dict(case=d.name,image=path.name,people=len(persons),bg_pixels=int(mask.sum()),
                   bg_mae=round(float(cv2.absdiff(img,source)[mask].mean()),3),target=total,valid=len(errors),
                   hits02=int(np.sum(np.array(errors)<=.02)),hits05=int(np.sum(np.array(errors)<=.05)),
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(row)
        print(row,flush=True)
assert len(rows)==24 and len(set(r["sha256"] for r in rows))==24
with (out/'scores.json').open('x') as f:
    json.dump(dict(pose_backend='sdpose',order='geometry134 to coco17',threshold=.30,
                   code_sha256=hashlib.sha256(Path(sdpose.__file__).read_bytes()).hexdigest(),
                   results=rows),f,indent=2,ensure_ascii=False)
