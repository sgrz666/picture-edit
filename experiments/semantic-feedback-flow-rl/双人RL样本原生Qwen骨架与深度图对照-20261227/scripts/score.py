"""Body17 PCK as fraction of the unpadded image diagonal, fixed target denominator."""
import json, sys, hashlib
from pathlib import Path
import cv2
import numpy as np
from src.evaluation import sdpose

out = Path(sys.argv[1])
runtime = sdpose.load_scoring_runtime(device="cuda")
rows = []
for d in sorted(out.iterdir()):
    if not d.is_dir():
        continue
    case = json.loads((d/'case.json').read_text())
    m = json.loads(Path(case['files']['target']).with_name('manifest.json').read_text())
    assert m['manifest_sha256'] == case['manifest']
    targets = m['groups'][0]['target_people']
    assert len(targets) == 2 and m['evaluator']['person_order'] == 'target_left_to_right'
    w,h = case['rect'][2:]
    refs = [sdpose.coco17(t) for t in targets]
    masks = [sdpose.valid_joints(p,s,w,h) for p,s in refs]
    total = sum(int(v.sum()) for v in masks)
    paths = sorted(d.glob('*_*.png'))
    assert len(paths) == 4
    for path in paths:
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
        row = dict(case=d.name,image=path.name,people=len(persons),target=total,valid=len(errors),
                   hits02=int(np.sum(np.array(errors)<=.02)),hits05=int(np.sum(np.array(errors)<=.05)),
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(row)
        print(row,flush=True)
assert len(rows)==8
with (out/'scores.json').open('x') as f:
    json.dump(dict(pose_backend='sdpose',order='geometry134 to coco17',threshold=.30,
                   code_sha256=hashlib.sha256(Path(sdpose.__file__).read_bytes()).hexdigest(),
                   results=rows),f,indent=2,ensure_ascii=False)
