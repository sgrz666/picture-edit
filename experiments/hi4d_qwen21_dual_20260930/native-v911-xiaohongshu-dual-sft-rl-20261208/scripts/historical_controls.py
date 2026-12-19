"""Read-only paired summaries. Pixel difference is not a quality score."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

root = Path("/data/shangguanrz/pic-edit-experiments/推理消融")
base = root / "整体消融/results/u65"
arms = ("A0", "A1", "A2", "A3", "A4", "A5", "A9")
diffs = []
for path in sorted((base / "A0").glob("*/image.png")):
    images, refs = {}, []
    for arm in arms:
        folder = base / arm / path.parent.name
        req = json.loads((folder/"request.json").read_bytes())
        refs.append({k:req[k] for k in ("checkpoint_sha256","qwen_base_sha256","pair","seed","steps")})
        images[arm] = np.array(Image.open(folder/"image.png").convert("RGB"), dtype=np.float32)
    assert all(ref == refs[0] for ref in refs)
    assert refs[0]["checkpoint_sha256"] == "8b9934db18c5cae395485ef259ced915a84d32fde89b5012a78b2649dfe3602e"
    diffs.append({arm:float(np.abs(img-images["A0"]).mean()) for arm,img in images.items()})
assert len(diffs)==30
report = dict(u65=dict(n=len(diffs), identical=sum(x["A1"]==0 for x in diffs),
             rgb_mae={k:np.mean([x[k] for x in diffs]) for k in arms},
             increasing=sum(x["A2"]<x["A3"]<x["A4"] for x in diffs)))
csv_file = root / "adapter推理消融/正式第一阶段/report/第一阶段/逐样本.csv"
with csv_file.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
assert len(rows)==180 and all(x["status"]=="ok" for x in rows)
for group in ("双人","双人近手压力样本"):
    part = [x for x in rows if x["stratum"]==group]
    table = {(x["pair"],x["arm"].split("-")[0]):x for x in part}
    ids = sorted({x["pair"] for x in part})
    stats = {}
    for k in ("hand_gesture","pose_oks","masked_background_lpips","face_identity_score_with_misses","person_appearance"):
        dif = [float(table[i,"e5"][k])-float(table[i,"e1"][k]) for i in ids if table[i,"e5"][k] and table[i,"e1"][k]]
        stats[k] = dict(n=len(dif), mean=np.mean(dif), median=np.median(dif), positive=sum(x>0 for x in dif))
    report[group]=stats
print(json.dumps(report,ensure_ascii=False,indent=2))
