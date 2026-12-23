"""Verify and summarize a local copy of the paired Global sweep."""
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BRANCHES = ("body", "poselink", "interaction")
ARMS = ["base","local","full"] + [f"{k}-{g}" for k in BRANCHES for g in ("0.25","0.5","1")]
EXTRA = {"without-body":[0,1,1],"weak-body":[.25,1,1]}


def read(path):
    return json.loads(path.read_bytes())


def pixels(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"),dtype=np.float32)


def review(root, locations):
    cases, records = {}, []
    extra_root = root / "c"
    extra_lock = read(extra_root / "lock.json")
    assert extra_lock["arms"] == EXTRA
    for folder in locations:
        lock = read(folder/"lock.json")
        for k in ("parent","seed","steps","sampler","evaluators","threshold","slots"):
            assert extra_lock[k] == lock[k]
        assert lock["parent"] == "45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b"
        assert lock["steps"]==40 and lock["seed"]==42 and lock["sampler"]=="ODE"
        combined = set(lock["arms"]) == set(ARMS + list(EXTRA))
        assert (combined or set(lock["arms"]) == set(ARMS)) and lock["pose_backend"]=="sdpose"
        for case in lock["cases"]:
            src = folder / case
            if not (src / "interaction-0.25.json").exists():
                continue
            assert case not in cases
            info = read(src/"target.json")
            assert info["hand"]==.25 and info["face"]==1
            base,local = [pixels(src/(k+".png")) for k in ("base","local")]
            noise = set()
            if not combined:
                assert info == read(extra_root/case/"target.json")
            for arm in ARMS + list(EXTRA):
                cell_dir = extra_root/case if arm in EXTRA and not combined else src
                cell = read(cell_dir/(arm+".json"))
                pic = cell_dir/(arm+".png")
                assert hashlib.sha256(pic.read_bytes()).hexdigest()==cell["sha256"]
                assert cell["seed"]==42 and cell["condition"]==info["condition"]["sha256"]
                gains = cell["gains"]
                assert gains=={**lock["arms"],**EXTRA}[arm] and arm==cell["arm"]
                noise.add(cell["noise"])
                img = pixels(pic)
                assert img.shape == base.shape == local.shape
                r,detail = cell["rewards"],cell["detail"]
                appearance = read(root/"appearance"/case/(arm+".json"))
                assert appearance["sha256"]==cell["sha256"]
                row = dict(case=case,arm=arm,pic=pic.relative_to(root).as_posix(),pose=r["pose"],identity=r.get("identity"),hands=r.get("hands"),
                           appearance=appearance["score"],pose_repeat_delta=appearance["pose_delta"],
                           gesture=detail.get("hands_gesture"),count=r["person_count"],binding=r.get("binding"),
                           bg_l1=detail.get("source_background_l1"),base_mae=float(abs(img-base).mean()),
                           local_mae=float(abs(img-local).mean()),sha256=cell["sha256"])
                for j,branch in enumerate(BRANCHES):
                    stat = cell["stats"].get(branch,{})
                    if gains is not None and stat:
                        assert math.isclose(stat["raw"]*gains[j],stat["actual"],abs_tol=1e-6,rel_tol=1e-5)
                    row[branch+"_rms_ratio"] = stat.get("ratio")
                    row[branch+"_delta_rms"] = stat.get("actual")
                    row[branch+"_writes"] = stat.get("writes",0)
                records.append(row)
            assert len(noise)==1
            cases[case]=dict(folder=src.relative_to(root).as_posix(),target=info,noise=noise.pop())
    assert records
    assert len(cases)==5 and len(records)==70
    fields = ("bg_l1","pose","hands","gesture","identity","binding","count","base_mae","local_mae","appearance")
    means = {}
    for arm in ARMS + list(EXTRA):
        selected = [r for r in records if r["arm"]==arm]
        means[arm]={}
        for k in fields:
            values=[r[k] for r in selected if r[k] is not None]
            means[arm][k] = statistics.mean(values) if values else None
            means[arm][k+"_n"] = len(values)
    return dict(cases=cases,records=records,means=means)


if __name__=="__main__":
    if not __debug__:
        raise ValueError("Review requires assertions")
    root=Path(sys.argv[1])
    result=review(root,[root/d for d in sys.argv[2:]])
    print(list(result["cases"]),len(result["records"]))
    for k,v in result["means"].items():
        print(k,*(round(v[key],4) if v[key]!=None else "-" for key in ("bg_l1","pose","hands","identity","base_mae","local_mae")))
    with (root/"summary.json").open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    with (root/"results.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=result["records"][0])
        w.writeheader()
        w.writerows(result["records"])
