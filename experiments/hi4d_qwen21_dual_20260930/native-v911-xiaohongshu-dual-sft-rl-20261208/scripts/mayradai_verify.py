"""Validate a complete 5 x 6 inference run and export per-person and matched summaries."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import sys

CASES = {"grass":"a","table":"a","heart":"a","overlap":"b","open":"b"}
ARMS = {"plain":[0,0],"quality":[1,0],"both":[1,.6]}
PIN = "45150cf8abe5dccd324685c1e364b8a98c1dc6d8690e880abcc1468fa708b16b"
WEIGHTS = {"Q2.1_Quality_lora.safetensors":"f057cb05c9c16e6370d860e5ced8db4f920bd4b6d86435c51b3e3ec92d966dd4",
           "Q2.1_id_lora.safetensors":"e51caf407d6661bca05f9e0e606f53e2a97c14e7d01bd0ea305a877a6e85a9a7"}


def read(path):
    return json.loads(path.read_bytes())


def verify(root,prior):
    rows=[]
    for case,shard in CASES.items():
        lock=read(root/shard/"lock.json")
        old=read(prior/shard/"lock.json")
        assert all(lock[k]==old[k] for k in ("parent","seed","sampler","steps","evaluators"))
        assert (lock["parent"],lock["seed"],lock["steps"],lock["sampler"])==(PIN,42,40,"ODE")
        assert {k:v[1] for k,v in lock["files"].items()}==WEIGHTS
        assert len(set(lock["modules"]))==176 and lock["arms"]==ARMS
        for face in (1,0):
            ref=read(prior/shard/case/("repeat.json" if face else "face-off.json"))
            seen=set()
            for name,scales in ARMS.items():
                arm=f"{name}-f{face}"
                path=root/shard/case/arm
                cell=read(path.with_suffix(".json"))
                aux=read(root/"landmarks"/case/(arm+".json"))
                assert cell["sha256"]==aux["sha256"]==hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest()
                assert cell["seed"]==42 and cell["noise"]==ref["noise"] and cell["condition"]==ref["condition"]
                assert cell["scales"]==scales and cell["face"]==face and cell["arm"]==arm
                assert cell["sha256"] not in seen
                seen.add(cell["sha256"])
                if name=="plain":
                    assert not cell["calls"] and not cell["first_max_delta"]
                else:
                    assert set(cell["calls"])==set(cell["first_max_delta"])==set(lock["modules"])
                    assert min(cell["calls"].values())>=40
                    assert all(0<v<float("inf") for v in cell["first_max_delta"].values())
                d=cell["detail"]
                assert len(aux["rows"])==len(d["id_cosine"])==2
                for i,r in enumerate(aux["rows"]):
                    rows.append(dict(case=case,person=i+1,face=face,arm=name,glint=d["id_cosine"][i],
                        w600k=r["score"],nme=r["nme"],sharpness=r["sharpness"],swap=d["id_swap"],
                        collapse=d["identity_collapse"],pose=cell["rewards"]["pose"],
                        hands=cell["rewards"].get("hands"),count=cell["rewards"]["person_count"],
                        bg_l1=d.get("source_background_l1"),sha256=cell["sha256"]))
    assert len(rows)==60
    return rows


def matched(rows,face,a,b,metric):
    def values(k):
        return {(r["case"],r["person"]):r[metric] for r in rows if r["face"]==face and r["arm"]==k
                and r[metric] is not None}
    x,y=values(a),values(b)
    delta=[y[k]-x[k] for k in sorted(x.keys()&y.keys())]
    return dict(n=len(delta),n_a=len(x),n_b=len(y),mean_delta=statistics.mean(delta) if delta else None,
                median_delta=statistics.median(delta) if delta else None,increased=sum(v>0 for v in delta))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    root,prior,dest=map(Path,sys.argv[1:])
    rows=verify(root,prior)
    summary={f"face{f}-{a}-to-{b}":{m:matched(rows,f,a,b,m) for m in ("glint","w600k","nme","sharpness")}
        for f in (1,0) for a,b in (("plain","quality"),("quality","both"),("plain","both"))}
    dest.mkdir()
    with (dest/"people.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (dest/"summary.json").open("x") as stream:
        json.dump(summary,stream,allow_nan=False,indent=2)
    print("Verified 30 renders and 60 face slots")
