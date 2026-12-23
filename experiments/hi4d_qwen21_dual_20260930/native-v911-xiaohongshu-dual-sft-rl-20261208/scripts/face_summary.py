"""Summarize only matched faces. Keep missing Glint observations explicit."""
from pathlib import Path
import statistics as stats
import json
import sys
from face_review import CASES, read


def summarize(rows,arms):
    report={}
    for arm in arms:
        subset=[r for r in rows if r["arm"]==arm]
        assert len(subset)==10
        report[arm]={"miss":sum(r["cos"] is None for r in subset)}
        for k in ("cos","w600k","nme","sharpness"):
            values=[r[k] for r in subset if r[k] is not None]
            report[arm][k]=stats.mean(values) if values else None
        if arm=="repeat":
            continue
        for k in ("cos","w600k","nme"):
            delta=[]
            for r in subset:
                orig,=[v for v in rows if v["case"]==r["case"] and v["person"]==r["person"] and v["arm"]=="repeat"]
                if orig[k] is not None and r[k] is not None:
                    delta.append(r[k]-orig[k])
            report[arm][k+"_paired"]=dict(n=len(delta),mean=stats.mean(delta),
                median=stats.median(delta),increased=sum(d>0 for d in delta))
    return report


if __name__=="__main__":
    root=Path(sys.argv[1])
    rows=read(root/"people.json")
    report={"seed42":summarize(rows,["base","full","repeat","face-half","face-off","hand-off","global-only"])}
    second=[]
    for case in CASES:
        for arm in ("repeat","face-off"):
            a=read(root/"confirm"/case/(arm+".json"))
            b=read(root/"landmarks"/case/(arm+"43.json"))
            assert a["sha256"]==b["sha256"]
            for i,cos in enumerate(a["detail"]["id_cosine"]):
                extra=b["rows"][i]
                second.append(dict(case=case,arm=arm,person=i+1,cos=cos,w600k=extra["score"],
                    nme=extra["nme"],sharpness=extra["sharpness"]))
    report["seed43"]=summarize(second,["repeat","face-off"])
    report["seed43_people"]=second
    points=[s for c in CASES for s in read(root/"confirm"/c/"repeat.json")["face_stats"]]
    key_rms = "delta_rms" if "delta_rms" in points[0] else "rms_ratio"
    label = "face_delta_rms" if key_rms == "delta_rms" else "face_rms_ratios"
    report[label]=[s[key_rms] for s in points]
    report["reference_cosine"]=stats.mean(r["ref_cos"] for r in rows if r["arm"]=="repeat")
    report["source_vae_cosine"]=stats.mean(x for c in CASES for x in read(root/"vae-check"/(c+".json"))["source"]["cos"])
    with (root/"summary.json").open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
    for key in ("seed42","seed43"):
        for k,r in report[key].items():
            print(key,k,*(round(r[m],4) for m in ("cos","w600k","nme","sharpness")),r["miss"])
        print(report[key]["face-off"])
    print(label,min(report[label]),max(report[label]))
