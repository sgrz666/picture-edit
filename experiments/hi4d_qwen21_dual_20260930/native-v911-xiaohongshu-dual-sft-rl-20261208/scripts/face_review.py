"""Compare locked crops and raw GlintR100 scores; no detector reruns or retouching."""
from pathlib import Path
import json, hashlib, statistics, csv, sys
from PIL import Image, ImageDraw

CASES = ["grass","overlap","open","table","heart"]
EXTRA = ["repeat","face-off","face-half","hand-off","global-only"]
GAIN = dict(zip(EXTRA,[(1,1),(1,0),(1,.5),(0,1),(0,0)]))


def read(p):
    return json.loads(p.read_bytes())


def crop(image,box):
    x,y,r,b=box[:4]
    size=round(max(r-x,b-y)*1.6)
    x,y=round((x+r-size)/2),round((y+b-size)/2)
    return image.crop((x,y,x+size,y+size))


def review(old,root,complete=True):
    prior=read(old/"summary.json")
    records=[]
    for case in CASES:
        meta=read(root/"inputs"/case/"check.json")
        old_case=old/prior["cases"][case]["folder"]
        new_case=root/("a" if case in ("grass","table","heart") else "b")/case
        if complete:
            lock=read(new_case.parent/"lock.json")
            prev=read(old_case.parent/"lock.json")
            assert all(lock[k]==prev[k] for k in ("parent","sampler","steps","seed","evaluators","threshold"))
            assert read(new_case/"target.json")==read(old_case/"target.json")
        items={r["arm"]:old/r["pic"] for r in prior["records"] if r["case"]==case}
        items.update({k:new_case/(k+".png") for k in EXTRA if (new_case/(k+".json")).is_file()})
        if complete:
            assert len(items)==19
        for arm,path in items.items():
            data=read(path.with_suffix(".json"))
            assert hashlib.sha256(path.read_bytes()).hexdigest()==data["sha256"]
            assert data["noise"]==prior["cases"][case]["noise"] and data["seed"]==42
            assert data["condition"]==prior["cases"][case]["target"]["condition"]["sha256"]
            if arm in EXTRA:
                assert tuple(data["gains"])==GAIN[arm]
                for branch,gain in zip(("hand","face"),GAIN[arm]):
                    t=data["stats"].get(branch)
                    if t:
                        assert abs(t["actual"]-gain*t["raw"])<=1e-5*max(t["raw"],1)
            detail=data["detail"]
            for i,cos in enumerate(detail["id_cosine"]):
                box=meta["boxes"]["tgt_image"][i]
                tokens=meta["routing"][i]
                width=meta["token_hw"][1]
                n=sum(box[0]<=16*(k%width)+8<box[2] and box[1]<=16*(k//width)+8<box[3] for k in tokens)
                second={}
                if complete:
                    other=read(root/"landmarks"/case/(arm+".json"))
                    assert other["sha256"]==data["sha256"]
                    second=dict(w600k=other["rows"][i]["score"],sharpness=other["rows"][i]["sharpness"],
                                nme=other["rows"][i]["nme"])
                records.append(dict(case=case,person=i+1,arm=arm,cos=cos,missing=cos is None,**second,
                    cross=(detail.get("identity_cross_cosines") or [None,None])[i],
                    swap=detail["id_swap"],collapse=detail["identity_collapse"],
                    ref_cos=meta["source_to_target"][i][i],face_width=box[2]-box[0],
                    face_tokens=n,sha256=data["sha256"],image=path.relative_to(root.parent).as_posix()))
        paths={k:old_case/(k+".png") for k in ("src_image","tgt_image")}
        paths.update(items)
        order=list(paths)
        if complete:
            order=["src_image","tgt_image","base","full","repeat","face-off","face-half","hand-off","global-only"]
        else:
            order=["src_image","tgt_image","base","local","full","body-1","poselink-1","interaction-1","weak-body"]
        sheet=Image.new("RGB",(len(order)*142,350),"white")
        draw=ImageDraw.Draw(sheet)
        for col,k in enumerate(order):
            with Image.open(paths[k]) as im:
                for i,box in enumerate(meta["boxes"]["src_image" if k=="src_image" else "tgt_image"]):
                    face=crop(im,box).resize((140,140),Image.Resampling.BICUBIC)
                    sheet.paste(face,(142*col,175*i+18))
                    draw.text((142*col+3,175*i),k,fill="black")
                    val=next((r["cos"] for r in records if r["case"]==case and r["person"]==i+1 and r["arm"]==k),None)
                    if val is not None:
                        draw.text((142*col+3,175*i+159),f"{val:.3f}",fill="black")
        sheet.save(root/(case+("-paired.png" if complete else "-old.png")))
    return records


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    old,root=map(Path,sys.argv[1:3])
    complete=len(sys.argv)==3
    rows=review(old,root,complete)
    if complete:
        assert len(rows)==190
        with (root/"people.csv").open("x",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        with (root/"people.json").open("x",encoding="utf8") as f:
            json.dump(rows,f,allow_nan=False,indent=2)
    for arm in dict.fromkeys(r["arm"] for r in rows):
        valid=[r["cos"] for r in rows if r["arm"]==arm and not r["missing"]]
        print(arm,len(valid),round(statistics.mean(valid),4))
