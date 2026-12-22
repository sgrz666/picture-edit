"""Rebuild the 1345 offline comparison from archived answers. No requests to judges."""
import json
from pathlib import Path
import sys
import tarfile

folder = Path(__file__).resolve().parents[1] / "report"
archive, raw_api, output = map(Path,sys.argv[1:])


def data(name,marker):
    s=(folder/name).read_text(encoding="utf8")
    return json.JSONDecoder().raw_decode(s.split(marker,1)[1])[0]


gem,group,images=data("Gemini与Codex-Glimmer同组盲评.html","const [gem,gle,imgs]=")
api=json.loads(json.loads(raw_api.read_bytes())["choices"][0]["message"]["content"])
assert gem["group_id"]==group["group_id"]==api["group_id"]
hands={r["id"]:dict(ref=r["ref"]) for r in data("Glimmer逐手盲评与伸指核对.html","const rows=")}
faces={}
for name,model in [("gem",gem),("api",api),("group",group)]:
    for c in model["candidates"]:
        for r in c["regions"]:
            key=c["candidate_id"]+"_"+r["region_id"].replace(":","_")
            if r["body_part"]=="face":
                attrs=r["attributes"]
                faces.setdefault(key,{})[name]=dict(score=r["score"],evidence=r["evidence"],
                    attrs=attrs,**{k:v["score"] if v else None for k,v in attrs.items()})
            elif key in hands and name!="api":
                hands[key][name]=r

with tarfile.open(archive) as tar:
    jobs=json.load(tar.extractfile("jobs.json"))
    assert len(jobs)==60
    for i,(mode,keys,scale,prompt) in enumerate(jobs):
        raw=tar.extractfile(f"{i:02}.txt").read().decode().strip()
        result=json.loads(raw.removeprefix("```json").removesuffix("```").strip())
        if mode=="face":
            assert keys[0]=="SRC"+keys[1][3:]
            faces[keys[1]]["single"]=result
        else:
            assert [x["index"] for x in result]==list(range(1,len(keys)+1)), i
            for k,x in zip(keys,result):
                hands[k][mode]=x
assert len(faces)==16 and len(hands)==32
for k,v in faces.items():
    for mode in ("gem","api","group","single"):
        for attr in ("score","identity","structure","detail"):
            assert v[mode][attr] in (0,1,2,3,4,None), (k,mode,attr)
for k,v in hands.items():
    for mode in ("one","eight","hint","native"):
        assert v[mode]["count"] in (None,0,1,2,3,4,5,6) and "score" in v[mode]
pictures={k:images[k] for k in [*faces,*hands,"SRC_p1_face","SRC_p2_face"]}
payload=json.dumps([faces,hands,pictures],ensure_ascii=False).replace("<","\\u003c")
html=Path(__file__).with_name("focus_report.html").read_text(encoding="utf8")
with output.open("x",encoding="utf8") as f:
    f.write(html.replace("/*DATA*/",payload))
