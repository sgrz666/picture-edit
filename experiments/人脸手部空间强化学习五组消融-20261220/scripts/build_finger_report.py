"""Join one-hand Codex outputs with the archived 1345 comparison, without re-scoring."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from PIL import Image

ref = {"C08_p1_left_hand":3,"C03_p1_right_hand":3,"C05_p1_right_hand":3,"C08_p1_right_hand":3,"C03_p2_right_hand":3,"C07_p2_right_hand":3,"C01_p1_left_hand":2,"C03_p1_left_hand":2,"C01_p1_right_hand":2,"C06_p1_right_hand":2,"C08_p2_left_hand":2,"C08_p2_right_hand":2}
previous, archive, output = map(Path,sys.argv[1:])
gem,old,images=json.JSONDecoder().raw_decode(
    previous.read_text(encoding="utf8").split("const [gem,gle,imgs]=",1)[1])[0]


def extract(model):
    return {c["candidate_id"]+"_"+r["region_id"].replace(":","_"):r
            for c in model["candidates"] for r in c["regions"] if r["body_part"].endswith("hand")}


a,b=extract(gem),extract(old)
rows=[]
with tarfile.open(archive) as t:
    idx=json.load(t.extractfile("index.json"))
    assert set(idx)==set(a)==set(b) and len(idx)==32
    for name in sorted(idx,key=lambda k:(-ref.get(k,0),k)):
        v=json.load(t.extractfile(name+".txt"))
        im=Image.open(io.BytesIO(base64.b64decode(images[name].split(",")[1])))
        assert hashlib.sha256(im.tobytes()).hexdigest()==idx[name]["sha"]
        assert name not in ref or b[name]["gesture_mismatch"] is False
        rows.append(dict(id=name,ref=ref.get(name),gem=a[name],prev=b[name],now=v,
                         size=im.width,img=images[name]))
html=Path(__file__).with_name("finger_report.html").read_text(encoding="utf8")
with output.open("x",encoding="utf8") as f:
    f.write(html.replace("/*DATA*/",json.dumps(rows,ensure_ascii=False).replace("<","\\u003c")))
