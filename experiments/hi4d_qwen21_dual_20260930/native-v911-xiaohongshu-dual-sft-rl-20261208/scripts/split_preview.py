"""Review original source, target and cached SDPose guides before selecting examples."""
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import json, sys, hashlib

def checked(ref):
    path = Path(ref["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
        raise ValueError(path)
    return path

def main(out):
    out.mkdir()
    cases = [("train",1)] + [("validation",i) for i in (1,2,22,0,4,7,8,10,16,17,20)]
    panel = Image.new("RGB",(3*156*2,6*232),"white")
    pen = ImageDraw.Draw(panel)
    for n,(source,i) in enumerate(cases):
        rec=json.loads(Path(f"../rl-direct-v1/data/{source}.jsonl").read_text().splitlines()[i])
        spec=json.loads(checked(rec["qwen_condition"]).read_text())
        target=json.loads(checked(rec["v4_manifest"]).read_text().splitlines()[0])["target_rgb"]
        assert spec["target_pose_backend"]=="sdpose"
        x,y=n%2*468,n//2*232
        pen.text((x+4,y+1),f"{source} {i}   {rec['pair_id']}",fill="black")
        for j,ref in enumerate([spec["images"][0]["file"],target,spec["images"][1]["file"]]):
            with Image.open(checked(ref)) as image:
                panel.paste(ImageOps.contain(image.convert("RGB"),(155,210)),(x+156*j,y+18))
    panel.save(out/"preview.jpg",quality=90)

if __name__=="__main__":
    main(Path(sys.argv[1]))
