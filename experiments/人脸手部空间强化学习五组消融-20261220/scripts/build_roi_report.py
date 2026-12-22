"""Package the verified crops, context previews and original judge records."""
import base64
import io
import json
import os
from pathlib import Path
import sys
from PIL import Image

out = Path(os.environ.get("GLIMMER_ROI_DIR", "/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/脸手分区独立评分对比-20261222"))
regions = [p+"_"+r for p in ("p1","p2") for r in ("face","left_hand","right_hand")]


def preview(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((960, 960), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf,format="WEBP",quality=88)
    return "data:image/webp;base64,"+base64.b64encode(buf.getvalue()).decode()


def build():
    data = []
    for f in sorted(out.glob("*/input.json")):
        d = f.parent
        meta = json.loads(f.read_text())
        w = Path(meta.pop("root"))/"judge_workspace"
        meta["group"] = d.name
        meta["images"] = {p.stem:"data:image/png;base64,"+base64.b64encode(p.read_bytes()).decode()
                          for p in d.glob("*.png")}
        meta["images"]["SRC"] = preview(w/"references/source.png")
        meta["images"]["pose"] = preview(w/"references/target_pose.png")
        for c in meta["ids"]:
            meta["images"][c] = preview(w/f"candidates/{c}/full.png")
        meta["local"] = {}
        for r in regions:
            if any((d/(c+"_"+r+".png")).exists() for c in meta["ids"]):
                meta["local"][r] = json.loads((d/(r+".json")).read_text())
        data.append(meta)
    assert len(data)==5 and sum(len(g["local"]) for g in data)==29
    return data


if __name__=="__main__":
    html = Path(__file__).with_name("roi_report.html").read_text()
    body = json.dumps(build(),ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    with (out/sys.argv[1]).open("x") as f:
        f.write(html.replace("/*DATA*/",body))
