"""Build the offline report for the 1345 Codex replay from the archived Gemini workspace."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from PIL import Image

archive, result, output = map(Path, sys.argv[1:])
images = {}
with tarfile.open(archive) as tar:
    def read(name):
        return tar.extractfile(name).read()

    gemini = json.loads(read("judge_results/response_raw.json"))
    glimmer = json.loads(result.read_bytes())
    manifest = json.loads(read("judge_workspace/manifest.json"))
    assert gemini["group_id"] == glimmer["group_id"] == manifest["group_id"] == "author3_video_rl_vpair_1345_6a4b906b"
    for name, sha in manifest["file_sha256"].items():
        data = read("judge_workspace/" + name)
        assert hashlib.sha256(data).hexdigest() == sha
        if name.endswith(".png"):
            images[name] = data
    assert len(images) == 20
    for board in manifest["roi_boards"].values():
        for cell in board:
            col = cell["column"]
            src = "references/source.png" if col == "SRC" else f"candidates/{col}/full.png"
            crop = Image.open(io.BytesIO(images[src])).convert("RGB").crop(cell["crop_xyxy"])
            assert hashlib.sha256(crop.tobytes()).hexdigest() == cell["crop_sha256"]
            buf = io.BytesIO()
            crop.save(buf, "PNG")
            images[col + "_" + cell["region_id"].replace(":", "_")] = buf.getvalue()
assert len(images) == 70
images = {k: "data:image/png;base64," + base64.b64encode(v).decode() for k,v in images.items()}
data = json.dumps([gemini,glimmer,images], ensure_ascii=False, separators=(",",":")).replace("<","\\u003c")
html = Path(__file__).with_name("codex_group.html").read_text(encoding="utf8")
with output.open("x", encoding="utf8") as f:
    f.write(html.replace("/*DATA*/", data))
