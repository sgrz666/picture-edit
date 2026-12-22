"""Package the two offline reports into a single 32-hand contact sheet."""
import json
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / "report"


def embedded(name, marker):
    text = (folder / name).read_text(encoding="utf8")
    return json.JSONDecoder().raw_decode(text.split(marker, 1)[1])[0]


rows = embedded("Glimmer逐手盲评与伸指核对.html", "const rows=")
_, _, images = embedded("Gemini与Codex-Glimmer同组盲评.html", "const [gem,gle,imgs]=")
assert len({r["id"] for r in rows}) == len(rows) == 32
assert all(images[r["id"]] == r["img"] for r in rows)
full = {i: images[f"candidates/{i}/full.png"] for i in sorted({r["id"][:3] for r in rows})}
assert len(full) == 8
body = json.dumps([rows, full], ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
template = Path(__file__).with_name("hand_sheet.html").read_text(encoding="utf8")
with (folder / "32只手逐图对照.html").open("x", encoding="utf8") as f:
    f.write(template.replace("/*DATA*/", body))
