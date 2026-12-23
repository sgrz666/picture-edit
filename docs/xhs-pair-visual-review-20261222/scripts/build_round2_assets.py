#!/usr/bin/env python3
"""Build round-2 full-resolution A|B verification sheets for candidate pairs."""
import json, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PAIRS = json.load(open("/tmp/round2_pairs.json", encoding="utf-8"))
OUT = Path("/data/shangguanrz/xhs_review_round2")
(OUT / "sheets").mkdir(parents=True, exist_ok=True)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def font(sz):
    try: return ImageFont.truetype(FONT, sz, index=2)
    except Exception:
        try: return ImageFont.truetype(FONT, sz)
        except Exception: return ImageFont.load_default()
f, ft = font(14), font(17)
H = 560   # per-side height, much larger than round1's 260
PAD, GAP, LABEL = 10, 10, 24
# one pair per sheet: A left, B right, plus header with r1 flags
index = []
for i, p in enumerate(PAIRS):
    try:
        ia = Image.open(p["a"]).convert("RGB")
        ib = Image.open(p["b"]).convert("RGB")
        wa = max(1, int(ia.size[0] * H / ia.size[1]))
        wb = max(1, int(ib.size[0] * H / ib.size[1]))
        ia = ia.resize((wa, H), Image.LANCZOS)
        ib = ib.resize((wb, H), Image.LANCZOS)
    except Exception as e:
        print("READ FAIL", p["sid"], e)
        continue
    W = PAD * 2 + wa + wb + GAP
    HH = PAD + 40 + H + LABEL
    sheet = Image.new("RGB", (W, HH), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    header = f'{p["batch"]}/{p["set"]}  {p["pair_id"]}  r1={p["r1_verdict"]}  A:{p["note_a"][:8]}/f{p["frame_a"]}  B:{p["note_b"][:8]}/f{p["frame_b"]}'
    d.text((PAD, 6), header, fill=(15,15,15), font=ft)
    xa, xb = PAD, PAD + wa + GAP
    y = PAD + 34
    sheet.paste(ia, (xa, y)); sheet.paste(ib, (xb, y))
    d.rectangle([xa,y,xa+wa-1,y+H-1], outline=(190,190,190))
    d.rectangle([xb,y,xb+wb-1,y+H-1], outline=(190,190,190))
    d.text((xa+3,y+3), "A", fill=(255,255,0), font=f)
    d.text((xb+3,y+3), "B", fill=(255,255,0), font=f)
    r1r = " | ".join(f'{fl[0].split("|")[-1]}:{fl[1]}:{fl[2][:60]}' for fl in p["r1_flags"])
    d.text((PAD, y+H+3), r1r[:180], fill=(90,20,20), font=f)
    name = f"r2_{i:04d}_{p['pair_id']}.jpg"
    sheet.save(OUT/"sheets"/name, quality=90, optimize=True)
    index.append({"sheet":name,"sid":p["sid"],"pair_id":p["pair_id"],
                  "batch":p["batch"],"set":p["set"],"r1_verdict":p["r1_verdict"],
                  "r1_flags":p["r1_flags"],"note_a":p["note_a"],"note_b":p["note_b"],
                  "frame_a":p["frame_a"],"frame_b":p["frame_b"],
                  "a":p["a"],"b":p["b"]})
(OUT/"index.json").write_text(json.dumps(index,ensure_ascii=False,indent=1),encoding="utf-8")
print("sheets",len(index))
