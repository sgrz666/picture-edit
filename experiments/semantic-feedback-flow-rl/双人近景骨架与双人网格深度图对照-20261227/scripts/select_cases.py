import json
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
rl = root.parent/'group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z'
geo = Path('/data/shangguanrz/datasets/xiaohognshu(two-rl)/geometry')
audit = json.loads((rl.parent/'two-image-q4-20261219T032337Z/audit.json').read_text())['rows']
pool = []
for d in (rl/'conditions').iterdir():
    if not (d/'manifest.json').is_file():
        continue
    m = json.loads((d/'manifest.json').read_text())
    if d.name not in audit or m['pose_backend']!='sdpose':
        continue
    g=m['groups'][0]
    pair=m['provenance']['pair']
    f=pair['target_frame_id']
    rec=geo/f'records/{f}.json'
    if not rec.exists() or not (geo/f'sdpose_opt_pen/{f}_opt.npz').exists():
        continue
    r=json.loads(rec.read_text())
    if not r.get('fg_pixels') or min(r['owner_p0_pixels'],r['owner_p1_pixels'])==0:
        continue
    if m['canvas']['target']['valid_rect']!=m['canvas']['source']['valid_rect']:
        continue
    boxes=[p['box_xyxy'] for p in g['target_people']]
    gap=abs(sum(boxes[0][::2])-sum(boxes[1][::2]))/2/r['width']
    pool.append((r['fg_frac']/(1+gap),d.name,r['fg_frac'],gap,r['width'],r['height']))
pool.sort(reverse=True)
print(len(pool),pool[:5])
(root/'data/pool.json').write_text(json.dumps(pool,indent=2))
im=Image.new('RGB',(6*172,5*236),'white')
draw=ImageDraw.Draw(im)
for i,(_,name,frac,gap,w,h) in enumerate(pool[:30]):
    x=i%6*172
    y=i//6*236
    a=Image.open(rl/'conditions'/name/'target.png')
    a.thumbnail((170,206))
    im.paste(a,(x,y))
    draw.text((x,y+208),f'{i}  {name.split("_")[-2]}  {frac:.2f}  {w}x{h}',fill='black')
im.save(root/'data/selection.jpg',quality=90)
