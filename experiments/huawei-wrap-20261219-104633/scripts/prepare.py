from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import json,hashlib
root=Path('/data/shangguanrz/datasets/华为给的数据')
items=[]
im=Image.new('RGB',(1050,710),'white')
for i,p in enumerate(sorted(root.glob('*/*')),1):
    if p.suffix.lower() not in ['.jpg','.jpeg','.png']: continue
    name=f'h{i:02}'
    rgb=ImageOps.exif_transpose(Image.open(p)).convert('RGB')
    dest=Path('input')/(name+'.png')
    dest.parent.mkdir(exist_ok=True)
    with dest.open('xb') as fp: rgb.save(fp,format='PNG')
    items.append(dict(image_id=name,src_path=str(dest.resolve()),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),source_sha=hashlib.sha256(p.read_bytes()).hexdigest(),width=rgb.width,height=rgb.height,subset='huawei'))
    rgb.thumbnail((206,210))
    x,y=(i-1)%5*210,(i-1)//5*236
    im.paste(rgb,(x,y))
    ImageDraw.Draw(im).text((x,y+211),name,fill='black')
assert len(items)==14
im.save('samples.jpg',quality=85)
json.dump(dict(images=items),open('index.json','x'),indent=2)
