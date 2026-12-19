"""Show the observed occlusion and both arm routes with a common camera."""
from PIL import Image, ImageDraw, ImageFont, ImageOps
import sys,json
from pathlib import Path
import numpy as np
from audit_wrap import audit

root=Path('output')
new=root/sys.argv[1]
tag=sys.argv[2]
dest=Path('report')/sys.argv[3]
dest.mkdir(exist_ok=False)
bg='#eff3f5'
ink='#152e40'
blue='#116593'
rust='#a7471d'
def font(s,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',s)
def label(x,y,txt,size=25,col=ink,bold=False):
    dr.text((x,y),txt,font=font(size,bold),fill=col)
def read(path):
    return json.loads(path.read_text())
def tile(path,crop,size,pos):
    im=Image.open(path).convert('RGB')
    if crop:
        im=im.crop(crop)
    canvas.paste(ImageOps.fit(im,size),pos)

canvas=Image.new('RGB',(1536,1430),bg)
dr=ImageDraw.Draw(canvas)
label(40,26,'环抱路径复核',44,ink,True)
label(40,99,'蓝色为男生，橙色为女生。下排沿相机坐标向下看，图底朝向相机。',25)
columns=[('原图',root/'run01','original'),('上一轮 B',root/'run01','B5'),('按环抱路径重拟合',new,tag)]
z=np.load(new/f'{tag}.npz')
skin=z['skin']
checks={}
for i,(name,path,key) in enumerate(columns):
    x=40+i*492
    label(x,160,name,28,blue,True)
    tile(path/('original.png' if i==0 else key+'_front.png'),(68,126,1040,1374),(469,602),(x,213))
    if not i:
        label(x,851,'腰部与双手',27,ink,True)
        tile(path/'original.png',(306,942,1046,1400),(469,290),(x,911))
        label(x,1232,'左臂从女生背后绕到腰侧。',25)
        label(x,1280,'右前臂在前，双手在画面右侧相接。',23)
        continue
    m=read(root/'waist1017'/'before.json' if i==1 else path/f'{key}.json')
    data=np.load(path/(key+'.npz'))
    res=audit(data,skin)
    checks[key]=res
    label(x,851,'俯视投影 · 不同高度叠加',25,ink,True)
    dr.rectangle((x,911,x+468,1201),fill='white')
    def proj(pt):
        return (x+int((pt[0]+321)*.651),int(1171-(pt[2]-763)*.56))
    # Trunk and right arm point clouds are shown at elbow to waist height.
    for region,c in [(np.isin(skin,[0,3,6,9]),'#f1b17f'),(np.isin(skin,[17,19]),'#b8502b')]:
        for pt in data['vertices'][1,region]*1000:
            if 166<pt[1]<412:
                X,Y=proj(pt)
                dr.ellipse((X-2,Y-2,X+2,Y+2),fill=c)
    for pt in data['vertices'][0,np.isin(skin,[16,17,18,19,20,21])|(skin>=25)]*1000:
        X,Y=proj(pt)
        if x<X<x+466 and 914<Y<1198:
            dr.ellipse((X-1,Y-1,X+1,Y+1),fill='#94c8df')
    pts=list(map(proj,m['arm_xyz']))
    for chain in [pts[:3],pts[3:]]:
        dr.line(chain,fill=blue,width=6)
        for X,Y in chain:
            dr.ellipse((X-6,Y-6,X+6,Y+6),fill=blue)
    X,Y=pts[1]
    label(X-40,Y-39,'左肘',21,blue,True)
    label(x,1232,f"跨人物相交   {res['person_pairs']} 对三角面",24,rust if res['person_pairs'] else blue,True)
    label(x,1280,f"男生双手相交   {res['hand_pairs']} 对三角面",23)
label(40,1365,'俯视图展示拟合的深度假设。橙色点为女生躯干和右臂，蓝线连接男生臂部关节。相交数由三维网格计算。',22)
canvas.save(dest/'waist.jpg',quality=95)
(dest/'audit.json').write_text(json.dumps(checks,indent=2))
print(checks)

