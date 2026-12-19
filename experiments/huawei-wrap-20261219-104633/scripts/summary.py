from PIL import Image, ImageFont, ImageDraw, ImageOps
from pathlib import Path
import numpy as np,hashlib,json,sys,csv
from statistics import mean
base=Path('output')
out=Path(sys.argv[1])
out.mkdir(exist_ok=False)
titles=['挽臂','透视比心','靠头比心','握手','搭肩','并肩伸臂','靠肩举手','并肩手势','头顶比心','侧身搭臂','靠头','隔空比心','并肩自拍','挽臂抬腿']
def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
sets=[base/'result02',base/'result03',base/'result04',base/'result05',base/'result06',base/'result07']
m0,m1,m2,m3,m4,m5=[read(p/'metrics.json') for p in sets]
assert m0['A']==m1['A']==m2['A']==m3['A']==m4['A']==m5['A']
T=m5['G']
S=m4['G']
P=m2['G']; H=m3['G']
A=m0['A']
G=m0['G']
D=m1['G']
for folder in sets:
    manifest=read(folder/'sha.json')
    for p in folder.glob('*'):
        if p.name not in ('sha.json','self.json'):
            assert sha(p)==manifest[str(p.relative_to(base).as_posix())]
    assert sha(base/'baseline01/baseline.npz')==manifest['baseline01/baseline.npz']
idx=['AGDPHST'.index(c) for c in sys.argv[2]]
assert len(idx)==14
F=[[A,G,D,P,H,S,T][idx[i]][i] for i in range(14)]
def stats(arr):
    return dict(clear=sum(not (a['cross'] or a['inside']) for a in arr),pairs=sum(a['cross'] for a in arr),inside=sum(a['inside'] for a in arr),**{k:round(mean(a[k] for a in arr),2) for k in ['body','hands','mm']})
print([stats(a) for a in [A,G,D,P,H,S,T,F]])
rows=[]
for i,(a,g,d,m) in enumerate(zip(A,G,D,F)):
    k=a['id']
    variant='AGDPHST'[idx[i]]
    print(k,variant,m['cross'],m['mm'],m['body'],m['hands'],m['gap'])
    checks=read(sets[idx[i]-1]/'self.json')[k]
    rows.append(dict(id=k,armSelf=sum(map(sum,checks)),pose=titles[i],pick=variant,path=sets[idx[i]-1].name+'/'+k+'.npz' if idx[i] else 'baseline01/baseline.npz',**{v+'_'+key:obj[key] for v,obj in zip('AGDPHSTF',(a,g,d,P[i],H[i],S[i],T[i],m)) for key in ('mm','cross','inside','body','hands','gap','route','selfHands')}))
with (out/'results.csv').open('x',encoding='utf-8-sig',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def font(s,b=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',s)
def board(ids,fn):
    canvas=Image.new('RGB',(1760,226+377*len(ids)),'#eff3f5')
    dr=ImageDraw.Draw(canvas)
    def text(x,y,v,size=23,cl='#183042',b=False):dr.text((x,y),v,font=font(size,b),fill=cl)
    text(32,20,'双人空间关系  /  拟合前后',40,b=True)
    text(32,89,'蓝色为画面左侧人物，橙色为右侧人物。误差按 1080 像素宽折算，侧面和背面由同一份网格旋转得到。')
    for j,label in enumerate(['原图','二维基线','选中结果','侧面','背面']):
        text(348+j*280,145,label,24,b=True)
    for r,i in enumerate(ids):
        a=A[i];m=F[i];k=a['id']
        y=196+r*377
        s=sets[max(0,idx[i]-1)]
        key=k+('G' if idx[i] else 'A')
        orig=Image.open(sets[0]/(k+'_rgb.jpg'))
        old=Image.open(sets[0]/(k+'A.jpg'))
        new=Image.open(s/(key+'.jpg'))
        for j,im in enumerate([orig,old.crop((0,0,480,640))]+[new.crop((c*480,0,c*480+480,640)) for c in range(3)]):
            canvas.paste(im.resize((270,360),Image.Resampling.LANCZOS),(348+280*j,y))
        text(32,y+7,k+'  '+titles[i],29,b=True)
        hits=rows[i]['armSelf']
        text(32,y+64,'方案 '+'AGDPHST'[idx[i]]+f'   前臂自交 {hits} 对',21,'#a33a1d' if hits else '#0d6b6e',True)
        for l,(key,desc) in enumerate([('cross','跨人相交对'),('mm','最深 mm'),('body','身体 px'),('hands','手部 px'),('gap','指定部位 mm')]):
            if m[key] is not None:
                text(32,y+124+l*44,f"{desc}  {a[key]} → {m[key]}",21,'#a33a1d' if key=='cross' and m[key] else '#294b5f')
    canvas.save(out/fn,quality=93)
for a in [0,5,10]:
    board(range(a,min(a+5,14)),f'group{1+a//5}.jpg')
board([3,4,5],'overview.jpg')
board([0,6,10,13],'review.jpg')
