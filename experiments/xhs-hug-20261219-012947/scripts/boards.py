from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np,json,sys
root=Path(__file__).resolve().parents[1]
src=root/'output'/'run01'
dest=root/(sys.argv[1] if len(sys.argv)>1 else 'report')
dest.mkdir(exist_ok=True)
def font(size,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
tags=['A','B5','C5','D5']
names=['缓存基线','固定联合精修','Codex 局部精修','局部精修 + 接触']
def load(tag):
    return json.loads((src/(tag+'.json')).read_text())
def picture(tag,kind):
    path=src/f'{tag}_{kind}.png'
    im=Image.open(path)
    im.load()
    if kind=='depth':
        z=np.array(im).astype(float)
        assert z.max()>900
        d=np.clip((z-650)/800,0,1)
        rgb=np.stack([240-209*d,232-137*d,154+45*d],2)
        rgb[z==0]=0
        return Image.fromarray(rgb.astype('uint8'))
    if kind=='mask':
        z=np.array(im)
        assert set(np.unique(z))=={0,1,2}
        return Image.fromarray(np.array([[0,0,0],[44,143,209],[237,132,66]],'uint8')[z])
    return im.convert('RGB')
for tag in tags:
    z=np.load(src/f'{tag}.npz')
    assert z['eligible'][1,113:].sum()==1
    assert np.isfinite(z['vertices']).all()
    for k in ('K','faces','betas','trans','root_orient','eligible'):
        assert np.array_equal(z[k],np.load(src/'A.npz')[k])
for arm in 'BCD':
    for i in range(1,6):
        rows=load(arm+str(i)+'_steps')
        j=rows['selected']
        assert len(rows['steps'])==10
        assert load(arm+str(i))==(rows['steps'][j-1] if j else load('A' if i==1 else arm+str(i-1)))
        if arm=='D':
            assert rows['control']==load('C'+str(i)+'_steps')['control']

for title,slug,kinds,labels,note in [
    ('海边环抱  /  四组拟合','mesh',['overlay','front','side','back'],['原图与骨架','正面 · 原相机','侧面 · 正交','背面 · 正交'],'绿点为有效 SDPose 目标。蓝色为人物 0，橙色为人物 1。画面外的腿部没有图像证据。'),
    ('两处手部偏差','hands',['overlay','front','overlay','front'],['腰前双手 · 投影','腰前双手 · 网格','垂腕 · 投影','垂腕 · 网格'],'腰前双手属于人物 0。人物 1 右手仅腕点有效，A 组腕点在画面下方。'),
    ('原相机几何条件','conditions',['normal','depth','mask'],['Normal','Depth · 近黄远蓝','Mask · 人物编号'],'原始深度图以毫米保存，预览按 650 至 1450 mm 映射。遮罩中 0 为背景，1 为蓝色人物，2 为橙色人物。')]:
    h=315 if slug=='hands' else 450
    w=414 if slug=='hands' else 348
    canvas=Image.new('RGB',(300+w*len(kinds),205+h*4),'#f0f3f5')
    draw=ImageDraw.Draw(canvas)
    def label(x,y,s,size=22,b=False,color='#193344'):
        draw.text((x,y),s,font=font(size,b),fill=color)
    label(30,19,title,36,True)
    for j,k in enumerate(labels):
        label(280+j*w,83,k,23,True)
    for i,tag in enumerate(tags):
        y=128+h*i
        m=load(tag)
        label(30,y+7,tag[0],42,True,'#086b75')
        label(30,y+72,names[i],22,True)
        for n,s in enumerate([f"右腕 {m['errors'][1][3]:.2f} px",f"最深 {m['mm']:.2f} mm",f"内部 {m['inside']} 点"]):
            label(30,y+133+n*37,s)
        for j,k in enumerate(kinds):
            im=picture(tag,k)
            if slug=='hands':
                im=im.crop((555,1010,1055,1380) if j<2 else (303,1069,803,1439))
            tile=ImageOps.contain(im,(w-12,h-14))
            canvas.paste(tile,(280+w*j+(w-12-tile.width)//2,y))
    label(30,142+4*h,note,20)
    with (dest/(slug+'.jpg')).open('xb') as stream:
        canvas.save(stream,format='JPEG',quality=95)
print('Verified all inputs, 150 updates, selected snapshots, D replay and render channels')
