from diagnostics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O=Path(sys.argv[1]);O.mkdir(exist_ok=False)
d=read(R/'diagnostics.json')
navy,teal,orange,gray='#163752','#007B75','#C3542D','#48647C'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':12,'axes.titleweight':'bold','axes.titlecolor':navy,'text.color':navy,'axes.labelcolor':navy,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#AEBECB','xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def end(n):
 plt.savefig(O/(n+'.png'),dpi=215,facecolor='white');plt.close()
fig,ax=plt.subplots(figsize=(10,6.0));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,10),ylim=(0,6));ax.axis('off')
def box(x,y,w,h,title,sub,c=navy):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.09',fc=('#EAF2F7' if c==navy else '#E2F3EF' if c==teal else '#FCF0E9'),ec='none'))
 ax.text(x+w/2,y+h*.66,title,ha='center',va='center',weight='bold',fontsize=13.3,color=c)
 ax.text(x+w/2,y+h*.29,sub,ha='center',va='center',fontsize=11.3)
def link(x,y,X,Y):
 ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.5,color=gray,shrinkA=1,shrinkB=1))
box(.08,4.84,4.7,1.04,'已知目标密度  /  EXP-01 至 05','高斯、六峰、双月、螺旋和非线性块')
box(5.22,4.84,4.7,1.04,'真实观测  /  EXP-06、07','照片与视频 → 单人 63 维、双人 126 维',teal)
link(2.43,4.83,2.43,4.42);link(7.57,4.83,7.57,4.42)
box(.08,3.44,9.84,.94,'按来源划分数据，训练集确定标准化参数','观测样本与高斯噪声配对，在随机时刻回归直线速度')
link(2.43,3.43,2.43,3.02);link(7.57,3.43,7.57,3.02)
box(.08,1.98,4.7,1.02,'正向生成  /  从噪声到样本','积分到终点 → 反标准化 → 还原动作',teal)
box(5.22,1.98,4.7,1.02,'反向评分  /  从样本到密度','回到高斯空间，累计散度并修正尺度',teal)
link(2.43,1.96,2.43,1.52);link(7.57,1.96,7.57,1.52)
box(.08,.19,4.7,1.3,'样本之间的关系保留了多少','关节方差、主值轴角、换位得分与 HSIC',orange)
box(5.22,.19,4.7,1.3,'新样本能否得到合理的分数','解析真值、留出似然、Hi4D 外部复核',orange)
end('route')
S=d['single'];idx=[0,1,3,4,15,16,17,18];tags=['左髋','右髋','左膝','右膝','左肩','右肩','左肘','右肘']
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
x=np.arange(8);m=np.array(S['gen'])[idx];v=np.array(S['variance_ratio'])[idx]
for y,c,l in [(np.array(S['real'])[idx,0],navy,'真实'),(m[:,0,0],orange,'生成')]:a.plot(x,y,'o-',color=c,label=l,ms=6,lw=2)
a.set(title='平均局部旋转量（度）',xticks=x,xticklabels=tags);a.legend(frameon=False);a.grid(axis='y',color='#DCE6EB')
b.axhline(1,ls='--',color=navy);b.bar(x,v[:,0],yerr=v[:,1],color=[teal]*4+[gray]*4,capsize=3)
b.set(title='方差保持率  /  虚线为 1',xticks=x,xticklabels=tags,ylim=(0,1.3))
for i in (a,b):i.tick_params(axis='x',labelsize=10)
end('variance')
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.2),layout='constrained')
x=np.arange(3);tags=['独立双网','联合 256','联合 346']
for ax,k,title in [(a,'err','跨人协方差相对误差'),(b,'gap','换位得分差（nat / 对）')]:
 for j,(key,c,label) in enumerate([('raw_',gray,'原输出'),('folded_',teal,'转为主值')]):
    m=np.array([d['dual'][str(w)]['summary'][key+k] for w in (0,256,346)])
    ax.bar(x+(j-.5)*.32,m[:,0],width=.31,color=c,label=label,yerr=m[:,1],capsize=3)
 ax.set(title=title,xticks=x,xticklabels=tags);ax.axhline(0,color=navy,lw=.6)
a.legend(frameon=False);b.axhline(d['real_gap'],ls='--',color=orange);b.set_ylim(-2,21)
end('rotation')
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.22),layout='constrained')
for ax,rows,names,title in [(a,[[r[j] for r in d['examples']] for j in [0,1]],['独立','随机符号混合'],'二维反例'),(b,[[r['hsic'] for r in d['dual'][str(w)]['repeats']] for w in [0,256,346]],tags,'双人生成姿态')]:
 for i,records in enumerate(rows):
    xs=i+np.linspace(-.15,.15,5)
    ax.scatter(xs,[r['h']*1000 for r in records],s=33,color=teal,label='观测值' if not i else None)
    ax.scatter(xs,[r['null95']*1000 for r in records],color=orange,marker='_',s=95,lw=2,label='置换 95% 分位' if not i else None)
 ax.set(title=title,xticks=range(len(names)),xticklabels=names,xlim=(-.5,len(names)-.5),ylabel='HSIC × 1,000')
 ax.grid(axis='y',color='#DCE6EB')
a.legend(frameon=False,fontsize=10)
end('kernel')
e=read(R/'external.json')
fig,a=plt.subplots(figsize=(10,3.05),layout='constrained')
x=np.arange(10);y=np.subtract(e['346']['pair_means'],e['0']['pair_means'])
a.bar(x,y,color=[orange if v>0 else teal for v in y]);a.axhline(0,color=navy,lw=.9)
a.set(xticks=x,xticklabels=[p[-2:] for p in e['pairs']],title='Hi4D 各人物组的每维 NLL 差值（联合 346 减独立）',xlabel='人物组编号',ylabel='nat / 维')
end('external')
