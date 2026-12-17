"""Build tables and figures from raw trials; no network or training."""
import numpy as np,json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import norm,t
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parents[2]/'实验记录'
E=R.parent/'代码/experiments'
if len(sys.argv)>2: R=Path(sys.argv[2])
O=Path(sys.argv[1]); O.mkdir(parents=True,exist_ok=False)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def samples(p):return [read(R/(p+'_'+str(s)+'.json')) for s in (101,211,307,401,503)]
def stat(x):return [float(np.mean(x)),float(np.std(x,ddof=1))]
def avg(rows,keys):return {k:stat([x[k] for x in rows]) for k in keys.split()}
def paired(a,b,k):
    y=np.array([x[k]-z[k] for x,z in zip(a,b)])
    half=t.ppf(.975,4)*y.std(ddof=1)/np.sqrt(5)
    return [y.mean(),y.mean()-half,y.mean()+half]
rho=[avg(g,'rho floor oracle raw field endpoint') for g in zip(*samples('controls/rho'))]
high=list(zip(*samples('controls/high')))+[samples('shared/shared')]
dual=[samples('dual/dual_'+str(w)) for w in (256,346,0)]
stats=dict(rho=rho,high=[avg(g,'kl moment') for g in high],dual=[avg(g,'nll group err') for g in dual],
    wide_minus_independent=paired(dual[1],dual[2],'nll'),wide_minus_small=paired(dual[1],dual[0],'nll'),
    long_minus_short=paired(high[1],high[0],'kl'),check=max(max(x['validation_mae']) for run in dual for x in run),
    hidden={k:np.mean([x[k] for x in read(R/'controls/hidden.json')],0).tolist() for k in ('independent','mixture')})
main=read(E/'complex-distributions/output/main-20261201-v1/summary.json')
cv=read(E/'exp06-smplx-pose/output/group-cv-20261203-v1/cv_summary.json')['methods']
per=read(R/'controls/permutation.json')
(O/'statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
blue,red,navy,gray='#007F80','#D45D32','#183455','#567089'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':12,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#B1BFC8','axes.labelcolor':navy,'axes.titlecolor':navy,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','legend.frameon':False,'axes.axisbelow':True,'axes.grid':True,'axes.grid.axis':'y','grid.color':'#E3EBF0'})
def fig(n=2,h=3.45,rows=1):
    return plt.subplots(rows,n,figsize=(10,h),layout='constrained')[1]
def end(name):
    plt.savefig(O/(name+'.png'),dpi=205,facecolor='white');plt.close()
def line(ax,x,y,c=blue):ax.plot(x,y,color=c,lw=2.5)
def error(ax,x,v,color=blue):
    m,s=np.array(v).T
    ax.errorbar(x,m,s,color=color,lw=2,marker='o',capsize=4)
a,b=fig()
x=np.linspace(-4,9,400)
for q,c in zip([0,.2,.5,.8,1],[navy,blue,'#73AF8A','#E09D36',red]):
    y=norm.pdf(x,3*q,np.sqrt((1-q)**2+4*q*q))
    a.plot(x,y,label='t = '+str(q),color=c,lw=2);a.fill_between(x,0,y,color=c,alpha=.06)
a.legend(fontsize=9);a.set(title='同一坐标下的五条密度曲线',xlabel='位置 x',ylabel='概率密度')
u=np.linspace(0,1,200)
line(b,u,(1-u)**2+4*u*u)
b.scatter(.2,.8,color=red,zorder=5);b.annotate('最窄处  (0.2, 0.8)',(.2,.8),(.03,2),arrowprops=dict(arrowstyle='->',color=red),color=red)
b.set(title='均值向右走，方差先减后增',xlabel='时间 t',ylabel='方差',ylim=(0,4.3))
end('path')
a,b=fig(h=3.15)
z=np.array([-1.65,-1.1,-.65,-.3,0,.3,.65,1.1,1.65])
for i,v in enumerate(z):
    c=plt.cm.viridis(.08+i*.1)
    a.plot(u,(1-u)*v+u*(3+2*z[[5,8,2,6,1,7,3,0,4][i]]),color=c,lw=1.9)
    b.plot(u,3*u+v*np.sqrt((1-u)**2+4*u*u),color=c,lw=1.9)
for ax,title in zip([a,b],['随机配对直线  ·  路径可以交叉','解析 ODE  ·  一维次序保持']):
    ax.set(title=title,xlabel='时间 t',ylabel='位置',ylim=(-2,7))
end('paths')
a,b=fig()
r=np.linspace(0,1,201);line(a,r,2*np.sqrt(1-r*r)*np.arccos(r))
a.lines[0].set_label('理论下限')
x=np.arange(5)/4
a.scatter(x,[v['oracle'][0] for v in rho],color=red,zorder=4,label='解析场实测')
a.set(title='配对越紧，速度标签越确定',xlabel='端点相关系数 ρ',ylabel='均方误差');a.legend()
error(b,x,[v['endpoint'] for v in rho],red);b.set(title='同一初值下的终点偏差',xlabel='端点相关系数 ρ',ylabel='终点 RMSE')
end('rho')
A=fig(3,6.55,3)
for i,k in enumerate(('gmm','moons','spiral')):
    d=np.load(R/'examples'/(k+'.npz'));lim=[4.7,2.25,2.15][i]
    h=[]
    for j,key in enumerate(('target','fm')):
        y=d[key]-([.5,.25] if i==1 else [0,0])
        A[i,j].scatter(*y.T,s=3,color=[navy,blue][j],alpha=.52,lw=0)
        h.append(gaussian_filter(np.histogram2d(*y.T,bins=54,range=[[-lim,lim]]*2)[0],1.3))
    diff=(h[1]-h[0]).T;v=np.max(abs(diff))
    A[i,2].imshow(diff,cmap='RdBu_r',origin='lower',extent=[-lim,lim]*2,vmin=-v,vmax=v,aspect='auto')
    for ax in A[i]:
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=[],yticks=[]);ax.spines['bottom'].set_visible(False)
    A[i,0].set_ylabel(['六峰','双月','双螺旋'][i])
for ax,name in zip(A[0],['真实抽样','FM 生成','局部差值  ·  红多蓝少']):ax.set_title(name)
end('shapes')
a,b=fig()
r=np.random.default_rng(np.random.SeedSequence([101,99]));x,e=r.normal(size=(2,10000));y=.9*r.choice([-1.,1.],len(x))*x+np.sqrt(.19)*e
for ax,v,c,title in [(a,e,navy,'独立正态'),(b,y,blue,'随机正负号混合')]:
    ax.scatter(x,v,s=3,color=c,alpha=.22,lw=0)
    ax.set(title=title,xlabel='X',ylabel='Y',xlim=(-3.8,3.8),ylim=(-3.8,3.8))
end('hidden')
a,b=fig()
for meth,c,label in [('standard_gaussian',gray,'标准高斯'),('realnvp',red,'RealNVP'),('flow_matching',blue,'FM')]:
    rows=[v for v in main['aggregate'] if v['target']=='banana' and v['method']==meth]
    a.plot(range(5),[v['scores']['kl_per_dim']['mean'] for v in rows],'-o',label=label,color=c,lw=2)
a.legend(fontsize=10);a.set(title='相同训练预算下增加维数',xticks=range(5),xticklabels=[8,16,32,64,128],xlabel='维数',ylabel='每维 KL')
m=[s['moment'][0] for s in stats['high']]
b.bar(range(4),m,color=[gray,blue,blue,red],width=.58)
b.axhline(1.6/np.sqrt(2.28),color=navy,linestyle='--')
b.text(-.4,1.095,'理论值 1.060',color=navy)
b.set(title='128 维样本中的非线性关系',xticks=range(4),xticklabels=['原网络','加步数','加宽','共享块'],ylim=(0,1.35),ylabel='混合矩')
end('dim')
A=fig(3,3.2)
r=np.random.default_rng(np.random.SeedSequence([101,3]));x,y=r.normal(size=(2048,128))[:,:2].T
for ax,z,title,c in zip(A,[np.c_[x,(y+.8*(x*x-1))/np.sqrt(2.28)],np.load(R/'controls/block_256_1200.npy'),np.load(R/'shared/shared.npy')],['目标的第一个二维块','全连接 FM','共享二维 FM'],[navy,red,blue]):
    ax.scatter(*z.T,s=4,color=c,alpha=.32,lw=0)
    x=np.linspace(-3,3,100);ax.plot(x,.8*(x*x-1)/np.sqrt(2.28),color=navy,ls='--')
    ax.set(title=title,xlim=(-3.4,3.4),ylim=(-3,5),xlabel='X',ylabel='Y')
end('block')
a,b=fig()
rows=[v for v in main['aggregate'] if v['target']=='gmm' and v['method']=='flow_matching']
error(a,range(5),[[v['scores']['sliced_w1'][k] for k in ('mean','sd')] for v in rows])
a.set(title='六峰分布  ·  固定 1,200 步',xticks=range(5),xticklabels=['1千','3千','1万','3万','10万'],xlabel='训练样本量',ylabel='SW1',ylim=(.12,.25))
for method,c in [('euler',red),('rk4',blue)]:
    d={v['nfe']:v['scores']['endpoint_rmse']['mean'] for v in main['solver_sweep'] if v['method']==method}
    b.semilogy(range(4),[d[k] for k in [16,32,64,128]],'-o',lw=2,color=c,label=method.upper())
b.set(title='同样次数的速度计算',xticks=range(4),xticklabels=[16,32,64,128],xlabel='函数调用次数',ylabel='终点 RMSE  ·  对数轴');b.legend()
end('budget')
a,b=fig()
d=sorted(v['fm_minus_method'] for v in cv['gaussian']['by_video_group'])
a.bar(range(1,27),d,color=blue);a.set(title='26 个视频组的折外差值',xlabel='按差值排列的视频组',ylabel='FM − 高斯，每维 NLL')
b.hist(per['null'],bins=42,color=blue)
b.axvline(per['obs'],color=red,lw=2.4)
b.text(.63,.77,'原配对\n4.776',transform=b.transAxes,color=red)
b.set(title='101 篇笔记  ·  9,999 次置换',xlabel='平均对数似然增益（nat）',ylabel='置换次数')
end('evidence')
a,b=fig(h=3.1)
for ax,k,title in zip([a,b],['nll','err'],['每维 NLL  ↓','跨人协方差相对误差  ↓']):
    for i,row in enumerate(stats['dual']):
        mean,sd=row[k]
        ax.errorbar(mean,2-i,xerr=sd,color=[blue,navy,red][i],fmt='o',ms=8,capsize=5)
    ax.set(yticks=[2,1,0],yticklabels=['联合 256','联合 346','独立双网'],ylim=(-.55,2.55),title=title)
    ax.margins(x=.15)
end('dual')
