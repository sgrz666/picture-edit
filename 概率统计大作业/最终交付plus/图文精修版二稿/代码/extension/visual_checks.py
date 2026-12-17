"""Reproduce the supplemental plots from archived observations, without fitting."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;R=D.parents[1]/'实验记录'
out=Path(sys.argv[1]);out.mkdir(exist_ok=False,parents=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
seeds=[101,211,307,401,503]
navy,blue,fire,grey='#223346','#325f91','#b04e22','#73777d'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':12,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#aaa','axes.axisbelow':True,'axes.titlecolor':'#181818','axes.labelcolor':'#303030','text.color':'#202020','xtick.color':'#444','ytick.color':'#444','grid.color':'#e1e1e1','xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False,'legend.frameon':False})
def panels(n=1,h=2.7):
 return plt.subplots(1,n,figsize=(10,h),layout='constrained')[1]
def save(k):
 plt.savefig(out/(k+'.png'),dpi=205);plt.close()
def num(x):return np.asarray(x).tolist()
info={}
# One-dimensional likelihood, nuisance parameter held at optimum.
for ax,x,peak,f,tag in zip(panels(2,2.36),[np.linspace(0,6,241),np.linspace(.6,10,241)],[3,8/3],[lambda x:-3*(x-3)**2/(2*(8/3)),lambda v:-1.5*np.log(v/(8/3))-4/v+1.5],['固定 v = 8/3，改变均值 μ','固定 μ = 3，改变方差 v']):
 ax.plot(x,np.exp(f(x)),color=blue,lw=2.2);ax.vlines(peak,0,1,color=grey,ls='--')
 ax.scatter([peak],[1],color=fire,zorder=3)
 ax.set(xlabel=tag,ylim=(0,1.13),yticks=[0,.5,1],ylabel='相对似然');ax.grid(axis='y')
 ax.text(peak+.22,.88,'3' if peak==3 else '8/3',color=fire)
save('likelihood')
zs=np.array([-1.7,-1.12,-.68,-.35,0,.35,.68,1.12,1.7])
rng=np.random.default_rng(1217)
for ax,rho in zip(panels(3,2.7),[0,.5,1]):
 t=np.linspace(0,1,201);var=(1-t)**2+4*t**2+4*rho*t*(1-t)
 ax.plot(t,3*t,color=navy,ls='--',lw=1)
 for v in zs:
  if v:ax.plot(t,3*t+v*np.sqrt(var),color=fire if v>0 else blue,lw=1.3)
 ax.set(title='ρ = '+str(rho),xlim=(0,1),ylim=(-2,7),xticks=[0,.5,1],yticks=[-1,1,3,5]);ax.grid(axis='y')
save('flow')
rows=[read(R/f'controls/rho_{s}.json') for s in seeds]
for ax,key,title in zip(panels(2,2.65),['field','endpoint'],['速度场 MSE','终点 RMSE']):
 vals=np.array([[v[key] for v in a] for a in rows])
 for i,v in enumerate(vals):ax.plot(np.arange(5)/4,v,'o-',ms=3,lw=1,color='#a7b6c4')
 ax.plot(np.arange(5)/4,vals.mean(0),'o-',color=navy,lw=2,ms=4)
 ax.set(ylabel=title,xticks=np.arange(5)/4,yscale='log',xlabel='端点相关系数 ρ')
 ax.grid(axis='y')
save('error')
x,e=np.random.default_rng(np.random.SeedSequence([101,99])).normal(size=(2,10000))
rng=np.random.default_rng(np.random.SeedSequence([101,99]));x,e=rng.normal(size=(2,10000))
y=.9*rng.choice([-1.,1.],len(x))*x+np.sqrt(.19)*e
ax=panels(1,2.7);edges=np.array([0,.5,1,1.5,2,np.inf]);idx=np.digitize(abs(x),edges)-1
for j,(v,c,label) in enumerate([(e,grey,'独立'),(y,blue,'随机符号混合')]):
 means=np.array([(v[idx==i]**2).mean() for i in range(5)])
 ax.bar(np.arange(5)+(j-.5)*.31,means,width=.30,label=label,color=c)
 info[label]=num(means)
ax.axhline(1,c=navy,ls='--',lw=.9);ax.legend(loc='upper left',ncol=2)
ax.set(xticks=range(5),xticklabels=['[0, 0.5)','[0.5, 1)','[1, 1.5)','[1.5, 2)','≥ 2'],ylabel='组内 Y² 均值',xlabel='按 |X| 分组');ax.grid(axis='y')
save('bins')
data=read(D.parent/'experiments/complex-distributions/output/main-20261201-v1/summary.json')
for a,k,tag in zip(panels(2,2.86),['endpoint_rmse','sliced_w1'],['终点 RMSE（对数轴）','生成样本与目标的 SW1']):
 for m,c in [('euler',grey),('rk4',blue)]:
  v={u['nfe']:u['scores'][k]['mean'] for u in data['solver_sweep'] if u['method']==m}
  a.plot(range(4),[v[j] for j in (16,32,64,128)],'-o',color=c,label=m.upper(),lw=2,ms=5)
  info[k+m]=[v[j] for j in (16,32,64,128)]
 if k=='endpoint_rmse':a.set_yscale('log')
 a.grid(axis='y');a.set(xticks=range(4),xticklabels=[16,32,64,128],xlabel='速度计算次数',ylabel=tag)
 if k=='sliced_w1':a.legend(ncol=2,fontsize=10)
save('solver')
def angle(x):
 return np.rad2deg(np.linalg.norm(Rotation.from_rotvec(x.reshape(-1,3)).as_rotvec(),axis=1)).reshape(len(x),-1)
tt=np.load(D.parent/'experiments/exp06-smplx-pose/data/tiktok-smplx-v1/poses.npz')
test=angle(tt['test'])
gens=[angle(np.load(R/f'replay/single_{s}.npy')) for s in seeds]
ratio=np.array([np.var(g,0,ddof=1)/np.var(test,0,ddof=1) for g in gens])
np.testing.assert_allclose(ratio.mean(0),np.array(read(R/'diagnostics.json')['single']['variance_ratio'])[:,0])
names='左髋 右髋 脊柱1 左膝 右膝 脊柱2 左踝 右踝 脊柱3 左足 右足 颈 左锁骨 右锁骨 头 左肩 右肩 左肘 右肘 左腕 右腕'.split()
info['ratio']=dict(zip(names,ratio.mean(0)))
ax=panels(1,3.6)
order=np.argsort(ratio.mean(0));x=np.arange(21)
ax.axhline(1,c=grey,ls='--')
ax.vlines(x,1,ratio.mean(0)[order],color='#c3ced9',lw=3.5)
ax.errorbar(x,ratio.mean(0)[order],ratio.std(0,ddof=1)[order],fmt='o',color=blue,ms=5,capsize=2.5)
ax.set(xticks=x,xticklabels=[names[j] for j in order],ylabel='方差保持率',ylim=(.24,13),xlim=(-.55,20.55));ax.tick_params(axis='x',labelrotation=55,labelsize=11)
ax.set_yscale('log');ax.set_yticks([.25,.5,1,2,4,8],labels=['0.25','0.5','1','2','4','8']);ax.grid(axis='y');save('all')
train=angle(tt['train'])
info['train_sd']=num(train.std(axis=0,ddof=1))
info['test_sd']=num(test.std(axis=0,ddof=1))
for ax,j in zip(panels(3,3.24),[0,9,18]):
 for a in gens:
  ax.plot(np.sort(a[:,j]),np.arange(1,len(a)+1)/len(a),color='#9ab3cb',lw=1)
 for a,c,t in [(train,grey,'训练'),(test,navy,'留出'),(np.vstack(gens),fire,'生成')]:
  ax.plot(np.sort(a[:,j]),np.arange(1,len(a)+1)/len(a),color=c,label=t,lw=1.9,ls='--' if t=='训练' else '-')
  info[names[j]+t]=num(np.percentile(a[:,j],[10,50,90]))
 ax.set(yticks=[0,.5,1],title=names[j],xlabel='旋转量（度）');ax.grid(axis='y');ax.legend(loc='lower right',fontsize=9)
save('cdf')
Dset=np.load(D/'xhs_dual_126d.npz')
ix=[0,1,3,4,15,16,17,18]
def corr(x):
 z=angle(x)
 return np.corrcoef(z[:,ix].T,z[:,np.add(ix,21)].T)[:8,8:]
t=corr(Dset['test']);graphs=[t]
for w in [256,346,0]:
 graphs.append(np.mean([corr(np.load(R/f'replay/dual_{w}_{s}.npy')) for s in seeds],axis=0))
info['correlations']=num(graphs)
fig,axs=plt.subplots(2,2,figsize=(9,7.7),layout='constrained')
lim=np.ceil(np.max(np.abs(graphs))*10)/10
for i,(ax,c,lab) in enumerate(zip(axs.ravel(),graphs,['真实留出','联合 256','联合 346','独立双网'])):
 im=ax.imshow(c,cmap=LinearSegmentedColormap.from_list('corr',[fire,'#fafafa',blue]),vmin=-lim,vmax=lim,aspect='auto')
 ticks=[names[k] for k in ix]
 ax.set(xticks=range(8),yticks=range(8),xticklabels=ticks,yticklabels=ticks,title=lab)
 ax.tick_params(axis='both',labelsize=9)
 ax.spines['bottom'].set_visible(False)
 for u,v in np.ndindex(8,8):
  ax.text(v,u,('%.2f'%c[u,v]).replace('-0.00','0.00'),ha='center',va='center',fontsize=8.3,color='white' if abs(c[u,v])>.63*lim else navy)
fig.colorbar(im,ax=axs,location='bottom',shrink=.64,aspect=36,pad=.04)
save('corr')
a,b=panels(2,2.9)
dia=read(R/'diagnostics.json')
for i,w in enumerate(['256','346','0']):
 v=np.array([q['folded_gap'] for q in dia['dual'][w]['repeats']])
 ax=a if i<2 else b
 ax.plot(range(5),v,marker='o',color=[navy,fire,blue][i],label=['联合 256','联合 346','独立双网'][i])
 ax.set(xticks=range(5),xticklabels=seeds);ax.grid(axis='y')
a.set_ylim(15.6,18.4);a.set_ylabel('得分差（nat / 对）')
b.axhline(0,ls='--',c=grey);b.set_ylim(-.66,.75)
for ax in (a,b):ax.legend(ncol=2,fontsize=10,loc='upper right')
save('seeds')
delta=np.array(dia['group_gap']['raw']);boot=np.random.default_rng(3301).choice(delta,(10000,len(delta))).mean(1)
ci=np.quantile(boot,[.025,.975]);np.testing.assert_allclose(ci,dia['group_gap']['ci'])
ax=panels(1,2.52)
ax.hist(boot,bins=55,color='#839db8');ax.axvspan(*ci,color=blue,alpha=.1)
for v in ci:ax.axvline(v,color=navy,lw=1.4,ls='--')
ax.axvline(0,color=fire);ax.axvline(delta.mean(),color=navy,lw=2)
ax.set(xlabel='重抽后每维 NLL 均差（联合 346 减独立，nat）',ylabel='次数')
save('boot')
(out/'summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')

axes=panels(2,2.54)
for ax,endpt in zip(axes,[210,-150]):
 theta=np.linspace(0,np.deg2rad(endpt),155)
 ax.set_aspect('equal');ax.axis('off')
 ax.plot(np.cos(theta),np.sin(theta),color=blue,lw=2.4)
 ax.annotate('',xy=(np.cos(theta[-1]),np.sin(theta[-1])),xytext=(np.cos(theta[-10]),np.sin(theta[-10])),arrowprops=dict(arrowstyle='-|>',mutation_scale=16,color=blue,lw=2))
 ax.plot([0,1],[0,0],color=grey,lw=1.6);ax.plot([0,np.cos(theta[-1])],[0,np.sin(theta[-1])],color=fire,lw=2.5)
 ax.scatter([0],[0],s=15,color=navy)
 ax.text(1.36,0,('逆时针 210°' if endpt>0 else '顺时针 150°'),ha='left',va='center',fontsize=15)
 ax.set(xlim=(-1.25,3.65),ylim=(-1.16,1.16))
save('turn')
