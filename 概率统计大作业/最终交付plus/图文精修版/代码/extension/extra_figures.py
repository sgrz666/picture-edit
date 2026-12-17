"""Additional report figures. Run with a fresh output directory, no training needed."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
D=Path(__file__).resolve().parent
R=D.parents[1]/'实验记录'
sys.path.insert(0,str(D.parent/'experiments/complex-distributions/scripts'))
from targets import make_target
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
N,T,O,G='#173854','#37699B','#ca5529','#536c80'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':13,'axes.titleweight':'bold','axes.titlecolor':N,'text.color':N,'xtick.color':G,'ytick.color':G,'axes.labelcolor':N,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#adbfcb','axes.axisbelow':True,'grid.color':'#dfe9ed','xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False})
def fig(n=1,h=2.9):
 return plt.subplots(1,n,figsize=(10,h),layout='constrained')[1]
def end(k):
 plt.savefig(out/(k+'.png'),dpi=208);plt.close()
result={}
d=np.load(D/'xhs_dual_126d.npz')
tr=d['train'];m=tr.mean(0)
S=np.cov(tr.T,bias=True);S+=.005*np.diag(S.diagonal())
def lp(x,c):
 return -.5*(np.linalg.slogdet(c)[1]+np.sum(x*np.linalg.solve(c,x.T).T,axis=1)+x.shape[1]*np.log(2*np.pi))
def score(x):
 z=x-m
 return lp(z,S)-lp(z[:,:63],S[:63,:63])-lp(z[:,63:],S[63:,63:])
x=np.load(R/'mesh/poses_plot.npz')
z=x['paired']
grid=score(np.c_[np.repeat(z[:,:63],3,axis=0),np.tile(z[:,63:],(3,1))]).reshape(3,3)
orig=grid.diagonal();swap=grid[range(3),[1,2,0]]
np.testing.assert_allclose(swap,score(x['cycle']))
result['matrix']=grid.tolist()
a,b=fig(2,3.15)
M=max(abs(grid.ravel()))
a.imshow(grid,cmap=LinearSegmentedColormap.from_list('heat',[O,'#f6f7f6',T]),vmin=-M,vmax=M,aspect='auto')
for i,j in np.ndindex(3,3):
 a.text(j,i,f'{grid[i,j]:+.1f}',color='white' if abs(grid[i,j])>.62*M else N,va='center',ha='center',weight='bold')
 if i==j:a.add_patch(Rectangle((j-.47,i-.47),.94,.94,fill=False,ec=N,lw=2))
a.set(xticks=range(3),yticks=range(3),xticklabels=['橙 1','橙 2','橙 3'],yticklabels=['蓝 1','蓝 2','蓝 3'],title='九种组合的高斯得分（nat）')
a.xaxis.tick_top()
for i,(u,v) in enumerate(zip(orig,swap)):
 b.plot([u,v],[2-i]*2,c='#afc3ce',lw=2)
 b.scatter(u,2-i,c=T,s=85,label='原搭档' if i==0 else None,zorder=4)
 b.scatter(v,2-i,c=O,marker='D',s=62,label='换位后' if i==0 else None,zorder=4)
b.axvline(0,c=G,ls=':',lw=1);b.set(ylim=(-.48,3.05),yticks=[2,1,0],yticklabels=['蓝 1','蓝 2','蓝 3'],title='每个蓝色人物换搭档前后')
b.legend(loc='upper center',ncol=2,fontsize=11);b.grid(axis='x')
end('pairs')
axes=fig(2,2.92)
for a,mu,s,col,tag in zip(axes,[0,3],[1,2],[N,T],['标准正态','平移并拉伸后']):
 u=np.linspace(-4,10,901);v=norm.pdf(u,mu,s);a.plot(u,v,c=col,lw=2.5)
 a.fill_between(u,0,v,where=abs(u-mu)<=s,color=col,alpha=.25,interpolate=True)
 a.vlines([mu-s,mu+s],0,norm.pdf(mu+s,mu,s),color=col,ls='--')
 a.set(xticks=[mu-s,mu,mu+s],ylim=(0,.45),xlim=(-4,10),yticks=[0,.2,.4],title=tag+f'    区间 [{mu-s}, {mu+s}]')
 a.text(.96,.8,'峰高 %.3f'%norm.pdf(mu,mu,s),transform=a.transAxes,ha='right',color=col)
 a.grid(axis='y')
end('scale')
a=fig(h=2.85)
u=np.linspace(0,1,301)
for i in [-2,-1,0,1,2]:
 y=i*np.sqrt((1-u)**2+4*u*u)
 a.plot(u,y,c=T if i>0 else N if i<0 else G,lw=2)
 a.text(1.015,y[-1],f'z = {i}',va='center',fontsize=11)
a.axvspan(0,.2,color='#fdf1e8');a.axvline(.2,ls='--',c=O)
a.text(.1,3,'收拢',ha='center',color=O);a.text(.46,3,'向两侧散开',color=T)
a.set(xticks=np.arange(6)/5,yticks=[-4,-2,0,2,4],xlim=(0,1.14),ylim=(-4.6,4.6),ylabel='相对均值的位置',xlabel='时间 t')
end('center')
a=fig(h=2.66)
for i,(j,k) in enumerate(zip([0,1,4],[0,2,3])):
 a.plot([j,k],[1,0],lw=2.8,color=[G,T,O][i])
 for xx,yy in [(j,1),(k,0)]:
  a.scatter(xx,yy,s=340,color=[G,T,O][i],zorder=3);a.text(xx,yy,str(xx),color='white',ha='center',va='center',weight='bold',zorder=4)
 a.text((j+k)/2,.5,'距离 '+str(abs(j-k)),ha='center',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=2))
a.set(xlim=(-.35,4.35),ylim=(-.25,1.25),yticks=[0,1],yticklabels=['第二批','第一批'],xticks=[])
a.spines['bottom'].set_visible(False)
end('sort')
a=fig(h=3.05)
t=make_target('gmm');z=np.load(R/'examples/gmm.npz')
for i,(v,c,tag) in enumerate([(t.weights,N,'理论权重'),(t.mode_weights(z['target']),T,'目标抽样'),(t.mode_weights(z['fm']),O,'FM 生成')]):
 a.bar(np.arange(6)+(i-1)*.235,v*100,width=.22,color=c,label=tag)
 result[tag]=v.tolist()
a.set(xticks=range(6),xticklabels=['峰 '+str(i+1) for i in range(6)],yticks=[0,10,20,30],ylim=(0,34),ylabel='估计占比（%）')
a.grid(axis='y');a.legend(ncol=3,loc='upper right',fontsize=12)
end('modes')
a,b=fig(2,2.68)
for ax,key,label,c in [(a,'mode_total_variation','六峰权重的总变差',T),(b,'kl_per_dim','每维 KL',N)]:
 rows=[r['scores'][key] for r in json.loads((D.parent/'experiments/complex-distributions/output/main-20261201-v1/summary.json').read_text())['aggregate'] if r['target']=='gmm' and r['method']=='flow_matching']
 ax.errorbar(range(5),[r['mean'] for r in rows],[r['sd'] for r in rows],color=c,lw=2,capsize=4,marker='o')
 ax.set(xticks=range(5),xticklabels=['1千','3千','1万','3万','10万'],title=label);ax.grid(axis='y')
end('sizes')
a=fig(h=2.74)
data=np.load(R/'cross/scores.npz')
for i,(k,c) in enumerate(zip(['fm','gauss','gmm','rnvp'],[T,N,'#697988',O])):
 v=data[k];v=v.mean(0) if v.ndim==2 else v
 y=np.percentile(v,[5,25,50,75,95]);result['nll_'+k]=y.tolist()
 a.plot([y[0],y[4]],[3-i]*2,c=c,lw=1.6);a.plot([y[1],y[3]],[3-i]*2,c=c,lw=9,solid_capstyle='butt')
 a.scatter(y[2],3-i,color='white',edgecolor=c,s=55,zorder=4)
 a.text(y[4],3-i,'   %.2f'%y[4],va='center',color=c,fontsize=11)
a.set_xscale('symlog',linthresh=2);a.set(xlim=(-2,2500),ylim=(-.45,3.45),yticks=range(4),yticklabels=['RealNVP','对角 GMM','高斯','FM'],xticks=[-1,0,1,2,10,100,1000],xticklabels=['−1','0','1','2','10','100','1000'],xlabel='每维 NLL（nat）');a.grid(axis='x')
end('tail')
a=fig(h=2.8)
v=score(d['test']);g=d['test_groups'];y=np.sort([v[g==k].mean() for k in np.unique(g)])
a.bar(np.arange(1,102),y,color=np.where(y<0,O,T),width=.84)
a.axhline(0,color=N,lw=1);a.axhline(y.mean(),ls='--',color=N,lw=1.45)
a.set(xlim=(0,102),ylabel='增益（nat / 对）',xlabel='按平均增益排序的笔记',xticks=[1,20,40,60,80,101])
result['positive']=int(sum(y>0));result['group']=y.tolist()
end('gain')
(out/'numbers.json').write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding='utf8')
print(grid,orig.mean(),swap.mean(),result['positive'],y.mean(),y.min(),y.max(),t.weights,result['FM 生成'])
