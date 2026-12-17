from pathlib import Path
import json,sys,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':12,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#BCCCDC','xtick.major.size':0,'ytick.major.size':0,'text.color':'#222D3A','axes.titlecolor':'#222D3A','axes.titleweight':'bold','axes.axisbelow':True})
r=Path(__file__).resolve().parents[2]/'实验记录'
o=Path(sys.argv[1]);o.mkdir(exist_ok=False)
x=json.loads((r/'fit_audit.json').read_text())
for key,titles in [('single',['站立','侧踢','坐姿']),('dual',['海边伸展','草地击掌','单腿平衡'])]:
 fig,axs=plt.subplots(1,3,figsize=(10,3.25),layout='constrained')
 for a,entry,title in zip(axs,x[key],titles):
    vals=np.array(entry['angles_deg'])
    if key=='single':
        z=vals.reshape(4,2).T;names=['左侧关节','右侧关节'];labels=['髋','膝','肩','肘']
    else:z=vals[:,[2,3,6,7]];names=['画面左人','画面右人'];labels=['左膝','右膝','左肘','右肘']
    for j in range(2):
        bars=a.barh(np.arange(4)+(.17 if j else -.17),z[j],.31,color=['#326599','#CE612B'][j],label=names[j])
        a.bar_label(bars,fmt='%.0f°',fontsize=10,padding=3)
    a.set(yticks=np.arange(4),yticklabels=labels,xticks=[],xlim=(0,163 if key=='dual' else 133),title=title,ylim=(3.6,-.62))
    a.spines['bottom'].set_visible(False)
    a.legend(loc='upper center',bbox_to_anchor=(.49,-.02),frameon=False,ncol=2,fontsize=9.5,columnspacing=1)
 fig.savefig(o/(key+'.png'),dpi=185);plt.close(fig)
fig,a=plt.subplots(figsize=(9,2.45),layout='constrained')
vals=[x['scores'][k]['matched_minus_all'] for k in ('all_test','256','346','0')]
b=a.barh(range(4),vals,color=['#173958','#386596','#8497B0','#CF642E'],height=.6)
a.set(yticks=range(4),yticklabels=['真实留出','联合 FM 256','联合 FM 346','独立 FM'],xlim=(-2.8,22),ylim=(3.5,-.5),xlabel='原配对比随机配对多出的平均对数得分（nat / 对）')
a.axvline(0,color='#526780',lw=.8);a.bar_label(b,fmt='%.2f',padding=4)
fig.savefig(o/'pair.png',dpi=195)
