"""Quantify operating points, score ranking, missingness and independent sensitivities."""
from collections import Counter,defaultdict
from itertools import combinations,groupby
from math import sqrt
import csv
import json
from statistics import mean
from scipy.stats import spearmanr
from evaluate import (ROOT, RULE, DEFAULT, SPLITS, POS, NEG, UNKNOWN, measure, handlist, ratio,
                      in_split, require, read, write, sha)


def risk(h,arm):
    q=h['scores'][arm]
    return q[1] if q and q[0]==1 else 0.


def interval(k,n):
    if not n:
        return None
    z=1.95996398454
    f=k/n
    middle=(f+z*z/(2*n))/(1+z*z/n)
    half=z*sqrt(f*(1-f)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,middle-half),min(1.,middle+half)]


def curve(hands,arm):
    pairs=sorted([(risk(h,arm),h['label'] in POS) for h in hands if h['label']!=UNKNOWN],reverse=True)
    p=sum(y for _,y in pairs)
    n=len(pairs)-p
    x=y=auroc=ap=0
    points=[[1.,0.,0.]]
    for value,group in groupby(pairs,key=lambda p:p[0]):
        chunk=list(group)
        dp=sum(lab for _,lab in chunk)
        dn=len(chunk)-dp
        auroc+=(y+dp/2)*dn/(n*p)
        x+=dn
        y+=dp
        ap+=dp/p*y/(x+y)
        points.append([value,x/n,y/p])
    require((x,y)==(n,p),'rank completeness')
    return {'roc_auc':auroc,'average_precision':ap,'positive_rate':p/len(pairs),
            'best_at_fpr':{str(t):max(pt[2] for pt in points if pt[1]<=t) for t in (.05,.1,.2)},
            'roc':points}


def historical(hands):
    prev=[h for h in hands if 'gem' in h]
    def gem(h):
        return h['gem']['diagnosis']['fused_or_merged']
    def summarize(items,flag,truth):
        pos=[h for h in items if truth(h) is True]
        neg=[h for h in items if truth(h) is False]
        return dict(tp=sum(flag(h) is True for h in pos),p=len(pos),
                    fp=sum(flag(h) is True for h in neg),n=len(neg),
                    abstain=sum(flag(h) is None for h in pos+neg))
    def v3(h):
        return None if h['label']==UNKNOWN else h['label'] in POS
    def v2(h):
        return h['v2']['is_severe_deformity']
    out={}
    for arm,threshold in DEFAULT.items():
        def flag(h):
            q=h['scores'][arm]
            return None if not q or (q[1]<=threshold and arm.startswith(('space','bgr'))) else risk(h,arm)>threshold
        out[arm]={'vs_v3':summarize(prev,flag,v3),'vs_v2':summarize(prev,flag,v2)}
    out['C1_fusion']={'vs_v3':summarize(prev,gem,v3)}
    out['C1_severe']={'vs_v2':summarize(prev,lambda h: bool(h['gem']['is_severe'] or (
        h['gem']['expected_score'] is not None and h['gem']['expected_score']<=1)),v2)}
    require(len(prev)==160 and out['C1_fusion']['vs_v3']==dict(tp=8,p=10,fp=8,n=91,abstain=8),'C1 drift')
    return out


def quality(hands):
    def pairs(items):
        x=[]; y=[]
        groups=defaultdict(list)
        for h in items:
            texture=((h.get('gem',{}).get('attributes_raw') or {}).get('texture') or {}).get('score')
            if texture is not None:
                x.append(h['quality'])
                y.append(texture)
                groups[(h['id'].split('/')[0],h['slot'])].append((x[-1],y[-1]))
        votes=Counter()
        for vals in groups.values():
            for (i,j),(u,v) in combinations(vals,2):
                votes['reference_tie' if j==v else 'score_tie' if i==u else
                      'concordant' if (i-u)*(j-v)>0 else 'discordant']+=1
        return dict(n=len(x),srcc=float(spearmanr(x,y).statistic) if len(set(y))>1 else None,
                    pairs=dict(votes),agreement=ratio(votes['concordant'],votes['concordant']+votes['discordant']+votes['score_tie']))
    return dict(n=len(hands),avg=mean(h['quality'] for h in hands),vs_c1_texture=pairs(hands),
                normal_gaps=pairs([h for h in hands if h['label'] in NEG]))


def aggregate(examples):
    out={}
    frozen=json.loads(read(ROOT/'data/pilot_thresholds.json',
                       'b23d7c0bde191b042bfdd495f5a15063fbd17695853d3d6e531a0fa289004628',True))
    hands=handlist(examples,'all')
    out['historical']=historical(hands)
    out['count']={}
    for label in ('all',*sorted(POS|NEG|{UNKNOWN})):
        items=[h for h in hands if label=='all' or h['label']==label]
        counts=Counter(str(len(h['count']['tips'])) if h['count']['tips'] is not None else 'skip' for h in items)
        out['count'][label]=dict(n=len(items),gate=len(items)-counts['skip'],tips=dict(counts))
    if all('quality' in h for h in hands):
        out['quality']=quality(hands)
    out['split']={}
    with (ROOT/'output/threshold_metrics.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=None
        for split in SPLITS:
            subset=handlist(examples,split)
            rows=out['split'][split]={}
            for arm,default in DEFAULT.items():
                conservative=[h for h in subset if h['overlap']==0]
                row=rows[arm]={'default':measure(subset,arm,default),'pilot':measure(subset,arm,frozen[arm]),
                               'disjoint':measure(conservative,arm,default),'rank':curve(subset,arm)}
                d=Counter()
                for ex in examples:
                    if not in_split(ex['id'],split):
                        continue
                    for obj in [ex]+ex['hands']:
                        for b in obj['dets'].get(arm,[]):
                            if b['p']>default:
                                d[b['state']+('_flag' if b['c'] else '_normal')]+=1
                row['box_status']=dict(d)
                for method in ('default','pilot'):
                    s=row[method]
                    s['wilson95_recall']=interval(s['tp'],s['p'])
                    s['wilson95_fpr']=interval(s['fp'],s['n'])
                row['tasks']={}
                for task in sorted({h['id'].split('/')[0] for h in subset}):
                    subset_task=[h for h in subset if h['id'].split('/')[0]==task]
                    sub=measure(subset_task,arm,default,False)
                    row['tasks'][task]={k:sub[k] for k in ('p','n','u','tp','fp','found','unknown_alert')}
                for t in RULE['thresholds']:
                    entry=dict(split=split,method=arm,**measure(subset,arm,t,False))
                    if not writer:
                        writer=csv.DictWriter(f,fieldnames=list(entry))
                        writer.writeheader()
                    writer.writerow(entry)
    return out


if __name__=='__main__':
    examples=json.loads(read(ROOT/'output/all_joined.json'))
    summary=aggregate(examples)
    write(ROOT/'output/evaluation_summary.json',summary)
    print(summary['count'],summary.get('quality'))
    print('ranking: AP,AUROC,R@5/10/20% max')
    for arm,row in summary['split']['rest'].items():
        r=row['rank']
        print(arm,round(r['average_precision'],4),round(r['roc_auc'],4),r['best_at_fpr'])
