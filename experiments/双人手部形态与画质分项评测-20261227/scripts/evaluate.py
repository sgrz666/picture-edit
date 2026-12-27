"""Join after inference, never attach a missing or nearby box to the requested hand."""
import argparse
from collections import Counter
import csv
import json
from math import sqrt
from pathlib import Path
from inputs import ROOT, PILOT, expanded, require, read, write, sha

RULE_BYTES = read(ROOT/'data/protocol.json', '5f1dcc64f0349bb1f26bf6c49928303d3d8a81ee2b6f30a1b50aab3c5e8106e5',True)
RULE=json.loads(RULE_BYTES)
MATCH=RULE['match']
POS,NEG=map(set,(RULE['labels']['positive'],RULE['labels']['negative']))
UNKNOWN=RULE['labels']['unknown']
DEFAULT={k+v:.25 for k in ('space','bgr') for v in 'ABC'}
DEFAULT.update({k+v:.3232 for k in ('vb','rgb') for v in 'BC'})
PILOT_N={'pilot':16,'rest':64}
SPLITS=('pilot','all','rest','strict')


def ratio(a,b):
    return a/b if b else None


def iou(a,b):
    x,y,u,v=a
    l,t,r,d=b
    inter=max(0,min(u,r)-max(x,l))*max(0,min(v,d)-max(y,t))
    return inter/max((u-x)*(v-y)+(r-l)*(d-t)-inter,1.e-9)


def locate(row,hands):
    accepted={}
    seen=[]
    for det in sorted(row['det'],key=lambda d:-d['p']):
        b=det['xy']
        x,y=(b[0]+b[2])/2,(b[1]+b[3])/2
        pairs=[]
        for h in hands:
            r=h['box']
            overlap=iou(b,r)
            if r[0]<=x<r[2] and r[1]<=y<r[3] and overlap>=MATCH['min_iou']:
                pairs.append((overlap,h['slot']))
        pairs.sort(reverse=True)
        det.update(owner=None,state='outside',iou=pairs[0][0] if pairs else 0)
        if not pairs:
            continue
        if len(pairs)>1 and pairs[0][0]-pairs[1][0] < MATCH['ambiguous_delta']:
            det['state']='ambiguous'
            continue
        slot=pairs[0][1]
        if slot in accepted or any(iou(b,z)>=MATCH['duplicate_iou'] for z in seen):
            det['state']='duplicate'
            continue
        accepted[slot]=det
        seen.append(b)
        det.update(owner=slot,state='target' if row['slot'] in (None,slot) else 'other')
    return accepted


def readrows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]


def join(phase,extra=()):
    review=json.loads(read(ROOT/'data/review.json'))
    blind=json.loads(read(ROOT/'data'/f'{phase}.json',RULE[phase+'_sha256'],True))
    examples={a['id']:review[a['id']] for a in blind}
    require(len(examples)==PILOT_N[phase],'split')
    lookup={}
    for b in blind:
        ex=examples[b['id']]
        require(ex['sha']==b['png_sha256'] and b['wh']==ex['wh'],'wrong frame')
        ex['dets']={}
        for h,t in zip(ex['hands'],b['hands'],strict=True):
            require((h['slot'],h['box'],h['png'])==(t['region_id'],t['crop_xyxy'],t['png_sha256']),'hand order')
            h['dets']={}
            h['scores']={}
            h['id']=ex['id']
            h['expanded']=expanded(h['box'],ex['wh'])
            h['overlap']=max(iou(h['box'],other['box']) for other in ex['hands'] if other!=h)
            lookup[(ex['id'],h['slot'])]=h
    sig={}
    def check(row):
        id_,slot,view=row['id'],row['slot'],row['view']
        ex=examples[id_]
        h=None if slot is None else lookup[(id_,slot)]
        box=[0,0,*ex['wh']] if view=='A' else h['box' if view=='B' else 'expanded']
        require(row['box']==box and (view=='A')==(slot is None),'box binding')
        if view=='B':
            require(row['rgb']==h['rgb'],'ROI SHA')
        key=(id_,slot,view)
        require(row['rgb']==sig.setdefault(key,row['rgb']),'input pixel drift')
        return ex,h
    raw=[r for f in sorted((ROOT/'output').glob(f'hc_{phase}_*of*.jsonl')) for r in readrows(f)]
    require(len(raw)==len(examples)*18,'HC input count')
    for row in raw:
        ex,h=check(row)
        name=row['variant']+row['view']
        target=h or ex
        require(name not in target['dets'],'duplicate record')
        target['dets'][name]=row['det']
        selected=locate(row,ex['hands'])
        for hand in ([h] if h else ex['hands']):
            winner=selected.get(hand['slot'])
            hand['scores'][name]=[winner['c'],winner['p'],winner['iou']] if winner else None
    require(len(sig)==9*len(examples),'input coverage')
    for arm in ('vb',*extra):
        seen=set()
        for row in readrows(ROOT/'output'/f'{arm}_{phase}_scores.jsonl'):
            ex,h=check(row)
            k=(row['id'],row['slot'],row['view'])
            require(k not in seen and k in sig,'duplicate or unknown score')
            seen.add(k)
            if arm=='vb':
                for prefix,field in (('vb','cv'),('rgb','rgb_score')):
                    prob=row[field]
                    require(0<=prob<=1,'VBench probability')
                    h['scores'][prefix+row['view']]=[1,prob,None]
            elif arm=='count':
                h['count']={s:row[s] for s in ('ready','pad','tips')}
                require((row['ready']>=.5)==(row['tips'] is not None),'gate mismatch')
            elif arm=='deqa':
                h['quality']=row['quality']
        expect={k for k in sig if k[2] in ('BC' if arm=='vb' else 'B')}
        require(seen==expect,f'incomplete {arm}')
    for h in lookup.values():
        require(set(h['scores'])==set(DEFAULT),'missing arm')
    return list(examples.values())


def in_split(id_,split):
    task=id_.split('/')[0]
    return (split=='all' or (split=='pilot' and task in PILOT) or
            (split=='rest' and task not in PILOT) or
            (split=='strict' and task not in (*PILOT,'Task_009')))


def handlist(examples,split):
    return [h for ex in examples if in_split(ex['id'],split) for h in ex['hands']]


def measure(hands,arm,threshold,detail=True):
    counts=Counter()
    for h in hands:
        q=h['scores'][arm]
        lab=h['label']
        pos,neg=lab in POS,lab in NEG
        vb=arm.startswith(('vb','rgb'))
        hit=q is not None and (vb or q[1]>threshold)
        alarm=hit and q[0]==1 and q[1]>threshold
        counts['p' if pos else 'n' if neg else 'u']+=1
        if hit:
            counts['found']+=1
            counts['dp' if pos else 'dn' if neg else 'du']+=1
            counts['iou50']+=int(not vb and q[2]>=.5)
        if alarm:
            counts['tp' if pos else 'fp' if neg else 'ua']+=1
        if detail:
            counts[lab]+=1
            counts[lab+'_alert']+=int(alarm)
    p,n,u,tp,fp,dp,dn=(counts[k] for k in ('p','n','u','tp','fp','dp','dn'))
    summary=dict(threshold=threshold,p=p,n=n,u=u,tp=tp,fp=fp,fn=p-tp,tn=dn-fp,unknown_alert=counts['ua'],
                 neg_missing=n-dn,pos_missing=p-dp,found=counts['found'],covered=ratio(counts['found'],len(hands)),
                 iou50=None if vb else counts['iou50'],recall=ratio(tp,p),fpr=ratio(fp,n),
                 precision=ratio(tp,tp+fp),cond_recall=ratio(tp,dp),cond_fpr=ratio(fp,dn))
    if detail:
        summary['labels']={k:[counts[k+'_alert'],counts[k]] for k in sorted(POS|NEG|{UNKNOWN})}
    return summary


def calibrate(hands):
    frozen={}
    for k,default in DEFAULT.items():
        options=[measure(hands,k,t,False) for t in RULE['thresholds']]
        best=max((s for s in options if s['fpr']<=.05),
                 key=lambda s:(s['tp'],-s['fp'],-abs(s['threshold']-default)))
        frozen[k]=best['threshold']
    return frozen


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=['pilot','all'])
    cli.add_argument('--extra',nargs='*',default=[],choices=['count','deqa'])
    cli.add_argument('--tag',default=None)
    args=cli.parse_args()
    name=args.tag or args.stage
    examples=join('pilot',args.extra)
    frozen=calibrate(handlist(examples,'pilot'))
    splitlist=['pilot']
    lockpath=ROOT/'data/pilot_thresholds.json'
    if args.stage=='pilot' and not lockpath.exists():
        write(lockpath,frozen)
    else:
        require(frozen==json.loads(read(lockpath)), 'pilot threshold drift')
    if args.stage=='all':
        examples+=join('rest',args.extra)
        splitlist=SPLITS
    out={}
    for split in splitlist:
        hands=handlist(examples,split)
        out[split]={}
        for a,d in DEFAULT.items():
            one=measure(hands,a,d)
            two=measure(hands,a,frozen[a])
            out[split][a]={'default':one,'pilot':two}
            if split in ('pilot','rest','all'):
                print(split,a,'d',d,one['tp'],one['fp'],one['unknown_alert'],one['found'],'p',frozen[a],two['tp'],two['fp'])
    write(ROOT/'output'/f'{name}_summary.json',out)
    write(ROOT/'output'/f'{name}_joined.json',examples)


if __name__=='__main__':
    main()
