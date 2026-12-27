"""Per-slot export, input validation and sensitivity checks. Images stay offline."""
from collections import Counter
import json
import csv
import math
from pathlib import Path
from PIL import Image
from evaluate import (ROOT, DEFAULT, POS, NEG, UNKNOWN, handlist, read, write, sha, in_split, require,
                      measure, SPLITS, PILOT)
from inputs import HC, MANIFEST_SHA
from metrics import risk


def verify_images(examples):
    manifest=json.loads(read(HC/'data/input_manifest.json', MANIFEST_SHA, True))
    meta={x['task_id']:x for x in manifest['tasks']}
    images=ROOT/'report'
    expected={}
    for ex in examples:
        t=meta[ex['id'].split('/')[0]]
        for k,v in t['review_only_assets'].items():
            if ex['refs'][k]:
                read(images/ex['refs'][k],v['sha256'])
            else:
                require(not v.get('path') and k=='target_gt_b','unexpected missing asset')
        read(images/ex['pic'],ex['sha'])
        full=Image.open(images/ex['pic']).convert('RGB')
        require(list(full.size)==ex['wh'],'original size')
        expected[ex['id'],None,'A']=sha(full.tobytes())
        for h in ex['hands']:
            for kind,view in [('box','B'),('expanded','C')]:
                expected[ex['id'],h['slot'],view]=sha(full.crop(h[kind]).tobytes())
            require(h['rgb']==expected[ex['id'],h['slot'],'B'],'board crop drift')
    n=0
    for path in list((ROOT/'output').glob('hc_*of*.jsonl'))+list((ROOT/'output').glob('*_scores.jsonl')):
        for line in path.read_bytes().splitlines():
            r=json.loads(line)
            require(expected[r['id'],r['slot'],r['view']]==r['rgb'],'input sha binding')
            for det in r.get('det',[]):
                x,y=r['box'][:2]
                require(det['xy']==[t+d for t,d in zip(det['local'],(x,y,x,y))],'bad translation')
            n+=1
    return n


def extras(examples):
    hands=handlist(examples,'all')
    result={'inference_rows':verify_images(examples)}
    for split in SPLITS:
        frames=[f for f in examples if in_split(f['id'],split)]
        frame_counts=Counter('positive' if any(h['label'] in POS for h in ex['hands']) else
            'unknown' if any(h['label']==UNKNOWN for h in ex['hands']) else 'all_clear' for ex in frames)
        hs=handlist(examples,split)
        unscreened=Counter()
        for h in hs:
            for base in ('space','bgr'):
                if h['label'] in POS:
                    for view in 'BC':
                        ds=h['dets'][base+view]
                        unscreened[base+view]+=int(any(b['c']==1 and b['p']>.25 for b in ds))
        result[split]=dict(frames=frame_counts,overlap50=sum(h['overlap']>=.5 for h in hs),
            any_box_in_positive_crop=unscreened,all_alerts_on_positives={
                a:[f"{h['id']}/{h['slot']}" for h in hs if h['label'] in POS and risk(h,a)>t]
                for a,t in DEFAULT.items()})
    return result


def export(hands):
    with (ROOT/'output/hand_scores.csv').open('x',encoding='utf-8-sig',newline='') as file:
        writer=None
        for h in hands:
            t=h['count']['tips']
            g=h.get('gem',{})
            row=dict(task_candidate=h['id'],slot=h['slot'],pilot=in_split(h['id'],'pilot'),label=h['label'],
                     overlap=h['overlap'],ready=h['count']['ready'],tip_count=None if t is None else len(t),
                     quality=h.get('quality'),v2=h.get('v2',{}).get('defect_type'),
                     old_c1_fusion=g.get('diagnosis',{}).get('fused_or_merged'),
                     old_c1_texture=(((g.get('attributes_raw') or {}).get('texture') or {}).get('score')))
            for arm,d in DEFAULT.items():
                q=h['scores'][arm]
                if arm.startswith(('vb','rgb')):
                    row[arm+'_anomaly']=q[1]
                else:
                    row[arm+'_cls']=None if not q else q[0]
                    row[arm+'_conf']=None if not q else q[1]
                    row[arm+'_iou']=None if not q else q[2]
                row[arm+'_default']='no_match' if not q or (q[2]!=None and q[1]<=d) else 'alarm' if risk(h,arm)>d else 'no_alarm'
            if not writer:
                writer=csv.DictWriter(file,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__=='__main__':
    examples=json.loads(read(ROOT/'output/all_joined.json'))
    stats=extras(examples)
    print(stats['inference_rows'],stats['all']['frames'],stats['all']['any_box_in_positive_crop'])
    write(ROOT/'output/checks.json',stats)
    export(handlist(examples,'all'))
