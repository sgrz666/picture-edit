"""Check the release against all locked input records and write reproducible hashes."""
import json
from inputs import ROOT,HC,read,write,sha,require
from evaluate import RULE, readrows

def main():
    names=['data/models.lock.json','data/protocol.json','data/pilot_thresholds.json','data/review.json',
           'output/checks.json','output/hand_scores.csv','output/threshold_metrics.csv','output/evaluation_summary.json']
    for phase,frames,stride in [('pilot',16,2),('rest',64,4)]:
        read(ROOT/'data'/f'{phase}.json',RULE[phase+'_sha256'],True)
        names.append(f'data/{phase}.json')
        for arm,expected in [('count',4),('vb',8),('deqa',4)]:
            key=f'output/{arm}_{phase}_scores.jsonl'
            require(len(readrows(ROOT/key))==frames*expected,key)
            names.append(key)
        for k in range(stride):
            key=f'output/hc_{phase}_{k}of{stride}.jsonl'
            require(len(readrows(ROOT/key))==frames*18//stride,key)
            names.append(key)
    summary=json.loads(read(ROOT/'output/evaluation_summary.json'))
    for split,record in summary['split'].items():
        for arm,values in record.items():
            s=values['default']
            total=sum(t['p']+t['n']+t['u'] for t in values['tasks'].values())
            require(total==s['p']+s['n']+s['u'],'task count')
            require(s['tp']+s['fn']==s['p'] and s['fp']+s['tn']+s['neg_missing']==s['n'],'confusion')
    require(len(read(ROOT/'output/hand_scores.csv').splitlines())==321,'per-hand export')
    require(len(read(ROOT/'output/threshold_metrics.csv').splitlines())==721,'curve export')
    paths={key:sha(read(ROOT/key)) for key in sorted(names)}
    write(ROOT/'output/release_sha256.json',paths)
    print(len(paths),'files verified')

if __name__=='__main__':
    main()
