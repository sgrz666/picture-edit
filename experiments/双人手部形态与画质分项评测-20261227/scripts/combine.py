"""Exploratory agreement of two primary default alarms on already scored slots."""
import json
from evaluate import ROOT,DEFAULT,POS,NEG,UNKNOWN,SPLITS,handlist,read,write

def alarm(h,arm):
    s=h['scores'][arm]
    return bool(s and s[0]==1 and s[1]>DEFAULT[arm])

if __name__=='__main__':
    frames=json.loads(read(ROOT/'output/all_joined.json'))
    rows={}
    for split in SPLITS:
        hands=handlist(frames,split)
        rows[split]={}
        for logic in (any,all):
            selected=[h for h in hands if logic(alarm(h,a) for a in ('spaceA','vbB'))]
            rows[split][logic.__name__]={k:[sum(h['label'] in labs for h in batch) for batch in (selected,hands)]
                for k,labs in [('positive',POS),('negative',NEG),('unknown',{UNKNOWN})]}
    print(rows['all'],rows['rest'])
    write(ROOT/'output/combination.json',rows)
