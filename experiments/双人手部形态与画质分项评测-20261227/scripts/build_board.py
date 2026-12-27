"""Build a local, network-free report. Full-resolution originals remain external to the HTML."""
from inputs import read,sha,ROOT,require
import argparse
import json
from pathlib import Path
import zipfile


def encode(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')


def build(name,source='all',snapshot=None,bundle=False):
    report=ROOT/'report'
    dst=report/(name+'.html')
    template=read(ROOT/'scripts/board.html').decode()
    data=json.loads(read(ROOT/'output'/f'{source}_joined.json'))
    frozen=json.loads(read(ROOT/'data/pilot_thresholds.json'))
    stats=json.loads(read(snapshot or ROOT/'output/evaluation_summary.json'))
    files={e['pic']:e['sha'] for e in data}
    for e in data:
        for f in e['refs'].values():
            if f:files.setdefault(f,None)
    for f,d in files.items():
        read(report/f,d)
    page=template.replace('__FRAMES__',encode(data)).replace('__FROZEN__',encode(frozen)).replace(
        '__SUMMARY__',encode(stats)).replace('__JS__',read(ROOT/'scripts/board.js').decode())
    with dst.open('x',encoding='utf8',newline='\n') as out:
        out.write(page)
    print(dst.name,len(data),len(files),sha(dst.read_bytes()))
    if bundle:
        package=report/(name+'.zip')
        with zipfile.ZipFile(package,'x') as z:
            z.write(dst,dst.name,compress_type=zipfile.ZIP_DEFLATED)
            for f in sorted(files):
                z.write(report/f,f)
            for f in ('threshold_metrics.csv','evaluation_summary.json','hand_scores.csv'):
                z.write(ROOT/'output'/f,f,compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(package) as z:
            require(z.testzip() is None,'zip integrity')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('name')
    a.add_argument('--bundle',action='store_true')
    args=a.parse_args()
    build(args.name,bundle=args.bundle)
