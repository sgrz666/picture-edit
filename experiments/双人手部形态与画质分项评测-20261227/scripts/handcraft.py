"""Full frame / ROI / expanded ROI. Keep both Space channel order and BGR control."""
import argparse
import json
import os
from pathlib import Path
import time
from inputs import ROOT, HC, HC_SHA, batches, read, require, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['pilot','rest'])
    p.add_argument('--offset', default=0, type=int)
    p.add_argument('--stride', default=1, type=int)
    args = p.parse_args()
    tag = f'hc_{args.phase}_{args.offset}of{args.stride}'
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'logs'/tag)
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    lock = json.loads(read(HC/'data/model.lock.json'))
    path = Path(lock['weight_path'])
    read(path, HC_SHA)
    require(lock['weight_sha256'] == HC_SHA and torch.__version__ == '2.0.1+cpu'
            and ultralytics.__version__ == '8.0.180', 'environment')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = YOLO(str(path),task='detect')
    require({str(k):v for k,v in model.names.items()} == lock['checkpoint_class_names'], 'classes')
    start = time.monotonic()
    total = 0
    with (ROOT/'output'/f'{tag}.jsonl').open('x', encoding='utf8') as out:
        for i, (rec, im) in enumerate(batches(args.phase)):
            if (i//9) % args.stride != args.offset:
                continue
            rgb = np.asarray(im)
            for variant, arr in [('space',rgb.copy()),('bgr',np.ascontiguousarray(rgb[...,::-1]))]:
                t0 = time.monotonic()
                result, = model.predict(arr, conf=.01, device='cpu', verbose=False, save=False)
                require(tuple(result.orig_shape) == (im.height,im.width), 'canvas')
                for k,v in lock['low_confidence_effective_args'].items():
                    require(getattr(model.predictor.args,k,None) == v, k)
                ds = []
                for x,y,u,v,prob,cls in result.boxes.data.cpu().tolist():
                    require(0<=x<=u<=im.width and 0<=y<=v<=im.height and 0.01<prob<=1 and cls in (0,1), 'box')
                    ox,oy=rec['box'][:2]
                    ds.append(dict(local=[x,y,u,v], xy=[x+ox,y+oy,u+ox,v+oy], p=prob, c=int(cls)))
                row = dict(**rec, variant=variant, det=ds, ms=round((time.monotonic()-t0)*1000,2))
                print(json.dumps(row,allow_nan=False),file=out,flush=True)
                total += 1
            if (i+1)%9==0:
                print(tag,rec['id'],total,round(time.monotonic()-start,2),flush=True)
    print('complete',tag,total,sha((ROOT/'output'/f'{tag}.jsonl').read_bytes()))


if __name__ == '__main__':
    main()
