"""Inference on locked crops, without prompts, reference labels or network calls."""
import argparse
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from assets import ROOT, checked, LOCK
from inputs import batches, read, require, sha

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', YOLO_AUTOINSTALL='false',
                  YOLO_CONFIG_DIR=str(ROOT/'logs/yolo-settings'), YOLO_OFFLINE='true',
                  HF_MODULES_CACHE=str(ROOT/'runtime/modules'))
import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms as T

VIT_SHA = '4975482aa96912f4e62794145fcd34145dd162bb5545a35abcef79690072a1a8'
NORMALIZE = T.Normalize((.485,.456,.406),(.229,.224,.225))


def vbench():
    model_dir=checked('VBenchHand')
    src=ROOT/'data/vision_transformer.py'
    read(src,VIT_SHA)
    spec=importlib.util.spec_from_file_location('vision_transformer',src)
    vit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vit)
    m=vit.VisionTransformer(img_size=224,patch_size=16,num_classes=2,embed_dim=768,
         depth=12,num_heads=12,mlp_ratio=4,qkv_bias=True,drop_path_rate=.1,
         norm_layer=partial(torch.nn.LayerNorm,eps=1e-6),init_values=.1,
         use_abs_pos_emb=False,use_rel_pos_bias=True,use_shared_rel_pos_bias=False,
         use_mean_pooling=True)
    ck=torch.load(model_dir/'Human_Anatomy/anomaly_detector/hand.pth',map_location='cpu',
                  weights_only=True)
    print('VBench strict',m.load_state_dict(ck['model'], strict=True), flush=True)
    m.eval().cuda()
    transform=T.Compose([T.Resize(256,interpolation=T.InterpolationMode.BICUBIC),
                         T.CenterCrop(224),T.ToTensor(),NORMALIZE])

    def score(items):
        ret=[]
        for key in ['cv','rgb']:
            ims=[Image.fromarray(np.asarray(im)[:,:,::-1]) if key=='cv' else im for im in items]
            tensor=torch.stack([transform(im) for im in ims]).cuda()
            ret.append(m(tensor).softmax(1)[:,0].tolist())
        return [dict(cv=x,rgb_score=y) for x,y in zip(*ret,strict=True)]
    return score


def counting():
    import timm
    from ultralytics import YOLO
    q=checked('CountHalluQ')/'model.pth'
    y=checked('CountHalluY')/'model.pt'
    m=timm.create_model('maxvit_small_tf_224',pretrained=False,num_classes=2)
    print('CountHallu strict',m.load_state_dict(torch.load(q,map_location='cpu',weights_only=True),strict=True))
    m.eval().cuda()
    det=YOLO(str(y),task='detect')
    print('YOLO metadata',det.names,det.ckpt.get('version'),det.model.yaml.get('yaml_file'),flush=True)
    require(set(det.names)=={0} and 'finger' in det.names[0].lower(),'finger class')
    transform=T.Compose([T.Resize(224),T.ToTensor(),NORMALIZE])
    def score(items):
        imgs=[ImageOps.pad(im,(max(im.size),)*2,color=(124,116,104)) if im.width!=im.height else im for im in items]
        x=torch.stack([transform(im) for im in imgs]).cuda()
        probs=m(x).softmax(1)[:,1].tolist()
        rows=[dict(ready=p,pad=im.size!=i.size,tips=None) for im,i,p in zip(items,imgs,probs,strict=True)]
        for im,row in zip(items,rows,strict=True):
            if row['ready']<.5:
                continue
            result,=det.predict(im,imgsz=640,conf=.25,iou=.1,save=False,device=0,verbose=False)
            row['tips']=[]
            for x,y,u,v,p,cls in result.boxes.data.cpu().tolist():
                require(cls==0 and 0<=x<=u<=im.width and 0<=y<=v<=im.height,'fingertip bounds')
                row['tips'].append(dict(local=[x,y,u,v],p=p))
        return rows
    return score


def deqa():
    sys.path.insert(0,str(ROOT/'runtime/deqa'))
    import transformers
    require(transformers.__version__=='4.36.2','isolated transformers')
    path=checked('DeQA')
    m,info=transformers.AutoModelForCausalLM.from_pretrained(
        str(path),trust_remote_code=True,torch_dtype=torch.float16,device_map={'':0},
        attn_implementation='eager',use_safetensors=True,local_files_only=True,output_loading_info=True)
    print('DeQA load',info,flush=True)
    require(not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')),
            'DeQA weight mismatch')
    m.eval()
    require(not m.model._use_sdpa, 'DeQA requires eager attention')
    def score(items):
        scores=m.score(items).float().cpu().tolist()
        require(all(1-1e-3<=x<=5+1e-3 for x in scores),'quality scores')
        return [dict(quality=x) for x in scores]
    return score


@torch.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['vb','count','deqa'])
    p.add_argument('phase',choices=['pilot','rest'])
    p.add_argument('--batch',type=int,default=16)
    args=p.parse_args()
    torch.set_num_threads(4)
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'select a single GPU')
    print(torch.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info(),flush=True)
    predictor={'vb':vbench,'count':counting,'deqa':deqa}[args.model]()
    output=ROOT/'output'/f'{args.model}_{args.phase}_scores.jsonl'
    views='BC' if args.model=='vb' else 'B'
    inputs=iter(batches(args.phase, views))
    from itertools import islice
    total=0
    while batch:=list(islice(inputs,args.batch)):
        rows,images=zip(*batch)
        t=time.monotonic()
        results=predictor(list(images))
        ms=1000*(time.monotonic()-t)
        if total==0:
            print('first',str(results[0])[:250],flush=True)
        with output.open('x' if total==0 else 'a',encoding='utf8') as f:
            for row,result in zip(rows,results,strict=True):
                print(json.dumps(dict(**row,**result,batch_avg_ms=ms/len(batch)),allow_nan=False),file=f)
        total+=len(batch)
        print(args.model,args.phase,total,round(ms,2),flush=True)
    require(total==(64 if args.phase=='pilot' else 256)*len(views),'coverage')
    print('complete',total,sha(output.read_bytes()),torch.cuda.max_memory_allocated())


if __name__=='__main__':
    run()
