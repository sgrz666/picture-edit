"""Read-only check of U100 source IDs, target routing and reference detector boxes."""
from pathlib import Path
import sys
from argparse import Namespace

import cv2
import numpy as np
import torch
from PIL import Image

from paired_forty import PairData, cli, read, check, file_sha, write_json
from split_global import attach, KEYS
from src.pose_control.native_faceid.encoder import FaceIDFeatureCache, FrozenMultiLevelFaceIDEncoder
from src.pose_control.native_faceid.contracts import FaceIDConfig
from src.pose_control.qwen21_full.native_v91.conditions import prepare_faceid_condition
from src.pose_control.qwen21_full.native_v62.data import collate_native_full_v62
from src.pose_control.qwen21_full.native_rl.rewards import ImageRewardBank


class Locked(FaceIDFeatureCache):
    def save(self, **kwargs):
        raise RuntimeError("Cache miss")


def main(old,out):
    out.mkdir()
    run=read("../rl-direct-v1/output/segment-002/run.json")
    args=Namespace(**run["settings"])
    for k in ("config","models","pose_python","antelope_dir","faceid_cache_dir"):
        setattr(args,k,Path(getattr(args,k)))
    config,_=cli._settings(args)
    for p,h in run["evaluator_sha256"].items():
        if p.endswith(".onnx"):
            check(file_sha(Path(p))==h,p)
    data=PairData(config,out)
    encoder=FrozenMultiLevelFaceIDEncoder(antelope_dir=config.antelope_dir)
    bank=ImageRewardBank(args.models,pose=None)
    cache=Locked(config.faceid_cache_dir)
    cfg=FaceIDConfig.from_dict(run["identity"]["faceid_config"])
    for case,shard in [("grass","a"),("open","b"),("table","a"),("overlap","b"),("heart","d")]:
        folder=out/case
        folder.mkdir()
        key=KEYS[case]
        attach(data,config,key,folder)
        sample=data.sample(*key)
        b=collate_native_full_v62([sample])
        mask=torch.nn.functional.avg_pool2d(b["valid_image_mask"].float(),16).flatten(1)
        spec=data.conditions[key][1]
        cond=prepare_faceid_condition(b,spec,encoder=encoder,token_hw=sample["target_token_hw"],
             valid_mask=mask,config=cfg,cache=cache)
        f=cond.features
        w=cond.routing.person_weights[0]
        h,width=cond.routing.token_hw
        refs={}
        vectors=[]
        for name in ("src_image","tgt_image"):
            image=Image.open(old/shard/case/(name+".png")).convert("RGB")
            bgr=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)
            boxes,landmarks=bank.identity.det.detect(bgr)
            order=sorted(range(len(boxes)),key=lambda i:float(boxes[i][0]+boxes[i][2]))
            refs[name]=[boxes[i].tolist() for i in order]
            embeds=[]
            for i in order:
                crop=bank.identity.face_align.norm_crop(bgr,landmark=landmarks[i])
                v=bank.identity.recognition.get_feat(crop).flatten()
                embeds.append(v/np.linalg.norm(v))
            vectors.append(np.array(embeds))
        item=dict(key=key,valid=f.valid.tolist(),quality=f.quality.tolist(),status=f.metadata[0]["person_status"],
                  sources=b["local_condition_v4"].source_indices.tolist(),boxes=refs,token_hw=[h,width],
                  source_to_target=(vectors[0]@vectors[1].T).tolist(),overlap=int((w.gt(0).sum(0)>1).sum()),
                  active=(w>0).sum(1).tolist(),mass=w.sum(1).tolist(),
                  routing=[torch.where(p>0)[0].tolist() for p in w])
        print(case,{k:v for k,v in item.items() if k!="routing"},flush=True)
        write_json(folder/"check.json",item)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
