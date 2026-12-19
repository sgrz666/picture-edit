"""Offline only: reconstruct frozen reference and target latents, never run diffusion."""
import sys
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from diffusers import AutoencoderKLQwenImage21, QwenImage21Pipeline
from diffusers.image_processor import VaeImageProcessor
from paired_forty import check, read, write_json, verify, file_sha
from rollout_u100 import ImageRewardBank


@torch.inference_mode()
def main(old,root):
    out=root/"vae-check"
    out.mkdir()
    lock=read(old/"a/lock.json")
    files=[f for f in lock["policy"]["model_files"] if "/vae/" in f["path"]]
    for f in files:
        verify(f)
    for p,h in lock["evaluators"].items():
        if p.endswith(".onnx"):
            check(file_sha(Path(p))==h,p)
    idx=read(verify(lock["policy"]["cache_identity"])["path"])["entries"]
    vae=AutoencoderKLQwenImage21.from_pretrained(str(Path(files[0]["path"]).parent),
        torch_dtype=torch.bfloat16,local_files_only=True).eval().to("cuda")
    processor=VaeImageProcessor(vae_scale_factor=16,vae_latent_channels=64)
    bank=ImageRewardBank(Path("/home/shangguanrz/project/pic-edit/models"),pose=None)
    for case,shard in [("grass","a"),("overlap","b"),("table","a"),("open","b"),("heart","d")]:
        folder=old/shard/case
        info=read(folder/"target.json")
        entry=idx[info["key"][0]+chr(0)+info["pair"]]
        check(entry["condition_sha256"]==info["condition"]["sha256"],"condition")
        pair=torch.load(verify(entry["file"])["path"],weights_only=True,map_location="cpu")
        refs=read(root/"inputs"/case/"check.json")
        result={"cache":entry["file"],"vae":files}
        for role,key in [("src_image","source"),("tgt_image","target")]:
            im=Image.open(folder/(role+".png")).convert("RGB")
            latent=pair[key+"_latent"].to("cuda")
            z=QwenImage21Pipeline._unpack_latents(latent,im.height,im.width,16).to(vae.dtype)
            mean=torch.tensor(vae.config.latents_mean,device=z.device,dtype=z.dtype).view(1,64,1,1,1)
            std=torch.tensor(vae.config.latents_std,device=z.device,dtype=z.dtype).view(1,64,1,1,1)
            image=processor.postprocess(vae.decode(z*std+mean,return_dict=False)[0][:,:,0],output_type="pil")[0].convert("RGB")
            path=out/(case+"-"+key+".png")
            image.save(path)
            boxes=[np.asarray(box[:4]) for box in refs["boxes"][role]]
            check(len(boxes)==2,"expected two reference faces")
            reference=bank._faces(im,boxes)
            actual=bank._faces(image,boxes)
            result[key]=dict(sha256=file_sha(path),cos=[float(a@b) if a is not None and b is not None else None
                                for a,b in zip(reference,actual)])
            print(case,key,result[key]["cos"],flush=True)
        write_json(out/(case+".json"),result)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
