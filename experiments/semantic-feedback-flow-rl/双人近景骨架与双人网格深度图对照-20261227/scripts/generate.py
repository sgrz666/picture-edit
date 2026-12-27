import hashlib, json, math, sys, time
from pathlib import Path
import torch
from PIL import Image
from diffusers import QwenImage21Pipeline
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

root=Path(__file__).resolve().parents[1]
run=root/'output'/sys.argv[1]
run.mkdir(exist_ok=False)
base=Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1')
rl=root.parent/'group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z'
cfg=json.loads((rl/'plan.json').read_text())['config']
pin=hashlib.sha256(Path(cfg['base_sha256_file']).read_bytes()).hexdigest()
assert pin==cfg['base_manifest_sha256']=='12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139'
assert str(base)==cfg['model_path'] and (root/'logs/base.log').read_text().splitlines()[-1]=='verified'
torch.set_grad_enabled(False)
pipe=QwenImage21Pipeline.from_pretrained(base,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
plan=root/'data'/sys.argv[2]
for _ in range(900):
    if plan.exists():
        break
    time.sleep(1)
tasks=json.loads(plan.read_text())
for seed in [20261214,20261215]:
    for case in tasks:
        d=root/'data'/case
        meta=json.loads((d/'case.json').read_text())
        dest=run/case
        dest.mkdir(exist_ok=True)
        for label,control in [('1_骨架','pose'),('2_网格深度','depth')]:
            if control=='pose' and meta['reuse']:
                continue
            images=[]
            for key in ('source',control):
                f=d/(key+'.png')
                assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['hashes'][key]
                images.append(Image.open(f).convert('RGB'))
            w,h=images[0].size
            res=round(math.sqrt(w*h))
            assert images[1].size==(w,h)==calculate_dimensions(res**2,w/h)[:2]
            destfile=dest/f'{label}_{seed}.png'
            print(destfile,flush=True)
            result=pipe(prompt=meta['prompt'],image=images,width=w,height=h,
                        output_resolution=res,num_inference_steps=40,true_cfg_scale=1.,
                        generator=torch.Generator('cuda').manual_seed(seed))
            im=result.images[0]
            assert im.size==(w,h)
            im.convert('RGB').crop(meta['rect']).save(destfile)
            print(hashlib.sha256(destfile.read_bytes()).hexdigest(),flush=True)
