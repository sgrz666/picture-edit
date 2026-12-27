"""Run from experiment root. Pass an unused output directory."""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from diffusers import QwenImage21Pipeline
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

root = Path(__file__).resolve().parents[1]
rl = root.parent / 'group-semantic-reward-rl/gpu1-forty-helium-r15-20261219T1030Z'
base = Path('/data/shangguanrz/pic-edit-models/Qwen-Image-2.1')
depth = root / 'data/dav2test27'
out = root / 'output' / sys.argv[1]
out.mkdir(exist_ok=False)
torch.set_grad_enabled(False)


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


cfg = read(rl / 'plan.json')['config']
pin = Path(cfg['base_sha256_file'])
assert sha(pin) == cfg['base_manifest_sha256'] == '12075ae6ef2eed213190c27893db7816893dcc409ba2094a6bd6b8a90db51139'
assert sorted(pin.read_text().splitlines()) == sorted((root/'data/base.sha256').read_text().splitlines())
assert sha(depth/'model.safetensors') == '3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70'
proc = AutoImageProcessor.from_pretrained(depth, use_fast=False)
net = AutoModelForDepthEstimation.from_pretrained(depth).eval().cuda()
cases = []
for case in ['1291', '1410']:
    group, = (rl/'eval-40/groups').glob(f'*_{case}_*')
    cond = rl/'conditions'/group.name
    m, j = read(cond/'manifest.json'), read(group/'metrics.json')
    assert m['pose_backend'] == 'sdpose' and m['manifest_sha256'] == j['manifest_sha256']
    g = m['groups'][0]
    assert group.name == g['group_id'] == j['group_id']
    d = out/case
    d.mkdir()
    files = {}
    for key in ['source','pose','target','u16']:
        path = group/'u16.png' if key == 'u16' else cond/(key+'.png')
        ref = j['arms']['u16']['image'] if key == 'u16' else g[key]
        assert sha(path) == ref['sha256']
        files[key] = str(path)
    a, pose, b = [Image.open(files[k]).convert('RGB') for k in ['source','pose','target']]
    w,h = a.size
    rect = tuple(m['canvas']['target']['valid_rect'])
    assert rect == tuple(m['canvas']['source']['valid_rect']) and rect[:2] == (0,0)
    assert a.size == pose.size == b.size and (w%32,h%32) == (0,0)
    assert calculate_dimensions(round(math.sqrt(w*h))**2,w/h)[:2] == (w,h)
    pred = net(**proc(images=b.crop(rect),return_tensors='pt').to('cuda')).predicted_depth
    x = torch.nn.functional.interpolate(pred[:,None],size=rect[2:][::-1],mode='bicubic',align_corners=False)[0,0]
    assert torch.isfinite(x).all() and x.max() > x.min()
    gray = ((x-x.min())*255/(x.max()-x.min())).round().byte().cpu().numpy()
    dep = Image.fromarray(np.pad(gray,((0,h-rect[3]),(0,w-rect[2])),mode='edge')).convert('RGB')
    dep.save(d/'depth.png')
    old = j['original_prompt']
    assert old.count('skeleton') == 2
    prompt = old.replace('Follow the skeleton', 'Use <image2> only for pose. If it shows a colored skeleton, follow its joints. If it shows a grayscale depth map, brighter means closer and darker means farther. Follow the depicted pose').replace('Keep the skeleton invisible','Keep the control map invisible')
    meta = dict(group=group.name, files=files, prompt=prompt, original=old, rect=rect,
                base=sha(pin), depth_sha=sha(d/'depth.png'), manifest=m['manifest_sha256'])
    (d/'case.json').write_text(json.dumps(meta,indent=2))
    cases.append((d,a,pose,dep,prompt,rect))
    print(case,rect,flush=True)
del net, pred, x
torch.cuda.empty_cache()
pipe = QwenImage21Pipeline.from_pretrained(base,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
for seed in [20261214,20261215]:
    for d,a,pose,dep,prompt,rect in cases:
        w,h = a.size
        for label,control in [('1_骨架',pose),('2_深度',dep)]:
            path = d/f'{label}_{seed}.png'
            print(path,flush=True)
            result = pipe(prompt=prompt,image=[a,control],width=w,height=h,
                          output_resolution=round(math.sqrt(w*h)),num_inference_steps=40,
                          true_cfg_scale=1.0,generator=torch.Generator('cuda').manual_seed(seed))
            assert result.images[0].size == (w,h)
            result.images[0].convert('RGB').crop(rect).save(path)
            print(sha(path),flush=True)
