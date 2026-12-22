"""Same group, same CLI. Change batch size, target cue or crop scale one at a time."""
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image

w = Path("/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-calibration-20261221/judge_1345_v2/treatment_20img/judge_workspace")
cli = "/data/shangguanrz/tools/glimmer-20261222/glimmer_codex_local.sh"
out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
manifest = json.loads((w/"manifest.json").read_text())
paths = {}
for board in manifest["roi_boards"].values():
    for cell in board:
        col = cell["column"]
        source = "references/source.png" if col=="SRC" else f"candidates/{col}/full.png"
        key = col+"_"+cell["region_id"].replace(":","_")
        crop = Image.open(w/source).convert("RGB").crop(cell["crop_xyxy"])
        assert hashlib.sha256(crop.tobytes()).hexdigest()==cell["crop_sha256"]
        for scale in (1,8):
            name = hashlib.sha256(f"{key}/{scale}".encode()).hexdigest()[:16]+".png"
            crop.resize((crop.width*scale,crop.height*scale), Image.Resampling.NEAREST).save(out/name)
            paths[key,scale] = str(out/name)

hand = """只检查每张附图中央从腕部连出的那一只手。忽略边缘的手，不调用工具。{cue}
先由左至右逐根追踪指尖，数清晰分离且向上伸出的长指尖，排除短侧拇指、掌前弯指和背景。看不清给null。伸指数不等于手指总数。
再看弯曲指、指掌连接、手腕有无粘连、折断、异常变细、缺损或糊成团。姿势本身不扣结构分。0完全错误，1严重损坏，2明显缺陷，3轻微偏差，4自然无明显缺陷。无法辨认给null。不能把不可见当作正常。
只输出JSON数组，严格按附件顺序每图一项，只有一张也用数组。每项有四个键，index是从1开始的附件序号，count是长指尖数整数或null，score是结构整数分或null，evidence是各指尖位置和结构依据的简短中文。"""
face = """只查看两张附件，不调用工具。第一张是匹配的源脸，第二张为候选。评价第二张。先对比可辨认的稳定特征，再看候选的五官结构和细节。identity看眼距、鼻形、下颌等稳定身份特征；structure看五官位置、眼口和轮廓；detail看纹理、伪影与清晰度。角度、表情、光照变化本身不扣身份分。不要猜测模糊区，无法可靠评估的属性给null。
4自然无明显缺陷，3轻微偏差，2明显缺陷，1严重损坏，0确认缺失或完全错误。只输出JSON对象，键score、identity、structure、detail分别为候选脸总分、身份、结构、细节的0至4整数或null，另有evidence键，简短中文逐项说明可见依据。"""
jobs=[]
for person in ('p1','p2'):
    for side in ('left','right'):
        keys=[f"C{i:02}_{person}_{side}_hand" for i in range(1,9)]
        random.Random(person+side).shuffle(keys)
        for mode in ('eight','hint','native','one'):
            prompt=hand.format(cue="目标动作是双指V手势，请报告实际看到的形状。" if mode=='hint' else "未指定动作，请报告实际看到的形状。")
            for group in ([[k] for k in keys] if mode=='one' else [keys]):
                jobs.append((mode,group,1 if mode=='native' else 8,prompt))
    for i in range(1,9):
        jobs.append(('face',[f'SRC_{person}_face',f'C{i:02}_{person}_face'],8,face))
random.Random(1345).shuffle(jobs)
(out/'jobs.json').write_text(json.dumps(jobs,ensure_ascii=False))
for i,(mode,keys,scale,prompt) in enumerate(jobs):
    dest=out/f'{i:02}.txt'
    args=['bash',cli,'-o',str(dest)]
    for k in keys:
        args+=['-i',paths[k,scale]]
    start=time.monotonic()
    with (out/f'{i:02}.log').open('x') as log:
        ret=subprocess.run(args+['--',prompt],stdout=log,stderr=subprocess.STDOUT,timeout=400)
    print(i,mode,ret.returncode,round(time.monotonic()-start,1),flush=True)
