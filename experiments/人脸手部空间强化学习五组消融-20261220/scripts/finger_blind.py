"""Single-image Codex CLI replay of the 32 fixed hand crops, with no target hint."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image

workspace = Path("/data/shangguanrz/pic-edit-experiments/RL/人脸手部空间强化学习五组消融-20261220/phase1-calibration-20261221/judge_1345_v2/treatment_20img/judge_workspace")
cli = "/data/shangguanrz/tools/glimmer-20261222/glimmer_codex_local.sh"
out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
prompt = """你是图像质检员。只看附件中央从腕部连出的这一只手，忽略边缘其他手。不要调用工具。没有指定动作，也不要猜意图。
先沿手掌向上逐一追踪独立伸出的长指轮廓，从画面左到右写出各指尖位置或朝向，再数有几个清晰分离的向上长指尖。排除短侧拇指、掌前弯曲指、袖口和背景。重叠不能可靠分开时数目给null。只报告可见轮廓，不能由伸指数推断总指数量。
再描述弯曲指、掌部与腕部是否有可辨认的畸形或糊成团。结构质量0完全错误，1严重损坏，2明显缺陷，3轻微偏差，4自然无明显缺陷。姿势本身不扣结构分；模糊到不能确认结构时填null。禁止把看不见说成正常。
只输出一个 JSON 对象，键 tips 为简短中文指尖位置描述，count 为向上长指尖数量整数或null，evidence 为简短中文结构依据，score 为结构整数分或null。"""
(out/'prompt.txt').write_text(prompt)
m = json.loads((workspace/'manifest.json').read_text())
index = {}
for i, cell in enumerate(m['roi_boards']['hand_roi_board.png']):
    name = cell['column']+'_'+cell['region_id'].replace(':','_')
    raw = Image.open(workspace/'candidates'/cell['column']/'full.png').convert('RGB').crop(cell['crop_xyxy'])
    assert hashlib.sha256(raw.tobytes()).hexdigest()==cell['crop_sha256']
    path = out/(hashlib.sha256(name.encode()).hexdigest()[:12]+'.png')
    raw.resize((raw.width*8,raw.height*8),Image.Resampling.NEAREST).save(path)
    index[name]=dict(file=path.name, size=raw.size,sha=cell['crop_sha256'])
assert len(index)==32
(out/'index.json').write_text(json.dumps(index,indent=2))
for name,item in sorted(index.items(),key=lambda kv:kv[1]['file']):
    start=time.monotonic()
    result=out/(name+'.txt')
    with (out/(name+'.log')).open('x') as log:
        proc=subprocess.run(['bash',cli,'-i',str(out/item['file']),'-o',str(result),'--',prompt],
                            stdout=log,stderr=subprocess.STDOUT,timeout=240)
    print(name,proc.returncode,round(time.monotonic()-start,2),flush=True)
