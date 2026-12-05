import json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from src.data.qwen21_union_dataset import build_pilot,_letterbox
from src.pose_control.qwen21_union.contracts import CanvasTransform
root=Path('/home/shangguanrz/project/pic-edit')
workspace=Path('/data/shangguanrz/pic-edit-experiments/qwen21_union_dataset_adaptation_v1')
t=time.time()
print('build started',flush=True)
import src.data.qwen21_union_dataset as provider
_original_hash=provider.sha256_image
_original_prepare=provider.prepare_record
progress={'hashes':0,'prepared':0}
def progress_hash(path):
    result=_original_hash(path)
    progress['hashes']+=1
    if progress['hashes']%1000==0:
        print('target pixel hashes',progress['hashes'],'seconds',round(time.time()-t,2),flush=True)
    return result
def progress_prepare(row,work):
    result=_original_prepare(row,work)
    progress['prepared']+=1
    if progress['prepared']%100==0:
        print('prepared conditions',progress['prepared'],'seconds',round(time.time()-t,2),flush=True)
    return result
provider.sha256_image=progress_hash
provider.prepare_record=progress_prepare
lock=build_pilot(root,workspace)
print('build complete',json.dumps(lock['counts']), 'seconds',round(time.time()-t,2),flush=True)
conditions=[]
supervision={}
for split in ('train','val','test'):
    conditions.extend(json.loads(line) for line in (workspace/'data'/f'{split}_conditions.jsonl').read_text().splitlines())
    supervision.update({r['sample_id']:r for r in [json.loads(line) for line in (workspace/'data'/f'{split}_supervision.jsonl').read_text().splitlines()]})
qa=workspace/'report/data_qa'
qa.mkdir(parents=True,exist_ok=False)
rows=[]
for dataset in ('iper','tiktok','hi4d','3dpw'):
    chosen=[row for row in conditions if row['dataset']==dataset][:2]
    for index,row in enumerate(chosen):
        truth=supervision[row['sample_id']]
        transform=CanvasTransform.from_dict(row['target_transform'])
        with Image.open(truth['target_rgb']) as image:
            target=_letterbox(image.convert('RGB'),transform,fill=(255,255,255))
        combined=Image.open(row['control_image']).convert('RGB')
        overlay=Image.blend(target,combined,.3)
        draw=ImageDraw.Draw(overlay)
        stats=[]
        for person,kp in zip(row['person_order'],truth['requested_keypoints']):
            payload=json.loads(Path(kp).read_text())
            for xy,valid in zip(payload['xy_canvas'],payload['valid']):
                if valid:
                    x,y=xy
                    draw.ellipse((x-1,y-1,x+1,y+1),fill=(0,255,0))
            stats.append({'person_index':person,'requested':sum(payload['requested']),'in_frame':sum(payload['in_frame']),'valid':sum(payload['valid'])})
        panels=[('source',Image.open(row['source_rgb']).convert('RGB'))]
        panels.extend((f'pose original person {person}',Image.open(path).convert('RGB')) for person,path in zip(row['person_order'],row['reference_pose_images']))
        panels.extend([('Union control',combined),('GT + control/keypoints (QA only)',overlay)])
        panel=Image.new('RGB',(512*len(panels),542),(255,255,255))
        draw=ImageDraw.Draw(panel)
        for column,(label,picture) in enumerate(panels):
            panel.paste(picture,(512*column,30))
            draw.text((512*column+8,8),label,fill=(0,0,0))
        output=qa/f'{dataset}_{index+1}_{row["sample_id"]}.png'
        panel.save(output)
        rows.append({'sample_id':row['sample_id'],'dataset':dataset,'source_original_wh':row['source_transform']['original_wh'],'target_original_wh':transform.original_wh,'target_resized_wh':transform.resized_wh,'target_offset_xy':transform.offset_xy,'person_order':row['person_order'],'provenance':row['provenance'],'keypoints':stats,'panel':str(output)})
(qa/'summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
(qa/'README.md').write_text('# 数据坐标检查\n\n8 张面板，每数据集 2 张；左侧 source，中间为人物参考 Pose 与 Union control，右侧为目标 RGB 与 control、数值关键点叠图。目标 RGB 只用于此检查与监督，不进入条件图像。\n\nsummary.json 记录原尺寸、实际 resize、补边偏移、人物原编号及 confidence>=0.25 请求点/画内点/有效点数量。Hi4D 按源 mask 左右重排；134 点不重复插 neck。3DPW 没有原生数值关键点，叠图仅使用现成 control，后续评估需要冻结 detector 并标明 GT RGB 估计姿态。\n\n正式名单在 data/lock.json；本检查不根据画面质量替换名单。\n',encoding='utf-8')
print('qa complete',len(rows),'panels',str(qa),flush=True)