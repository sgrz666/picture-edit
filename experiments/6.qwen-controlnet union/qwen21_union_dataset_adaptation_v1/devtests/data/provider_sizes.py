from pathlib import Path
from PIL import Image
from src.data.qwen21_union_dataset import read_records
p=Path('/home/shangguanrz/project/pic-edit')
for dataset in ('iper','tiktok','hi4d','3dpw'):
    row=read_records(p,datasets=(dataset,),splits=('test',))[0]
    result={}
    for key in ('source_rgb','target_rgb','control_image'):
        if row.get(key):
            with Image.open(row[key]) as image:
                result[key]=image.size
    print(dataset,result,flush=True)