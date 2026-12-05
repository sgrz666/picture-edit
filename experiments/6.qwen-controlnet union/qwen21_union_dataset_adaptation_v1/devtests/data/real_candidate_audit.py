import json,time
from pathlib import Path
from src.data.qwen21_union_dataset import read_records,select_pilot
root=Path('/home/shangguanrz/project/pic-edit')
t=time.time()
rows=read_records(root)
print('read',len(rows),'seconds',round(time.time()-t,2),flush=True)
chosen,report=select_pilot(rows)
path=Path('/data/shangguanrz/pic-edit-experiments/qwen21_union_dataset_adaptation_v1/devtests/data/real_candidate_audit.json')
path.write_text(json.dumps(report,indent=2))
print(json.dumps({k:report[k] for k in ['candidates','excluded','selected_counts']},indent=2),flush=True)
print('seconds',round(time.time()-t,2),flush=True)