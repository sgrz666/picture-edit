from pathlib import Path
import json,time
from src.pose_control.qwen21_union.integrity import verify_workspace_inputs
root=Path('/data/shangguanrz/pic-edit-experiments/qwen21_union_dataset_adaptation_v1')
t=time.monotonic()
report=verify_workspace_inputs(root)
report['elapsed_seconds']=round(time.monotonic()-t,3)
print(json.dumps(report,indent=2),flush=True)
t=time.monotonic()
second=verify_workspace_inputs(root)
assert second['verified'] and second['lock_sha256']==report['lock_sha256']
print('memoized_seconds',round(time.monotonic()-t,3),'cache_info',verify_workspace_inputs.cache_info(),flush=True)