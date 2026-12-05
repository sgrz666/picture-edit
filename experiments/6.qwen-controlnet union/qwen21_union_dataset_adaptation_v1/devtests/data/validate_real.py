import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import src.data.qwen21_union_dataset as provider
root=Path('/data/shangguanrz/pic-edit-experiments/qwen21_union_dataset_adaptation_v1')
data=root/'data'
registry_path=data/'prepared_assets_sha256.json'
registry=json.loads(registry_path.read_text()) if registry_path.exists() else provider._write_prepared_registry(data)
assert registry['lock_sha256']==provider.sha256_file(data/'lock.json')
lock=json.loads((data/'lock.json').read_text())
assert lock['counts']=={'train':1536,'val':72,'test':128}
assert lock['code']['dataset_sha256']==provider.sha256_file(provider.__file__)
assert all(not value for value in lock['audit']['group_intersections'].values())
conditions=[]
truth={}
for split in ('train','val','test'):
    conditions.extend(provider._read_payloads(data/f'{split}_conditions.jsonl'))
    truth.update({row['sample_id']:row for row in provider._read_payloads(data/f'{split}_supervision.jsonl')})
counts=Counter(f'{r["dataset"]}:{r["split"]}' for r in conditions)
assert len(conditions)==1736 and len(truth)==1736
assert counts=={f'{dataset}:{split}':quota for dataset,splits in provider.QUOTAS.items() for split,quota in splits.items() if quota}
overfit=provider._read_payloads(data/'overfit6_conditions.jsonl')
assert Counter(row['dataset'] for row in overfit)=={'iper':2,'tiktok':2,'hi4d':2}
train_ids={r['sample_id'] for r in conditions if r['split']=='train'}
assert {row['sample_id'] for row in overfit} <= train_ids
keypoints=0
out_of_frame_requested=0
for condition in conditions:
    assert 'target_rgb' not in condition and 'target_latent' not in condition
    supervision=truth[condition['sample_id']]
    assert supervision['person_order']==condition['person_order']
    for path in supervision['requested_keypoints']:
        payload=json.loads(Path(path).read_text())
        assert len(payload['points'])==len(payload['scores'])==134
        assert payload['person_index'] in condition['person_order']
        points=np.asarray([[np.nan if value is None else value for value in xy] for xy in payload['xy_native']])
        scores=np.asarray([np.nan if value is None else value for value in payload['scores']])
        transform=condition['target_transform']
        original=np.asarray(transform['original_wh'])
        in_frame=np.isfinite(points).all(1)&(points[:,0]>=0)&(points[:,1]>=0)&(points[:,0]<original[0])&(points[:,1]<original[1])
        requested=np.isfinite(scores)&(scores>=.25)
        assert np.array_equal(np.asarray(payload['requested']),requested)
        assert np.array_equal(np.asarray(payload['in_frame']),in_frame)
        assert np.array_equal(np.asarray(payload['valid']),in_frame&requested)
        mapped=points*np.asarray(transform['resized_wh'])/original+transform['offset_xy']
        stored=np.asarray([[np.nan if value is None else value for value in xy] for xy in payload['xy_canvas']])
        np.testing.assert_allclose(mapped,stored,rtol=0,atol=1e-10,equal_nan=True)
        out_of_frame_requested+=int((requested&~in_frame).sum())
        keypoints+=1
paths=sorted(registry['asset_sha256'])
with ThreadPoolExecutor(max_workers=4) as pool:
    actual=dict(zip(paths,pool.map(provider.sha256_file,paths)))
assert actual==registry['asset_sha256']
images=[path for path in paths if Path(path).suffix=='.png']
for path in images:
    with Image.open(path) as image:
        assert image.size==(512,512) and image.mode=='RGB'
assert registry['asset_count']==6880 and len(images)==4608 and keypoints==2272
qa=json.loads((root/'report/data_qa/summary.json').read_text())
assert len(qa)==8 and Counter(row['dataset'] for row in qa)=={'iper':2,'tiktok':2,'hi4d':2,'3dpw':2}
summary={'conditions':len(conditions),'counts':dict(counts),'overfit6':len(overfit),'prepared_assets':len(paths),'prepared_rgb_images':len(images),'requested_keypoint_jsons':keypoints,'retained_out_of_frame_requests':out_of_frame_requested,'qa_panels':len(qa),'lock_sha256':registry['lock_sha256'],'prepared_registry_sha256':provider.sha256_file(registry_path),'checks_passed':True}
with (root/'report/data_qa/validation.json').open('x') as stream:
    json.dump(summary,stream,indent=2)
    stream.write('\n')
print(json.dumps(summary,indent=2),flush=True)