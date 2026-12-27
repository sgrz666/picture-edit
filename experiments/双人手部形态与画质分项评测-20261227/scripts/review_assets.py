"""Package the original PNG files and archived evaluation fields. Strictly read-only upstream."""
import json
import zipfile
from inputs import ROOT, V2, V3, HC, MANIFEST_SHA, REF_SHA, read, write, require

TASKS = ['T1_double_v_1345', 'T2_open_palm_bouquet_164', 'T3_crossed_arms_occl_180',
         'T4_grip_shoulder_wrap_089', 'T5_point_fist_palm_325']


def main():
    manifest = json.loads(read(HC/'data/input_manifest.json',MANIFEST_SHA))
    arms = json.loads(read(V2/'evaluation/full_fusion_and_arm_data.json',
                          'cc16c8d70ad8026d06daadc8b295f4a5cf22ff4a9c898ff31f5366b9e3cd8b98'))['arms']['C1']
    old = json.loads(read(V2/'data/blind_visual_reference.json',
                         '29619c3c00785741acbf871eca1065f50cb05a1bae3104b58889192a9fbc3bd5'))
    labels = json.loads(read(V3/'data/v3_blind_visual_reference.json',REF_SHA))['tasks']
    result = {}
    with zipfile.ZipFile(ROOT/'report/assets.zip','x',compression=zipfile.ZIP_STORED) as archive:
        for task in manifest['tasks']:
            tid = task['task_id']
            num = int(tid[-3:])
            ref = {}
            for key,meta in task['review_only_assets'].items():
                if 'path' not in meta:
                    ref[key] = None
                    continue
                name = 'assets/'+tid+'_'+key+'.png'
                archive.writestr(name,read(meta['path'],meta['sha256']))
                ref[key] = name
            for c in task['candidates']:
                cid = c['candidate_id']
                key = tid+'/'+cid
                name = 'assets/'+tid+'_'+cid+'.png'
                archive.writestr(name,read(c['full_png_path'],c['full_png_sha256']))
                v3 = labels[tid]
                row = dict(id=key,refs=ref,pic=name,wh=c['full_wh'],sha=c['full_png_sha256'],
                           body=v3['whole_body'][cid],note=v3['whole_body_notes'].get(cid),hands=[])
                if num<=5:
                    t2=TASKS[num-1]
                    base=V2/'dataset'/t2/'candidates'/cid
                    read(base/'full.png',c['full_png_sha256'])
                for idx, hand in enumerate(c['hands']):
                    r = hand['region_id']
                    k = cid+'_'+r
                    require(v3['finger_separation'][k] == hand['v3_label'],'blind reference mismatch')
                    item = dict(slot=r,box=hand['crop_xyxy'],label=hand['v3_label'],note=hand['v3_note'],
                                png=hand['png_sha256'],rgb=hand['rgb_sha256'])
                    if num<=5:
                        read(base/'rois'/f"{idx+8:02d}_cand_{r.replace(':','_')}.png",hand['png_sha256'])
                        item['v2']=old[t2]['hands'][k]
                        ans=arms[t2]['per_cand'][cid][r]
                        item['gem']={a:ans.get(a) for a in ['visibility','is_severe','diagnosis',
                                                           'evidence','attributes_raw','expected_score']}
                    row['hands'].append(item)
                result[key]=row
            print(tid,flush=True)
    require(len(result)==80,'count')
    write(ROOT/'data/review.json',result)


if __name__=='__main__':
    main()
