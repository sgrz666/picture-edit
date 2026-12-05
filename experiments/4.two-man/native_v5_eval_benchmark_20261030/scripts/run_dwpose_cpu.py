"""Re-detect frozen samples on CPU, saving per-point observations and strict scores."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from benchmark import assign_people, in_canvas, sha256, strict_pose


def select_representative(samples):
    return [s for s in samples if s['job']['phase'] == 'smoke' and
            s['job']['variant'] == 'full' and s['job']['mode'] == 'native_v5']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--project-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    import cv2
    import onnxruntime as ort
    from src.pose_edit import dwpose
    from src.pose_edit.geometry import smplx137_to_dwpose134
    manifest = json.loads(args.manifest.read_text(encoding='utf8'))
    settings = {}
    for key, ref in manifest['existing_models'].items():
        if sha256(ref['path']) != ref['sha256']:
            raise ValueError(f'model hash mismatch: {key}')
        settings[key] = ref['path']
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(settings[key], sess_options=options, providers=['CPUExecutionProvider'])
                for key in ('dwpose_det_model', 'dwpose_pose_model')]
    # Fixed representative subset; the full frozen manifest stays available for later runs.
    selected = select_representative(manifest['samples'])
    if len(selected) != 3:
        raise ValueError(f'expected three frozen full smoke samples, got {len(selected)}')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for sample in selected:
        started = time.perf_counter()
        for ref in sample['assets'].values():
            if sha256(ref['path']) != ref['sha256']:
                raise ValueError(f"frozen asset changed: {ref['path']}")
        image_path = sample['assets']['image']['path']
        image_bgr = cv2.imread(image_path)
        if image_bgr is None: raise ValueError(f'unreadable image: {image_path}')
        h,w = image_bgr.shape[:2]
        with np.load(sample['assets']['geometry']['path'], allow_pickle=False) as data:
            joints = data['joints_137_cam'].copy(); k = data['K'].copy()
        target = []
        for row in joints:
            p = row @ k.T
            target.append(smplx137_to_dwpose134(p[:,:2]/p[:,2:])[:18])
        target = np.asarray(target)
        detected = dwpose.detect_people(settings, image_bgr, sessions)
        pelvis_target = np.stack([person[[8,11]].mean(0) for person in target])
        centers = []
        for person in detected:
            if (np.asarray(person['scores'])[[8,11]] >= .5).all():
                centers.append(np.asarray(person['points'])[[8,11]].mean(0))
            else: centers.append([float('nan'),float('nan')])
        assignment = assign_people(pelvis_target, np.asarray(centers).reshape(-1,2), max(w,h))
        people = []
        overlay = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(overlay)
        for i in range(2):
            valid = in_canvas(target[i], w, h)
            ref = target[i]
            torso = np.linalg.norm((ref[2]+ref[5]-ref[8]-ref[11])/2)
            if assignment['mapping'] is None:
                points = np.full((18,2), np.nan); keep = np.zeros(18, bool); box = None
            else:
                person = detected[assignment['mapping'][i]]
                points = np.asarray(person['points'][:18], float)
                keep = (np.asarray(person['scores'][:18]) >= .5) & in_canvas(points,w,h)
                box = person['box_xyxy']
            metric = strict_pose(ref, points, valid, keep, float(torso), .2) if np.isfinite(torso) and torso>0 else None
            for x,y in ref[valid]: draw.ellipse((x-3,y-3,x+3,y+3), outline='white', width=2)
            for x,y in points[keep]: draw.ellipse((x-2,y-2,x+2,y+2), fill=('lime' if i == 0 else 'cyan'))
            people.append({'requested_valid': valid.tolist(), 'target_xy': ref.tolist(),
                           'observation_xy': [[float(x),float(y)] if np.isfinite([x,y]).all() else None for x,y in points],
                           'observation_valid': keep.tolist(), 'box_xyxy': box, 'strict_pose': metric})
        overlay_path = out/(sample['id']+'_overlay.png')
        overlay.save(overlay_path)
        rows.append({'id':sample['id'], 'phase':sample['job']['phase'], 'case':sample['job']['case'],
                     'image_sha256':sample['assets']['image']['sha256'], 'whole_image_person_count':len(detected),
                     'assignment':assignment, 'region_fallback':'not attempted', 'persons':people,
                     'overlay':str(overlay_path), 'seconds':time.perf_counter()-started})
    result = {'schema':'dual_dwpose_cpu_v1', 'manifest_sha256':sha256(args.manifest), 'samples':rows,
              'basis':'requested in-frame projected geometry; not an occlusion or visible-joint annotation',
              'limitations':['no region fallback', 'no Sapiens2 or AdaFace inference', 'smoke subset only']}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps([{'id':r['id'],'people':r['whole_image_person_count'],'assignment':r['assignment']['status'],
                       'scores':[p['strict_pose'] for p in r['persons']]} for r in rows],indent=2))


if __name__ == '__main__': main()
