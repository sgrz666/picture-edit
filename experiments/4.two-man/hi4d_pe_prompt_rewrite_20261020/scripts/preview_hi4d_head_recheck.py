#!/usr/bin/env python3
"""Read-only r3/r4 head-reference comparison against official mesh vertices."""
import argparse
import hashlib
import json
from pathlib import Path
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
DEFAULT_IDS = ['val_pair28_dance28_cam4_000001_000103',
               'test_pair00_hug00_cam4_000026_000108',
               'val_pair28_basketball28_cam4_000005_000109']


def bank(path):
    result = {}
    for split in ('train','val','test'):
        with (path/'prompts'/f'{split}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    result[row['pair_id']] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, default=EXP/'v5_grounded_3d_20261030_r3')
    parser.add_argument('--after', type=Path, default=EXP/'v5_grounded_3d_20261030_r4')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ids', nargs='+', default=DEFAULT_IDS)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    old, new = bank(args.before), bank(args.after)
    segmentation = ROOT/'add/hi4d_contact_semantics_v1/assets/smpl_vert_segmentation.json'
    head_ids = np.asarray(json.loads(segmentation.read_text())['head'], dtype=int)
    regular = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
    bold = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
    index = []
    for key in args.ids:
        before, after = old[key], new[key]
        if before['left_actor'] != after['left_actor']:
            raise ValueError('Identity changed')
        grounding = after['grounding']
        raw_ref = grounding['official_inputs']['official_smpl']
        with np.load(raw_ref['path']) as raw:
            vertices, joints = raw['verts'], raw['joints_3d']
        meta = json.loads(Path(grounding['official_inputs']['sequence_meta']['path']).read_text())
        rotation, translation, intrinsics = (np.asarray(meta[k]) for k in ('R_world_to_camera','t_world_to_camera','K_512'))
        lines = [key, 'C=head mesh highest world-Y point. L/R=anatomical wrists. QA overlay only.']
        measurements, crown_xy = {}, {}
        order = (after['left_actor'],after['right_actor'])
        for person, actor in enumerate(order,1):
            slot = 0 if actor == 'A' else 1
            head_vertex = int(head_ids[np.argmax(vertices[slot,head_ids,1])])
            crown = vertices[slot,head_vertex]
            camera = crown @ rotation.T + translation
            homogeneous = camera @ intrinsics.T
            crown_xy[actor] = homogeneous[:2]/homogeneous[2]
            heights = {'crown_y_m':float(crown[1]),'head_joint_y_m':float(joints[slot,15,1]),
                       'left_wrist_y_m':float(joints[slot,20,1]),'right_wrist_y_m':float(joints[slot,21,1])}
            measurements['person_'+str(person)] = {'identity':actor,**heights}
            lines.append(f"P{person}={actor}: head crown {crown[1]:.3f}m; head joint {joints[slot,15,1]:.3f}m; wrist L/R {joints[slot,20,1]:.3f}/{joints[slot,21,1]:.3f}m")
            for side in ('left','right'):
                a = before['per_person'][f'person_{person}']['description'][side+'_arm']
                b = after['per_person'][f'person_{person}']['description'][side+'_arm']
                lines += textwrap.wrap(f'P{person} {side} BEFORE: '+a,170)
                lines += textwrap.wrap(f'P{person} {side} AFTER:  '+b,170)
        top = 25+23*len(lines)
        sheet = Image.new('RGB',(1800,top+470),'white')
        draw = ImageDraw.Draw(sheet)
        for n,line in enumerate(lines):
            draw.text((8,5+n*23),line,fill='black',font=bold if n<2 else regular)
        images = [('Source',grounding['source_rgb']['path']),('Target (QA only)',grounding['target_rgb']['path'])]
        for person,actor in enumerate(order,1):
            images.append((f'Person {person}={actor}',grounding['target_guides'][actor]['path']))
        for column,(label,path) in enumerate(images):
            with Image.open(path) as source:
                image = source.convert('RGB')
            if column>=2:
                actor = order[column-2]
                slot = 0 if actor=='A' else 1
                painter = ImageDraw.Draw(image)
                world = np.vstack([joints[slot,20],joints[slot,21]])
                camera = world @ rotation.T+translation
                uv = camera @ intrinsics.T
                for marker,point in [('C',crown_xy[actor]),('L',uv[0,:2]/uv[0,2]),('R',uv[1,:2]/uv[1,2])]:
                    x,y = map(float,point)
                    painter.ellipse((x-3,y-3,x+3,y+3),fill=(255,220,20))
                    painter.text((x+7,y-15),marker,fill=(255,220,20),font=bold)
            image.thumbnail((450,430))
            draw.text((column*450+6,top+4),label,fill='black',font=bold)
            sheet.paste(image,(column*450+(450-image.width)//2,top+35))
        output = args.out/(key+'.png')
        with output.open('xb') as stream:
            sheet.save(stream,format='PNG')
        index.append({'pair_id':key,'measurements':measurements,'panel':str(output),
                      'sha256':hashlib.sha256(output.read_bytes()).hexdigest(), 'raw':raw_ref})
    with (args.out/'index.json').open('x',encoding='utf-8') as stream:
        json.dump({'schema':'hi4d_crown_recheck_panels_v1','samples':index},stream,indent=2)
    print(json.dumps({'panels':len(index),'out':str(args.out)}))


if __name__=='__main__':
    main()
