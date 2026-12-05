#!/usr/bin/env python3
"""Hi4D Plan A v4: per-person pose rewrite on a single skeleton.

Why this exists: the v3 bank was written from five images at once (source photo, combined
skeleton, both isolated skeletons, target photo). On frames where the two people interlace, or
where the target pose differs from the source, the writer attached one person's limbs to the
other -- measured on 72 panels (10/72) and on 48 train panels (2/48, both in `is_crossed`
frames). The gate cannot see this: it only checks that `<image3>` carries the source-left
identity, not that the prose describes that person.

v4 removes the ambiguity at the input: each person is described from exactly one skeleton
image belonging to that person, plus a fact sheet measured from the same keypoints. Person 1
and Person 2 are then assembled by code from the row's `left_actor`, so the writer never has
to decide who is who. Interaction (layout, contact, which hand reaches which part) is computed
from the two keypoint arrays, never written by the language model.

Coordinate convention (measured, not assumed): the Hi4D npy files in
`processed_512_1500/.../{A,B}_npy` carry 24 rows of (x_512, y_512, confidence, 1.0) in
**SMPL-24 joint order**, not DWPose-18. Reading them as DWPose gives a shoulder width of
6-12 px on a 512 frame, which is impossible; under SMPL-24 the same arrays describe coherent
skeletons (shoulders 16/17, wrists 20/21, ankles 7/8). The PNG sibling is rendered from these
same points (white-pixel bbox agrees with the npy bbox to a few px).

Because the dataset's left/right joint naming is not reliable evidence of anatomical side, the
prose only uses **viewer-left / viewer-right**, measured from the x coordinates, and the
annotated image labels A1/A2 at the wrist that is higher/lower in the frame.

Subcommands:
  facts     print measured facts and interaction for given pair ids (no model)
  describe  write per-person descriptions into v4_per_person/person_cache/
  assemble  join the cache with the v3 bank rows and write v4 prompts + records
  qc        render per-person panels (skeleton + text) for eyeballing
"""

import argparse
import base64
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/home/shangguanrz/project/pic-edit')
EXP = ROOT / 'experiments/4.two-man/hi4d_pe_prompt_rewrite_20261020'
PAIRS_ROOT = ROOT / 'datasets/Hi4D_pilot_v1/final_manifests'
V3 = EXP / 'v3_plan_a'
OUT = EXP / 'v4_per_person'
SCHEMA = 'hi4d_pei2i_q4_plan_a_v4'
PORTS = (18791, 18792, 18793)

TEMPLATE_INFERENCE = (
    "Edit the two existing people in <image1> to match the interaction pose guided by the skeletons. "
    "<image2> defines the combined dual-person spatial layout, while <image3> guides person 1 on the left in <image1> "
    "and <image4> guides person 2 on the right in <image1>. "
    "Re-pose both individuals into the target interaction: {pose_semantics} "
    "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from <image1> without identity swap, "
    "letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose. "
    "Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors."
)
TEMPLATE_TRAINING = (
    "Edit the two existing people in the source photograph to match the interaction pose described in this instruction. "
    "The combined dual-person skeleton defines their mutual spatial layout, while person 1's isolated skeleton guides the person on the left in the source photograph "
    "and person 2's isolated skeleton guides the person on the right in the source photograph. "
    "Re-pose both individuals into the target interaction: {pose_semantics} "
    "Preserve both individuals' facial identities, hairstyles, clothing, and the studio background from the source photograph without identity swap, "
    "letting fabric folds, shadows, and contact occlusions adapt naturally to the new pose. "
    "Do not add new objects, do not copy appearance from the pose guides, and do not render any skeleton lines or guide colors."
)

# SMPL-24 joint order, as written by processed_512_1500. Verified against the white-pixel bbox
# of the sibling PNG and against the coherence of the resulting skeleton (see module docstring).
IDX = {
    'pelvis': 0, 'left_hip': 1, 'right_hip': 2, 'spine': 3,
    'left_knee': 4, 'right_knee': 5, 'spine1': 6, 'left_ankle': 7, 'right_ankle': 8,
    'spine2': 9, 'left_foot': 10, 'right_foot': 11, 'neck': 12,
    'left_collar': 13, 'right_collar': 14, 'head': 15,
    'left_shoulder': 16, 'right_shoulder': 17, 'left_elbow': 18, 'right_elbow': 19,
    'left_wrist': 20, 'right_wrist': 21, 'left_hand': 22, 'right_hand': 23,
}

BANNED = re.compile(
    r'\b(?:other person|partner|two people|two men|two women|contact|touching|touch'
    r'|embrace|hug|holding|holds|clothing|shirt|trousers|pants|shorts|dress|jacket|colour|color'
    r'|red|blue|green|black|white|grey|gray|identity|face|hair|background|image|skeleton|guide'
    r'|pixel|pixels|viewer|left arm|right arm|left hand|right hand)\b', re.I)
NUM_PHRASE = re.compile(
    r'\b(?:about|roughly|approximately|around)?\s*\d+(?:\.\d+)?\s*-?\s*'
    r'(?:degrees?|deg|px|pixels?|torso[- ]lengths?|shoulder[- ]widths?)\b', re.I)
BARE_NUMBER = re.compile(r'\b\d+(?:\.\d+)?\b')
ARM_SIDE_WORD = re.compile(r'\b(?:left|right)\b', re.I)
UP_WORDS = re.compile(r'\b(?:raised|lifted|up|above|overhead|high|upward)\b', re.I)
DOWN_WORDS = re.compile(r'\b(?:hanging|hangs|lowered|down|below|at (?:his|her|their) side'
                        r'|by the (?:hip|thigh)|dangling)\b', re.I)
OUT_WORDS = re.compile(r'\b(?:extended|outstretched|reaching|outward|away from the body|out to the side)\b', re.I)
CLOSE_WORDS = re.compile(r'\b(?:close to the body|near the body|at (?:his|her|their) side'
                         r'|by the (?:hip|thigh))\b', re.I)
BENT_WORDS = re.compile(r'\b(?:bent|bending|flexed)\b', re.I)
STRAIGHT_WORDS = re.compile(r'\b(?:straight|extended fully|unbent)\b', re.I)
HEAD_ROTATION = re.compile(r'\b(?:turned|turning|looking|gazing|facing|face)\b', re.I)
CROSS_WORD = re.compile(r'\b(?:cross(?:ed|ing)?|across)\b', re.I)
WEIGHT_CLAIM = re.compile(
    r'[,\s]*(?:and\s+)?(?:the\s+)?(?:body\s+)?weight\s+(?:is\s+)?'
    r'(?:shifted|carried|balanced|centered)[^.;]*', re.I)
FIELD_HIGH, FIELD_LOW = 'arm_higher', 'arm_lower'
REQUIRED_FIELDS = ('torso', 'head', FIELD_HIGH, FIELD_LOW, 'legs')
CONTACT_PX = 20.0
NEAR_PX = 45.0

SYSTEM = (
    'You describe the pose of exactly ONE person from a single skeleton image.\n'
    'The image labels one wrist A1 and the other A2: A1 is the wrist that is HIGHER in the frame\n'
    '(smaller y), A2 is the lower one. If the two wrists are at almost the same height, A1/A2 are\n'
    'assigned arbitrarily but consistently, so describe each wrist exactly as you see it.\n'
    'You also receive a fact sheet measured from the same skeleton. Treat it as authoritative: never contradict it.\n'
    'Rules:\n'
    '- Write only about this one person. Never mention a second person, a partner, contact, interaction,\n'
    '  identity, clothing, colours, background, face, or the image/skeleton itself.\n'
    '- Never use the words left, right or viewer. The keys arm_higher and arm_lower already say which\n'
    '  arm is meant: the one whose wrist is labelled A1 and A2 respectively.\n'
    '- Every field must be a short adjective or participle phrase (5-16 words) that can follow "is",\n'
    '  for example: "upright with a slight lean", "raised above the shoulder with a bent elbow",\n'
    '  "hanging below the hip close to the body", "set in a wide stance with both knees bent".\n'
    '- Never state a number or a pixel count.\n'
    'Return only JSON with exactly these keys: '
    '{"torso": "...", "head": "...", "arm_higher": "...", "arm_lower": "...", "legs": "..."}'
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_points(path):
    arr = np.load(path)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) < 24:
        raise ValueError(f'unexpected keypoint shape {arr.shape} at {path}')
    return arr.astype(float)


def valid_point(arr, index, min_conf=0.05):
    if index >= len(arr):
        return None
    x, y, conf = arr[index][:3]
    if conf <= min_conf or (x == 0 and y == 0):
        return None
    return np.array([x, y], dtype=float)


def mid(a, b):
    if a is None or b is None:
        return None
    return (a + b) / 2.0


def torso_scale(arr):
    """Neck-to-pelvis length; stable when a person is seen from the side (shoulder width is not)."""
    neck, pelvis = valid_point(arr, IDX['neck']), valid_point(arr, IDX['pelvis'])
    if neck is not None and pelvis is not None:
        length = float(np.linalg.norm(neck - pelvis))
        if length > 20:
            return length
    points = [valid_point(arr, i) for i in range(24)]
    points = [p for p in points if p is not None]
    if not points:
        return 120.0
    ys = [p[1] for p in points]
    return max(40.0, float(max(ys) - min(ys)) * 0.35)


def angle_at(a, b, c):
    if a is None or b is None or c is None:
        return None
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cosine = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def arm_facts(arr, joint_side, scale, shoulder_mid, hip_mid, head):
    sh = valid_point(arr, IDX[f'{joint_side}_shoulder'])
    el = valid_point(arr, IDX[f'{joint_side}_elbow'])
    wr = valid_point(arr, IDX[f'{joint_side}_wrist'])
    facts = {'joint_side': joint_side, 'visible': wr is not None}
    if wr is None:
        return facts
    dx = float(wr[0] - sh[0]) if sh is not None else 0.0
    dy = float(wr[1] - sh[1]) if sh is not None else 0.0
    facts.update({
        'wrist_xy': [round(float(wr[0]), 1), round(float(wr[1]), 1)],
        'dx_from_shoulder': round(dx, 1),
        'dy_from_shoulder': round(dy, 1),
        'above_head': bool(head is not None and wr[1] < head[1] - 0.05 * scale),
        'above_shoulder': bool(sh is not None and wr[1] < sh[1] - 0.25 * scale),
        'below_hip': bool(hip_mid is not None and wr[1] > hip_mid[1] + 0.25 * scale),
        'outward': bool(abs(dx) > 0.35 * scale),
        'reach_ratio': round(abs(dx) / scale, 3) if scale else 0.0,
        'across_body': bool(shoulder_mid is not None and sh is not None
                            and (wr[0] - shoulder_mid[0]) * (sh[0] - shoulder_mid[0]) < 0),
        'viewer_side': None if shoulder_mid is None else ('left' if wr[0] < shoulder_mid[0] else 'right'),
        'elbow_angle': None if angle_at(sh, el, wr) is None else round(angle_at(sh, el, wr), 1),
    })
    return facts


def leg_facts(arr, scale):
    la, ra = valid_point(arr, IDX['left_ankle']), valid_point(arr, IDX['right_ankle'])
    lh, rh = valid_point(arr, IDX['left_hip']), valid_point(arr, IDX['right_hip'])
    lk, rk = valid_point(arr, IDX['left_knee']), valid_point(arr, IDX['right_knee'])
    facts = {'visible': la is not None and ra is not None}
    if not facts['visible']:
        return facts
    stance = abs(float(la[0] - ra[0])) / scale
    facts['stance_ratio'] = round(stance, 2)
    facts['stance'] = 'narrow' if stance < 0.55 else ('moderate' if stance < 1.0 else 'wide')
    facts['left_knee_angle'] = None if angle_at(lh, lk, la) is None else round(angle_at(lh, lk, la), 1)
    facts['right_knee_angle'] = None if angle_at(rh, rk, ra) is None else round(angle_at(rh, rk, ra), 1)
    angles = [a for a in (facts['left_knee_angle'], facts['right_knee_angle']) if a is not None]
    facts['knees'] = 'straight' if angles and min(angles) > 160 else 'bent'
    facts['one_foot_lifted'] = bool(abs(float(la[1] - ra[1])) > 0.35 * scale)
    return facts


def person_facts(arr):
    scale = torso_scale(arr)
    ls, rs = valid_point(arr, IDX['left_shoulder']), valid_point(arr, IDX['right_shoulder'])
    lh, rh = valid_point(arr, IDX['left_hip']), valid_point(arr, IDX['right_hip'])
    shoulder_mid, hip_mid = mid(ls, rs), mid(lh, rh)
    head = valid_point(arr, IDX['head'])
    neck = valid_point(arr, IDX['neck'])

    torso = {'visible': shoulder_mid is not None and hip_mid is not None}
    if torso['visible']:
        dx = float(shoulder_mid[0] - hip_mid[0])
        dy = float(shoulder_mid[1] - hip_mid[1])
        lean = math.degrees(math.atan2(dx, -dy)) if abs(dy) > 1e-6 else 0.0
        torso.update({'lean_deg': round(lean, 1),
                      'lean': 'upright' if abs(lean) < 8 else ('toward the right of the frame'
                                                               if lean > 0 else 'toward the left of the frame')})

    head_facts = {'visible': head is not None and shoulder_mid is not None}
    if head_facts['visible']:
        dx = float(head[0] - shoulder_mid[0])
        head_facts.update({'dx_from_shoulders': round(dx, 1),
                           'turn': 'centered' if abs(dx) < 0.25 * scale else ('toward the right of the frame'
                                                                            if dx > 0 else 'toward the left of the frame')})
    if head is not None and neck is not None:
        head_facts['head_above_neck_px'] = round(float(neck[1] - head[1]), 1)

    measured = {joint_side: arm_facts(arr, joint_side, scale, shoulder_mid, hip_mid, head)
                for joint_side in ('left', 'right')}
    visible = [(facts['wrist_xy'][1], facts) for facts in measured.values() if facts.get('visible')]
    visible.sort(key=lambda item: item[0])
    arms = {}
    if visible:
        arms[FIELD_HIGH] = visible[0][1]
        arms[FIELD_LOW] = visible[-1][1] if len(visible) > 1 else {'visible': False}
    else:
        arms[FIELD_HIGH] = {'visible': False}
        arms[FIELD_LOW] = {'visible': False}

    points = [valid_point(arr, i) for i in range(24)]
    points = [p for p in points if p is not None]
    centroid = ([round(float(np.mean([p[0] for p in points])), 1),
                 round(float(np.mean([p[1] for p in points])), 1)] if points else None)
    return {'scale': round(scale, 1), 'torso': torso, 'head': head_facts, 'arms': arms,
            'legs': leg_facts(arr, scale), 'centroid': centroid}


def body_points(arr):
    pts = {}
    for i in range(24):
        p = valid_point(arr, i)
        if p is not None:
            pts[i] = p
    return pts


def part_name(index):
    if index in (12, 13, 14, 15):
        return 'head and shoulders'
    if index in (16, 17):
        return 'shoulders'
    if index in (18, 19, 20, 21, 22, 23):
        return 'arm'
    if index in (0, 3, 6, 9):
        return 'torso'
    if index in (1, 2):
        return 'waist'
    if index in (4, 5, 7, 8, 10, 11):
        return 'legs'
    return 'body'


def body_centroid_x(arr):
    """Mean x of joints 0..17, the same definition the v3 bank used for `is_crossed`."""
    points = [valid_point(arr, i) for i in range(18)]
    points = [p for p in points if p is not None]
    return float(np.mean([p[0] for p in points])) if points else None


def interaction_facts(a, b, left_identity='A'):
    """Ground interaction in the two keypoint arrays, never in model prose.

    Person 1 is the source-left identity, which is `left_actor` (A or B), not always tracked A.
    Every statement below is therefore phrased against that mapping; getting this wrong swaps
    "who touches whom" on the 3,014 rows whose source-left person is identity B.
    """
    p1_arr, p2_arr = (a, b) if left_identity == 'A' else (b, a)
    pa, pb = body_points(p1_arr), body_points(p2_arr)
    ca, cb = body_centroid_x(p1_arr), body_centroid_x(p2_arr)
    crossed = bool(ca is not None and cb is not None and ca > cb)

    wrist_hits = []
    for who, own, other in (('1', p1_arr, pb), ('2', p2_arr, pa)):
        for joint_side in ('left', 'right'):
            wr = valid_point(own, IDX[f'{joint_side}_wrist'])
            if wr is None or not other:
                continue
            best_idx, best_d = None, 1e9
            for idx, point in other.items():
                d = float(np.linalg.norm(wr - point))
                if d < best_d:
                    best_idx, best_d = idx, d
            wrist_hits.append({'person': who, 'joint_side': joint_side, 'other_index': best_idx,
                               'distance': round(best_d, 1), 'other_part': part_name(best_idx)})
    wrist_hits.sort(key=lambda h: h['distance'])

    all_d = []
    for ia, point in pa.items():
        for ib, other in pb.items():
            all_d.append((float(np.linalg.norm(point - other)), ia, ib))
    all_d.sort()
    min_d, min_ia, min_ib = all_d[0] if all_d else (None, None, None)

    touching = [hit for hit in wrist_hits if hit['distance'] <= CONTACT_PX]
    touching_by_person = {}
    for hit in touching:
        touching_by_person.setdefault(hit['person'], []).append(hit)
    clauses = []
    for who in ('1', '2'):
        hits = touching_by_person.get(who) or []
        if not hits:
            continue
        other = '2' if who == '1' else '1'
        if any(hit['other_index'] in (20, 21, 22, 23) for hit in hits):
            clauses.append(f"Person {who}'s hand meets Person {other}'s hand.")
            continue
        parts = []
        for hit in hits:
            if hit['other_part'] not in parts:
                parts.append(hit['other_part'])
        clauses.append(f"Person {who}'s hand is at Person {other}'s {' and '.join(parts[:2])}.")

    if clauses:
        contact = "In the target skeletons, " + ' '.join(clauses)
        contact_kind = 'hand_to_part'
    elif min_d is not None and min_d <= CONTACT_PX:
        contact = ("In the target skeletons, the two bodies are in contact"
                   + (f", with Person 1's {part_name(min_ia)} against Person 2's {part_name(min_ib)}."
                      if min_ia is not None else "."))
        contact_kind = 'body_to_body'
    elif min_d is not None and min_d <= NEAR_PX:
        contact = "In the target skeletons, the two are within arm's reach without clear body contact."
        contact_kind = 'near'
    else:
        contact = "In the target skeletons, the two are clearly separated, about a step apart."
        contact_kind = 'separated'

    if crossed:
        layout = ("Person 1, the person on the left in <image1>, is on the right of the frame in the target pose, "
                  "while Person 2 is on the left of the frame.")
    else:
        layout = ("Person 1, the person on the left in <image1>, stays on the left of the frame in the target pose, "
                  "while Person 2 stays on the right of the frame.")
    return {'layout': layout, 'contact': contact, 'contact_kind': contact_kind,
            'min_distance_px': None if min_d is None else round(min_d, 1),
            'wrist_hits': wrist_hits[:4], 'crossed': crossed}


def strip_numbers(text):
    text = NUM_PHRASE.sub('', text)
    text = BARE_NUMBER.sub('', text)
    text = re.sub(r'\bat\s+from vertical\b', 'from vertical', text, flags=re.I)
    text = re.sub(r'\bat\s+vertical\b', '', text, flags=re.I)
    text = re.sub(r'\b(?:a|an)\s+(?=[,;.])', '', text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip(' ,;.')


def normalize_clause(field, text):
    """Make the model's phrase fit the fixed sentence frame ("is ...")."""
    if field in (FIELD_HIGH, FIELD_LOW):
        text = re.sub(r'^(?:the\s+)?wrist\s+(?:is\s+)?', '', text, flags=re.I)
        text = re.sub(r'^the\s+', '', text, flags=re.I)
    if field == 'legs':
        if re.match(r'^(?:narrow|moderate|wide)\b', text, re.I):
            text = 'set in a ' + text
        elif re.match(r'^with\b', text, re.I):
            text = 'set ' + text
    return text.strip(' ,;.')


def fact_sheet(identity, arr):
    facts = person_facts(arr)
    lines = [
        f'PERSON {identity}. Descriptions below use viewer/screen directions only.',
        'A1 labels the wrist that is HIGHER in the frame; A2 labels the lower wrist.',
    ]
    t, h = facts['torso'], facts['head']
    if t.get('visible'):
        if t['lean'] == 'upright':
            lines.append('- torso: upright, shoulders stacked over the hips.')
        else:
            degree = abs(t['lean_deg'])
            strength = 'slightly' if degree < 15 else 'clearly' if degree < 25 else 'strongly'
            lines.append(f'- torso: leaning {strength} {t["lean"]}.')
    else:
        lines.append('- torso: not visible')
    lines.append('- head: ' + (f'{h["turn"]} relative to the shoulders.' if h.get('visible') else 'not visible'))
    for field in (FIELD_HIGH, FIELD_LOW):
        arm = facts['arms'].get(field)
        tag = 'A1' if field == FIELD_HIGH else 'A2'
        if not arm or not arm.get('visible'):
            lines.append(f'- {tag} ({field}): wrist not visible')
            continue
        where = ('above the head' if arm['above_head'] else
                 'above the shoulder' if arm['above_shoulder'] else
                 'below the hip' if arm['below_hip'] else 'between the shoulder and the hip')
        reach = ('extended outward from the body' if arm['outward'] else 'close to the body')
        bend = 'unknown' if arm['elbow_angle'] is None else (
            'nearly straight' if arm['elbow_angle'] > 160 else 'bent' if arm['elbow_angle'] < 140 else 'slightly bent')
        lines.append(f'- {tag} ({field}): wrist is {where}, {reach}, elbow {bend}.')
    lg = facts['legs']
    if lg.get('visible'):
        lines.append(f'- legs: {lg["stance"]} stance, knees {lg["knees"]}'
                     + (', one foot lifted' if lg['one_foot_lifted'] else '') + '.')
    else:
        lines.append('- legs: ankles not visible')
    return '\n'.join(lines), facts


def draw_label(draw, xy, text, colour, font, offset=(8, -24)):
    x, y = float(xy[0]) + offset[0], float(xy[1]) + offset[1]
    box = draw.textbbox((x, y), text, font=font)
    draw.rectangle([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], fill=(0, 0, 0))
    draw.text((x, y), text, fill=colour, font=font)


def font_or_default(size=18):
    for candidate in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                      '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'):
        if os.path.exists(candidate):
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def annotate(skeleton_path, arr, out_path):
    image = Image.open(skeleton_path).convert('RGB')
    draw = ImageDraw.Draw(image)
    font = font_or_default(18)
    small = font_or_default(13)
    shoulder_mid = mid(valid_point(arr, IDX['left_shoulder']), valid_point(arr, IDX['right_shoulder']))
    wrists = []
    for joint, colour in ((IDX['left_wrist'], (80, 200, 255)), (IDX['right_wrist'], (255, 80, 80))):
        point = valid_point(arr, joint)
        if point is not None:
            wrists.append((float(point[1]), point, colour))
    wrists.sort(key=lambda item: item[0])
    for rank, (_y, point, colour) in enumerate(wrists):
        draw_label(draw, point, f'A{rank + 1}', colour, font)
    head = valid_point(arr, IDX['head'])
    if head is not None:
        draw_label(draw, head, 'HEAD', (255, 255, 80), font)
    if shoulder_mid is not None:
        draw.line([(shoulder_mid[0], 0), (shoulder_mid[0], 511)], fill=(90, 90, 90), width=1)
    draw.rectangle([0, 0, 511, 18], fill=(0, 0, 0))
    draw.text((4, 2), 'A1 = wrist higher in frame | A2 = lower wrist | grey line = body midline',
              fill=(220, 220, 220), font=small)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return out_path


def parse_json(raw):
    match = re.search(r'\{.*\}', raw, flags=re.DOTALL)
    if not match:
        raise ValueError('no JSON object in model output')
    text = re.sub(r'[\x00-\x1f]', ' ', match.group(0))
    return json.loads(text)


def arm_claim_conflict(clause, arm):
    """Only clear contradictions count; ambiguous prose must not trigger a rewrite loop."""
    if not arm or not arm.get('visible'):
        return None
    low = clause.lower()
    if (arm['above_head'] or arm['above_shoulder']) and DOWN_WORDS.search(low):
        return 'measured wrist above the shoulder but text says it hangs down'
    if arm['below_hip'] and UP_WORDS.search(low):
        return 'measured wrist below the hip but text says it is raised'
    if not arm['below_hip'] and re.search(r'\bbelow the (?:hip|waist)\b', low):
        return 'measured wrist at or above the hip but text puts it below the hip'
    if not arm['above_head'] and re.search(r'\babove the head\b|\boverhead\b', low):
        return 'measured wrist below head height but text puts it above the head'
    if not arm['above_shoulder'] and re.search(r'\babove the shoulders?\b', low):
        return 'measured wrist at or below shoulder height but text puts it above the shoulder'
    if arm.get('elbow_angle') is not None:
        if arm['elbow_angle'] > 160 and BENT_WORDS.search(low):
            return 'measured elbow nearly straight but text says bent'
        if arm['elbow_angle'] < 100 and STRAIGHT_WORDS.search(low):
            return 'measured elbow strongly bent but text says straight'
    # Reach is only judged at the extremes, where the phrase is unambiguous. A 0.35-0.6 band
    # is deliberately left unjudged: "extended slightly" vs "close" is prose, not a contradiction.
    ratio = arm.get('reach_ratio', 0.0)
    if ratio < 0.15 and OUT_WORDS.search(low):
        return 'measured wrist close to its shoulder but text says extended outward'
    if ratio > 0.6 and CLOSE_WORDS.search(low):
        return 'measured wrist far from its shoulder but text says close to the body'
    return None


def direction_conflict(field, clause, facts):
    """Reject a clause that names the opposite direction from the measurement."""
    low = clause.lower()
    measured = facts['torso'].get('lean') if field == 'torso' else facts['head'].get('turn')
    if measured in ('toward the left of the frame', 'toward the right of the frame'):
        opposite = 'right' if 'left' in measured else 'left'
        if re.search(rf'\b{opposite}\b', low) and not re.search(rf'\b{"left" if opposite == "right" else "right"}\b', low):
            return f'measured {field} {measured} but text says {opposite}'
    return None


def leg_conflict(clause, legs):
    if not legs.get('visible'):
        return None
    low = clause.lower()
    if legs['one_foot_lifted'] and re.search(r'\bboth feet\b|\bfeet planted\b|\bfeet on the ground\b', low):
        return 'measured one foot lifted but text says both feet planted'
    if not legs['one_foot_lifted'] and re.search(r'\bone foot lifted\b|\bfoot raised\b', low):
        return 'measured both feet down but text says a foot is lifted'
    if legs['stance'] == 'narrow' and re.search(r'\bwide stance\b', low):
        return 'measured narrow stance but text says wide'
    if legs['stance'] == 'wide' and re.search(r'\bnarrow stance\b', low):
        return 'measured wide stance but text says narrow'
    return None


def validate_clauses(clauses, facts):
    problems = []
    for field in REQUIRED_FIELDS:
        value = str(clauses.get(field, '')).strip()
        if not (3 <= len(value.split()) <= 28):
            problems.append(f'{field}: length {len(value.split())} words')
            continue
        if BANNED.search(value):
            problems.append(f'{field}: banned term {BANNED.search(value).group(0)!r}')
        if re.search(r'\d', value):
            problems.append(f'{field}: contains a number')
    for field in (FIELD_HIGH, FIELD_LOW):
        conflict = arm_claim_conflict(clauses[field], facts['arms'].get(field))
        if conflict:
            problems.append(f'{field}: {conflict}')
        if ARM_SIDE_WORD.search(clauses[field]):
            problems.append(f'{field}: names a left/right side')
    for field in ('torso', 'head'):
        conflict = direction_conflict(field, clauses[field], facts)
        if conflict:
            problems.append(f'{field}: {conflict}')
    if HEAD_ROTATION.search(clauses['head']):
        problems.append('head: claims a rotation the 2D keypoints cannot support')
    conflict = leg_conflict(clauses['legs'], facts['legs'])
    if conflict:
        problems.append(f'legs: {conflict}')
    return problems


def fallback_clause(field, facts):
    t, h, lg = facts['torso'], facts['head'], facts['legs']
    if field == 'torso':
        if not t.get('visible'):
            return 'upright with level shoulders'
        return ('upright with the shoulders over the hips' if t['lean'] == 'upright'
                else f'leaning {t["lean"]}')
    if field == 'head':
        return f'{h.get("turn", "centered")} over the shoulders' if h.get('visible') else 'level above the neck'
    if field in (FIELD_HIGH, FIELD_LOW):
        arm = facts['arms'].get(field)
        if not arm or not arm.get('visible'):
            return 'resting out of view'
        where = ('raised above the head' if arm['above_head'] else
                 'raised above the shoulder' if arm['above_shoulder'] else
                 'hanging below the hip' if arm['below_hip'] else 'held at waist height')
        if arm.get('elbow_angle') is not None:
            where += ' with a bent elbow' if arm['elbow_angle'] < 140 else (
                ' with a nearly straight elbow' if arm['elbow_angle'] > 160 else '')
        if arm['outward']:
            where += ' and extended outward from the body'
        else:
            where += ' and close to the body'
        return where
    if field == 'legs':
        if not lg.get('visible'):
            return 'set below the torso'
        text = f'set in a {lg["stance"]} stance'
        text += ' with both knees bent' if lg['knees'] == 'bent' else ' with the knees straight'
        if lg['one_foot_lifted']:
            text += ' and one foot lifted'
        return text
    return 'level'


def build_clauses(raw_text, facts):
    """Model phrasing if valid, otherwise the deterministic clause. Never leaves a field empty."""
    clauses, problems = {}, []
    try:
        parsed = parse_json(raw_text)
    except Exception as exc:
        parsed = {}
        problems.append(f'parse: {exc}')
    for field in REQUIRED_FIELDS:
        value = strip_numbers(str(parsed.get(field, '')).strip().strip('.'))
        value = normalize_clause(field, value)
        clauses[field] = value if value else fallback_clause(field, facts)
    issues = validate_clauses(clauses, facts)
    if issues:
        problems.extend(issues)
        for field in REQUIRED_FIELDS:
            if any(p.startswith(field + ':') for p in issues):
                clauses[field] = fallback_clause(field, facts)
        still = validate_clauses(clauses, facts)
        if still:
            for field in REQUIRED_FIELDS:
                clauses[field] = fallback_clause(field, facts)
            problems.extend(['forced_fallback: ' + p for p in still])
    return clauses, problems


def person_sentence(label, clauses, facts):
    head = clauses['head']
    if head.lower().startswith('toward'):
        head = 'offset ' + head
    return (f"{label}'s torso is {clauses['torso']}; the head is {head}; "
            f"the arm whose wrist is higher is {clauses[FIELD_HIGH]}; "
            f"the arm whose wrist is lower is {clauses[FIELD_LOW]}; "
            f"the legs are {clauses['legs']}.")


def call_model(port, system, user_text, image_path, temperature, seed, max_tokens=340):
    payload = {
        'messages': [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': user_text},
                {'type': 'image_url', 'image_url': {'url': image_url(image_path)}},
            ]},
        ],
        'max_tokens': max_tokens,
        'temperature': temperature,
        'top_p': 0.9,
        'top_k': 20,
        'seed': seed,
    }
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode('utf-8'))
    return body['choices'][0]['message']['content'].strip(), body.get('usage', {})


def image_url(path):
    data = base64.b64encode(Path(path).read_bytes()).decode('ascii')
    return f'data:image/png;base64,{data}'


def target_index(rows):
    index, pair_to_target = {}, {}
    for split, row in rows:
        key = f"{split}__{row['sequence_id'].replace('/', '_')}_{int(row['target_frame_id']):06d}"
        pair_id = (f"{split}_{row['pair']}_{row['action']}_cam{row['camera_id']}_"
                   f"{int(row['source_frame_id']):06d}_{int(row['target_frame_id']):06d}")
        pair_to_target[pair_id] = key
        index.setdefault(key, {
            'key': key, 'split': split, 'pair': row['pair'], 'action': row['action'],
            'camera_id': row['camera_id'], 'target_frame_id': int(row['target_frame_id']),
            'npy': {'A': row['target_pose_A_npy'], 'B': row['target_pose_B_npy']},
            'png': {'A': row['target_pose_A'], 'B': row['target_pose_B']},
        })
    return index, pair_to_target


def read_manifests():
    rows = []
    for split in ('test', 'val', 'train'):
        path = PAIRS_ROOT / f'pairs_1500_{split}.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rows.append((split, json.loads(line)))
    return rows


def describe_one(target, identity, port, cache_dir, ann_dir, force):
    key = target['key']
    record_path = cache_dir / target['split'] / f'{key}__{identity}.json'
    if record_path.exists() and not force:
        try:
            if json.loads(record_path.read_text(encoding='utf-8')).get('status') == 'complete':
                return 'skipped', record_path
        except Exception:
            pass
    npy_path, png_path = target['npy'][identity], target['png'][identity]
    arr = load_points(npy_path)
    hint, facts = fact_sheet(identity, arr)
    annotated = ann_dir / target['split'] / f'{key}__{identity}.png'
    annotate(png_path, arr, annotated)
    user_text = (f'{hint}\n\nDescribe this single person only, following the rules. '
                 f'Return the five-field JSON.')
    attempts, clauses, problems = [], {}, []
    for attempt, temperature in enumerate((0.4, 0.2), start=1):
        t0 = time.perf_counter()
        try:
            raw, usage = call_model(port, SYSTEM, user_text, annotated, temperature,
                                    seed=42 + attempt * 7 + int(target['target_frame_id']))
            attempts.append({'attempt': attempt, 'raw': raw, 'usage': usage,
                             'seconds': round(time.perf_counter() - t0, 2)})
        except Exception as exc:
            attempts.append({'attempt': attempt, 'error': f'{type(exc).__name__}: {exc}',
                             'seconds': round(time.perf_counter() - t0, 2)})
            continue
        candidate, issues = build_clauses(raw, facts)
        if not issues:
            clauses, problems = candidate, []
            break
        clauses, problems = candidate, issues
    if not clauses:
        clauses = {field: fallback_clause(field, facts) for field in REQUIRED_FIELDS}
        problems = ['no successful model call; all fields from measured fallback']
    model_fields = sum(1 for field in REQUIRED_FIELDS
                       if clauses[field] != fallback_clause(field, facts))
    record = {
        'schema': 'hi4d_per_person_description_v1',
        'status': 'complete',
        'target_key': key,
        'split': target['split'],
        'identity': identity,
        'pair': target['pair'], 'action': target['action'],
        'camera_id': target['camera_id'], 'target_frame_id': target['target_frame_id'],
        'npy': npy_path, 'npy_sha256': sha256(npy_path),
        'png': png_path, 'png_sha256': sha256(png_path),
        'annotated_png': str(annotated), 'annotated_sha256': sha256(annotated),
        'fact_sheet': hint, 'facts': facts,
        'clauses': clauses,
        'fallback_fields': [f for f in REQUIRED_FIELDS if clauses[f] == fallback_clause(f, facts)],
        'model_fields': model_fields,
        'problems': problems,
        'attempts': attempts,
        'port': port,
    }
    tmp = record_path.with_suffix('.tmp')
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(record_path)
    return ('fallback' if model_fields == 0 else ('partial' if problems else 'ok')), record_path


def cmd_describe(args):
    rows = read_manifests()
    index, pair_to_target = target_index(rows)
    keys = sorted(index)
    if args.ids:
        wanted = [pair_id.strip() for pair_id in args.ids.split(',') if pair_id.strip()]
        keys = []
        for pair_id in wanted:
            target = pair_to_target.get(pair_id)
            if target is None:
                raise SystemExit(f'pair id not found in manifests: {pair_id}')
            if target not in keys:
                keys.append(target)
    if args.sample:
        groups = {}
        for key in keys:
            groups.setdefault(index[key]['action'], []).append(key)
        rng = random.Random(args.seed)
        picked = []
        per = max(1, args.sample // max(len(groups), 1))
        for action in sorted(groups):
            picked += rng.sample(groups[action], min(per, len(groups[action])))
        if len(picked) < args.sample:
            rest = [k for k in keys if k not in set(picked)]
            picked += rng.sample(rest, min(args.sample - len(picked), len(rest)))
        keys = sorted(picked)[:args.sample]
    cache_dir, ann_dir = OUT / 'person_cache', OUT / 'annotated'
    jobs = [(index[key], identity) for key in keys for identity in ('A', 'B')]
    print(f'targets={len(keys)} calls={len(jobs)} ports={args.ports}')
    ports = [int(p) for p in args.ports.split(',') if p.strip()]
    results = []
    with ThreadPoolExecutor(max_workers=len(ports)) as pool:
        futures = {}
        for i, (target, identity) in enumerate(jobs):
            port = ports[i % len(ports)]
            futures[pool.submit(describe_one, target, identity, port, cache_dir, ann_dir,
                                args.force)] = (target['key'], identity)
        for done, future in enumerate(as_completed(futures), start=1):
            key, identity = futures[future]
            try:
                status, _path = future.result()
                results.append((status, key, identity))
            except Exception as exc:
                results.append(('error', key, identity))
                print(f'ERROR {key} {identity}: {type(exc).__name__}: {exc}')
            if done % 20 == 0 or done == len(jobs):
                counts = {s: sum(1 for r in results if r[0] == s) for s in
                          ('ok', 'partial', 'fallback', 'skipped', 'error')}
                print(f'[{done}/{len(jobs)}] {counts}', flush=True)
    summary_path = OUT / 'report' / f'describe_summary_{int(time.time())}.json'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({'targets': len(keys), 'calls': len(jobs),
                                        'results': results}, indent=2), encoding='utf-8')
    print('WROTE', summary_path)
    return 1 if any(r[0] == 'error' for r in results) else 0


def v3_left_actor(pair_id, split):
    path = V3 / 'records' / split / f'{pair_id}.json'
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8')).get('left_actor') or 'A'
    return 'A'


def cmd_facts(args):
    rows = read_manifests()
    by_pair = {}
    for split, row in rows:
        pair_id = (f"{split}_{row['pair']}_{row['action']}_cam{row['camera_id']}_"
                   f"{int(row['source_frame_id']):06d}_{int(row['target_frame_id']):06d}")
        by_pair[pair_id] = (split, row)
    for pair_id in [p.strip() for p in args.ids.split(',') if p.strip()]:
        split, row = by_pair[pair_id]
        left = v3_left_actor(pair_id, split)
        a, b = load_points(row['target_pose_A_npy']), load_points(row['target_pose_B_npy'])
        print('====', pair_id, 'left_actor=', left)
        for identity, arr in (('A', a), ('B', b)):
            hint, _facts = fact_sheet(identity, arr)
            print(hint)
        print('INTERACTION', json.dumps(interaction_facts(a, b, left), indent=2))


def load_cache(target_key, split, identity):
    path = OUT / 'person_cache' / split / f'{target_key}__{identity}.json'
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def clear_arm_cross(cache, field):
    """True only when the wrist is clearly beyond the opposite shoulder.

    The original `across_body` flag fires as soon as the wrist crosses the body midline, which
    happens on ~1,800 arm descriptions and is not the same as an arm crossed over the torso.
    Measured on the cache, about half of those sit between the midline and the opposite shoulder.
    """
    arm = (cache.get('facts') or {}).get('arms', {}).get(field) or {}
    if not arm.get('visible') or not arm.get('across_body'):
        return False
    try:
        arr = load_points(cache['npy'])
    except Exception:
        return False
    ls, rs = valid_point(arr, IDX['left_shoulder']), valid_point(arr, IDX['right_shoulder'])
    if ls is None or rs is None:
        return False
    mid = (ls + rs) / 2.0
    axis = rs - ls
    width = float(np.linalg.norm(axis))
    scale = float((cache.get('facts') or {}).get('scale') or 0.0)
    if width < 1.0 or width < 0.15 * scale:
        return False
    unit = axis / width
    wrist = np.array(arm['wrist_xy'], dtype=float)
    along = float(np.dot(wrist - mid, unit) / width)
    # own shoulder sits at +0.5 (right) or -0.5 (left); crossing means the wrist passes the
    # OPPOSITE shoulder, so the margin is measured from there, not from the body midline.
    own = 1.0 if arm.get('joint_side') == 'right' else -1.0
    margin = -along * own - 0.5
    return margin >= 0.2


def strip_unmeasured(text):
    """Remove support/weight claims: the 24 keypoints measure position, not load."""
    out = WEIGHT_CLAIM.sub('', text)
    return re.sub(r'\s+', ' ', out).strip(' ,;')


def clean_unmeasured(clauses, repairs):
    clauses = dict(clauses)
    for field in REQUIRED_FIELDS:
        cleaned = strip_unmeasured(str(clauses.get(field, '')))
        if cleaned != clauses.get(field):
            clauses[field] = cleaned
            repairs.append(f'{field}:unmeasured_weight')
    return clauses, repairs


def repair_arm_cross(cache):
    """Replace an unsupported 'crossed/across' arm clause with the measured template."""
    clauses = dict(cache.get('clauses') or {})
    repairs = []
    for field in (FIELD_HIGH, FIELD_LOW):
        value = str(clauses.get(field, ''))
        if CROSS_WORD.search(value) and not clear_arm_cross(cache, field):
            clauses[field] = fallback_clause(field, cache.get('facts') or {})
            repairs.append(field)
    return clauses, repairs


def cmd_assemble(args):
    rows = read_manifests()
    index, _ = target_index(rows)
    splits = [args.split] if args.split else ['test', 'val', 'train']
    summary = {'schema': SCHEMA, 'source_bank': str(V3 / 'prompts'), 'splits': {}}
    for split in splits:
        bank = V3 / 'prompts' / f'hi4d_{split}_prompts_v2.jsonl'
        if not bank.is_file():
            print('missing bank', bank)
            continue
        out_rows, skipped = [], []
        for line in bank.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if args.ids:
                wanted = {p.strip() for p in args.ids.split(',') if p.strip()}
                if rec['pair_id'] not in wanted:
                    continue
            target = index.get(f"{split}__{rec['sequence_id'].replace('/', '_')}_{int(rec['target_frame_id']):06d}")
            if target is None:
                skipped.append((rec['pair_id'], 'target_not_in_manifest'))
                continue
            if rec.get('side_ambiguous') or not (rec.get('source_order') or {}).get('resolvable'):
                # The assembler refuses to guess which person is "on the left"; carrying these
                # rows would make the bank unloadable, so they leave the bank (42 train rows).
                skipped.append((rec['pair_id'], 'side_ambiguous'))
                continue
            left = rec.get('left_actor')
            right = 'B' if left == 'A' else 'A'
            p1, p2 = load_cache(target['key'], split, left), load_cache(target['key'], split, right)
            if p1 is None or p2 is None:
                skipped.append((rec['pair_id'], 'person_cache_missing'))
                continue
            a, b = load_points(target['npy']['A']), load_points(target['npy']['B'])
            interact = interaction_facts(a, b, left or 'A')
            p1_clauses, p1_repairs = repair_arm_cross(p1)
            p2_clauses, p2_repairs = repair_arm_cross(p2)
            p1_clauses, p1_repairs = clean_unmeasured(p1_clauses, p1_repairs)
            p2_clauses, p2_repairs = clean_unmeasured(p2_clauses, p2_repairs)
            p1_sentence = person_sentence('Person 1', p1_clauses, p1['facts'])
            p2_sentence = person_sentence('Person 2', p2_clauses, p2['facts'])
            semantics = f"{interact['layout']} {interact['contact']} {p1_sentence} {p2_sentence}"
            inference = TEMPLATE_INFERENCE.format(pose_semantics=semantics)
            training = TEMPLATE_TRAINING.format(pose_semantics=semantics)
            new = dict(rec)
            new.update({
                'schema': SCHEMA,
                'extracted_pose_semantics': semantics,
                'rewritten_prompt': semantics,
                'compiled_prompt': training,
                'compiled_prompt_training': training,
                'compiled_prompt_inference': inference,
                'compiled_prompt_sha256': hashlib.sha256(training.encode('utf-8')).hexdigest(),
                'compiled_prompt_inference_sha256': hashlib.sha256(inference.encode('utf-8')).hexdigest(),
                'interaction': {k: interact[k] for k in ('contact_kind', 'min_distance_px',
                                                         'wrist_hits', 'crossed')},
                'per_person': {
                    'person_1': {'identity': left, 'description': p1_clauses,
                                 'fallback_fields': p1['fallback_fields'],
                                 'problems': p1.get('problems', []),
                                 'clause_repairs': p1_repairs,
                                 'cache': f"person_cache/{split}/{target['key']}__{left}.json",
                                 'cache_sha256': sha256(OUT / 'person_cache' / split / f"{target['key']}__{left}.json")},
                    'person_2': {'identity': right, 'description': p2_clauses,
                                 'fallback_fields': p2['fallback_fields'],
                                 'problems': p2.get('problems', []),
                                 'clause_repairs': p2_repairs,
                                 'cache': f"person_cache/{split}/{target['key']}__{right}.json",
                                 'cache_sha256': sha256(OUT / 'person_cache' / split / f"{target['key']}__{right}.json")},
                },
                'pose_words': len(semantics.split()),
            })
            out_rows.append(new)
        if not out_rows and args.ids:
            print(f'{split}: no matching rows for --ids; leaving existing bank untouched')
            continue
        prompts_dir = OUT / 'prompts'
        records_dir = OUT / 'records' / split
        prompts_dir.mkdir(parents=True, exist_ok=True)
        records_dir.mkdir(parents=True, exist_ok=True)
        for row in out_rows:
            (records_dir / f"{row['pair_id']}.json").write_text(
                json.dumps(row, indent=2, ensure_ascii=False), encoding='utf-8')
        text = '\n'.join(json.dumps(row, ensure_ascii=False) for row in out_rows) + '\n'
        for name in (f'hi4d_{split}_prompts_v2.jsonl', f'{split}.jsonl'):
            (prompts_dir / name).write_text(text, encoding='utf-8')
        summary['splits'][split] = {
            'rows': len(out_rows), 'skipped': len(skipped),
            'skipped_examples': skipped[:5],
            'bank': str(prompts_dir / f'hi4d_{split}_prompts_v2.jsonl'),
            'bank_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
            'person_fallbacks': sum(1 for r in out_rows
                                    if r['per_person']['person_1']['fallback_fields']
                                    or r['per_person']['person_2']['fallback_fields']),
        }
        print(f"{split}: rows={len(out_rows)} skipped={len(skipped)}")
    report = OUT / 'report' / 'assemble_summary.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('WROTE', report)


def cmd_qc(args):
    rows = read_manifests()
    index, pair_to_target = target_index(rows)
    out_dir = OUT / 'qc'
    out_dir.mkdir(parents=True, exist_ok=True)
    by_pair = {}
    for split, row in rows:
        pair_id = (f"{split}_{row['pair']}_{row['action']}_cam{row['camera_id']}_"
                   f"{int(row['source_frame_id']):06d}_{int(row['target_frame_id']):06d}")
        by_pair[pair_id] = (split, row)
    for pair_id in [p.strip() for p in args.ids.split(',') if p.strip()]:
        split, row = by_pair.get(pair_id, (None, None))
        if row is None:
            print('missing', pair_id)
            continue
        target_key = pair_to_target[pair_id]
        target = index[target_key]
        left = None
        v3rec = V3 / 'records' / split / f'{pair_id}.json'
        if v3rec.is_file():
            left = json.loads(v3rec.read_text(encoding='utf-8')).get('left_actor')
        left = left or 'A'
        right = 'B' if left == 'A' else 'A'
        p1, p2 = load_cache(target_key, split, left), load_cache(target_key, split, right)
        if not p1 or not p2:
            print('no cache for', pair_id)
            continue
        p1_clauses, p1_repairs = repair_arm_cross(p1)
        p2_clauses, p2_repairs = repair_arm_cross(p2)
        p1_clauses, _ = clean_unmeasured(p1_clauses, p1_repairs)
        p2_clauses, _ = clean_unmeasured(p2_clauses, p2_repairs)
        images = [Image.open(row['source_rgb']).convert('RGB'),
                  Image.open(row['target_rgb']).convert('RGB'),
                  Image.open(row['target_pose_combined']).convert('RGB'),
                  Image.open(p1['annotated_png']).convert('RGB'),
                  Image.open(p2['annotated_png']).convert('RGB')]
        labels = ['1 source', '2 target GT', '3 combined', f'4 person1 ({left})', f'5 person2 ({right})']
        import textwrap
        text_lines = [f"{pair_id}  left_actor={left}"]
        for label, person, clauses in (('P1', p1, p1_clauses), ('P2', p2, p2_clauses)):
            sentence = person_sentence('Person ' + label[1], clauses, person['facts'])
            text_lines += textwrap.wrap(f'{label}: {sentence}', width=150)
        tile = 360
        header = 18 + 14 * len(text_lines)
        sheet = Image.new('RGB', (tile * len(images), tile + header), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, (image, label) in enumerate(zip(images, labels)):
            sheet.paste(image.resize((tile, tile)), (i * tile, header))
            draw.text((i * tile + 4, 4), label, fill='black')
        font = font_or_default(11)
        y = 20
        for line in text_lines:
            draw.text((4, y), line, fill='black', font=font)
            y += 14
        path = out_dir / f'{pair_id}.png'
        sheet.save(path)
        print('WROTE', path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    d = sub.add_parser('describe')
    d.add_argument('--ids', default='')
    d.add_argument('--sample', type=int, default=0)
    d.add_argument('--seed', type=int, default=7)
    d.add_argument('--ports', default=','.join(str(p) for p in PORTS))
    d.add_argument('--force', action='store_true')
    d.set_defaults(func=cmd_describe)

    f = sub.add_parser('facts')
    f.add_argument('--ids', required=True)
    f.set_defaults(func=cmd_facts)

    a = sub.add_parser('assemble')
    a.add_argument('--split', default='')
    a.add_argument('--ids', default='')
    a.set_defaults(func=cmd_assemble)

    q = sub.add_parser('qc')
    q.add_argument('--ids', required=True)
    q.set_defaults(func=cmd_qc)

    args = ap.parse_args()
    raise SystemExit(args.func(args) or 0)


if __name__ == '__main__':
    main()
