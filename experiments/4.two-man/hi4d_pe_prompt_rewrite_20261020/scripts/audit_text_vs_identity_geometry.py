"""Measure, on the whole bank, how often Person 1's own description fits the OTHER person better.

The 72-panel review found 10 records where the words written for Person 1 describe the other
person's limbs. That is a subjective count; this script turns it into a population rate using
evidence the text cannot influence: the per-identity DWPose arrays (`target_pose_{A,B}_npy`).

Method
  * For each record, take the Person-1 zone (person_order's zone split) and read which arm states it
    asserts: raised overhead / horizontal at shoulder height / hanging down at the sides.
  * Compute the same three states for each identity from that identity's own keypoints.
  * Non-degenerate only: score a record when the text asserts at least one state AND the two people's
    state sets actually differ. Otherwise the pixels carry no information and the record is skipped
    and counted, not silently passed.
  * Control: recompute the same statistic after permuting which identity is declared as Person 1.
    If the text is really bound to the right person, the observed mismatch rate must sit well below
    the permuted rate; if they are equal, this metric measures nothing and must not be reported as
    evidence of correctness.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/shangguanrz/project/pic-edit')
from src.pose_control.qwen21_full.native_v5 import person_order as po  # noqa: E402

MANIFESTS = Path('/home/shangguanrz/project/pic-edit/datasets/Hi4D_pilot_v1/final_manifests')
BANKS = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if BANKS is None:
    raise SystemExit('usage: audit_text_vs_identity_geometry.py <dir with prompts/*.jsonl>')

# DWPose body-18 order: 2,3,4 = R shoulder/elbow/wrist, 5,6,7 = L shoulder/elbow/wrist
ARMS = ((2, 3, 4), (5, 6, 7))

RAISED_TXT = re.compile(r'overhead|raised high|raised upward|arm raised|hand\w* (above|overhead)'
                        r'|raised and extended upward|one arm raised', re.I)
HORIZ_TXT = re.compile(r'horizont\w+|extended (out|across) to the side|out to the (left|right) side'
                       r'|extended outward to the side', re.I)
DOWN_TXT = re.compile(r'hanging (down|naturally)|at (his|her|their|the) side|down at the side'
                      r'|arms? (relaxed|down)', re.I)


def arm_states(array):
    """Set of states asserted by the geometry: raised / horizontal / down.

    Joint rows stay index-aligned (DWPose body-18: R shoulder/elbow/wrist = 2/3/4,
    L = 5/6/7, Rhip 8, Lhip 11); zero-filled rows mean "not detected", so they are checked per joint
    instead of being dropped, which would silently remap every index.
    """
    states = set()
    if array is None or len(array) < 12:
        return states
    xy = np.asarray(array, dtype=np.float64)[:, :2]
    valid = ~(np.asarray(array) == 0).all(axis=1) & np.isfinite(xy).all(axis=1)
    for sh, el, wr in ARMS:
        if not (valid[sh] and valid[el] and valid[wr]):
            continue
        shoulder, wrist = xy[sh], xy[wr]
        hip_index = 8 if valid[8] else (11 if valid[11] else None)
        if hip_index is None:
            continue
        torso = abs(float(xy[hip_index, 1] - shoulder[1])) or 1.0
        dy = float(wrist[1] - shoulder[1])
        dx = abs(float(wrist[0] - shoulder[0]))
        if dy < -0.10 * torso:
            states.add('raised')
        elif abs(dy) <= 0.10 * torso and dx >= 0.35 * torso:
            states.add('horizontal')
        elif dy > 0.15 * torso:
            states.add('down')
    return states


def text_states(zone):
    states = set()
    if RAISED_TXT.search(zone):
        states.add('raised')
    if HORIZ_TXT.search(zone):
        states.add('horizontal')
    if DOWN_TXT.search(zone):
        states.add('down')
    return states


def person_zones(text):
    """Every stretch owned by person 1, concatenated.

    The first case-insensitive "person 1" in these prompts is inside the fixed preamble
    ("<image3> guides person 1 on the left in <image1> and <image4> ..."), whose zone ends at the
    next person-2 marker and contains no limb wording at all. Taking only that first match made
    every record look like it asserted nothing -- the same silent-zero trap as reading a field
    that does not exist.
    """
    out = []
    for match in P1.finditer(text or ''):
        nxt = po.PERSON2_MARK.search(text, match.end())
        out.append(text[match.start():nxt.start()] if nxt
                   else text[match.start():match.start() + 700])
    return out


P1 = re.compile(r'Person 1', re.I)
index = {}
for split in ('test', 'val', 'train'):
    path = MANIFESTS / f'pairs_1500_{split}.jsonl'
    if not path.exists():
        continue
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            index[(split, str(row['pair']), row['action'], str(row['camera_id']),
                   int(row['source_frame_id']), int(row['target_frame_id']))] = row


def load_states(key):
    row = index.get(key)
    if row is None:
        return None, 'manifest_row_missing'
    out = {}
    for ident in ('A', 'B'):
        path = row.get(f'target_pose_{ident}_npy')
        if not path or not Path(str(path)).exists():
            return None, f'npy_missing_{ident}'
        try:
            # Same reader shape the production worker uses: a plain .npy, optionally (N, 18, C).
            array = np.load(str(path))
            if array.ndim == 3:
                array = array.reshape(-1, array.shape[-1])
            array = array[:18]
        except Exception as error:
            return None, f'npy_unreadable_{type(error).__name__}'
        out[ident] = arm_states(array)
    return out, None


c = Counter()
flagged = []
scored = []
seen = set()
for bank in sorted(BANKS.glob('prompts/*.jsonl')):
    for line in bank.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r['pair_id'] in seen:
            # The runner keeps several copies of the same split ({split}.jsonl and
            # hi4d_{split}_prompts_v{1,2}.jsonl); counting each would triple the denominators.
            c['duplicate_rows_skipped'] += 1
            continue
        seen.add(r['pair_id'])
        c['rows'] += 1
        key = (r['split'], str(r['pair']), r['action'], str(r['camera_id']),
               int(r['source_frame_id']), int(r['target_frame_id']))
        states, why = load_states(key)
        if states is None:
            c['skip_' + why] += 1
            continue
        text = r.get('compiled_prompt_inference') or ''
        claimed = set()
        for zone in person_zones(text):
            claimed |= text_states(zone)
        if not claimed:
            c['skip_text_asserts_no_arm_state'] += 1
            continue
        if states['A'] == states['B']:
            c['skip_people_geometrically_identical'] += 1
            continue
        declared = r.get('left_actor')
        other = 'B' if declared == 'A' else 'A'
        if declared not in ('A', 'B'):
            c['skip_no_left_actor'] += 1
            continue
        score_same = len(claimed & states[declared]) / len(claimed)
        score_other = len(claimed & states[other]) / len(claimed)
        c['scored'] += 1
        scored.append({'pair_id': r['pair_id'], 'same': score_same, 'other': score_other,
                       'claimed': frozenset(claimed), 'A': states['A'], 'B': states['B'],
                       'declared': declared})
        if score_other > score_same:
            c['TEXT_FITS_OTHER_PERSON'] += 1
            if len(flagged) < 6:
                flagged.append((r['pair_id'], sorted(claimed), sorted(states[declared]),
                                sorted(states[other])))

observed = c['TEXT_FITS_OTHER_PERSON'] / c['scored'] if c['scored'] else None

# Control, measured rather than assumed: break the link between a record's words and its own
# geometry by pairing each claim set with a DIFFERENT record's two people, then apply the same
# predicate. If the observed rate sits at the permuted rate, this metric carries no signal and
# must not be presented as evidence that the binding is correct.
import random
rng = random.Random(20261028)
null_rates = []
for _trial in range(200):
    order = list(range(len(scored)))
    rng.shuffle(order)
    hits = 0
    for i, item in enumerate(scored):
        donor = scored[order[i]]
        other = 'B' if item['declared'] == 'A' else 'A'
        s_same = len(item['claimed'] & donor[item['declared']]) / max(1, len(item['claimed']))
        s_other = len(item['claimed'] & donor[other]) / max(1, len(item['claimed']))
        hits += s_other > s_same
    null_rates.append(hits / len(scored) if scored else 0.0)

c['observed_mismatch_rate'] = round(observed, 4) if observed is not None else None
c['permuted_null_rate_mean'] = round(sum(null_rates) / len(null_rates), 4) if null_rates else None
c['permuted_null_rate_min'] = round(min(null_rates), 4) if null_rates else None
c['permuted_null_rate_max'] = round(max(null_rates), 4) if null_rates else None

print(json.dumps(dict(sorted(c.items())), indent=1, ensure_ascii=False))
print('flagged examples (pair, claimed, declared-person states, other-person states):')
for row in flagged:
    print('  ', row)
if observed is not None:
    print('observed %.3f vs permuted null %.3f  ->  %s' % (
        observed, c['permuted_null_rate_mean'],
        'text is bound to geometry' if observed < c['permuted_null_rate_mean'] * 0.75
        else 'NO SIGNAL from this metric; do not report it as correctness'))
