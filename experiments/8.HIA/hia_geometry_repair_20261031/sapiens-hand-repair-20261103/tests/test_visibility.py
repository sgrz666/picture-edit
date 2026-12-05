"""Run the same behavioral tests against v2 (red) and the repair (green)."""
import ast
import os
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get('HIA_CLASSIFIER_SOURCE', ROOT/'scripts/hand_policy.py'))
namespace = {'np': np, 'DW_LHAND': slice(92,113), 'DW_RHAND':slice(113,134),
             'LHAND_GOLIATH':set(range(42,62)), 'RHAND_GOLIATH':set(range(21,41))}
tree = ast.parse(SOURCE.read_text(encoding='utf-8-sig'))
functions = [n for n in tree.body if isinstance(n,ast.FunctionDef)
             and (SOURCE.name!='rerefine_hidden_hands_v2.py' or n.name=='classify_both_hands')]
exec(compile(ast.Module(body=functions,type_ignores=[]),str(SOURCE),'exec'),namespace)
classify = namespace['classify_both_hands']


def observations():
    xy=np.full((134,2),500.); c=np.full(134,.1)
    xy[[5,6,7]]=[[650,350],[700,500],[650,600]]
    xy[[2,3,4]]=[[350,350],[300,500],[350,600]]
    xy[[8,11]]=[[400,750],[600,750]]; c[[8,11]]=.9
    j2=np.full((144,2),500.); j2[0]=[500,750]
    j2[[16,18,20]]=xy[[5,6,7]]; j2[[17,19,21]]=xy[[2,3,4]]
    j3=np.zeros((144,3)); kp=np.full((308,2),500.); sc=np.full(308,.1)
    kp[[5,7,62]]=xy[[5,6,7]]; kp[[6,8,41]]=xy[[2,3,4]]
    return {'candidate':xy,'confidence':c,'hand_raw_pose_usable':{}},kp,sc,j2,j3


def test_interacting_visible_hands_do_not_sacrifice_one_side():
    dw,kp,sc,j2,j3=observations()
    dw['candidate'][92:134]=[500,400]; dw['confidence'][92:134]=.8
    dw['candidate'][[7,4]]=[500,400]; dw['confidence'][[7,4]]=.9
    kp[21:63]=[500,400]; sc[21:63]=.8
    dw['hand_raw_pose_usable']={'hand_a':True,'hand_b':True}
    l,_,r,_=classify(dw,kp,sc,j2,j3,1000,1000)
    assert (l,r)==('visible','visible')


def test_localized_wrist_with_missing_fingers_is_not_behind():
    dw,kp,sc,j2,j3=observations()
    dw['confidence'][[5,6,7]]=.8; sc[[5,7,62]]=.8
    l,_,_,_=classify(dw,kp,sc,j2,j3,1000,1000)
    assert l=='wrist_only'


def test_no_hand_evidence_is_unknown_not_an_assertion_of_back_pose():
    dw,kp,sc,j2,j3=observations()
    l,_,r,_=classify(dw,kp,sc,j2,j3,1000,1000)
    assert (l,r)==('unknown','unknown')


def test_closeup_low_confidence_does_not_reset_arm_to_invented_rest_pose():
    dw,kp,sc,j2,j3=observations(); j2[0,1]=950
    l,_,r,_=classify(dw,kp,sc,j2,j3,1000,1000)
    assert (l,r)==('unknown','unknown')


def test_absent_dwpose_observations_preserve_unknown_instead_of_crashing():
    _,kp,sc,j2,j3=observations()
    l,_,r,_=classify({},kp,sc,j2,j3,1000,1000)
    assert (l,r)==('unknown','unknown')


@pytest.mark.parametrize('fid,expected',[
    ('000024_000087',('wrist_only','visible')),
    ('000035_000029',('occluded_candidate','occluded_candidate')),
    ('000035_000036',('occluded_candidate','occluded_candidate')),
    ('000068_000229',('wrist_only','wrist_only')),
    ('000078_000088',('wrist_only','unknown')),
    ('000085_000215',('visible','visible')),
])
def test_real_failure_frame_visibility(fid,expected):
    root=Path(os.environ.get('HIA_OBSERVATIONS',ROOT/'input/observations_1602'))/fid
    obs=np.load(root/'observations.npz')
    dw=json.loads((root/'dwpose.json').read_text())
    l,_,r,_=classify(dw,obs['kp'],obs['scores'],obs['init_j2d'],obs['init_j3d'],int(obs['W']),int(obs['H']))
    assert (l,r)==expected
