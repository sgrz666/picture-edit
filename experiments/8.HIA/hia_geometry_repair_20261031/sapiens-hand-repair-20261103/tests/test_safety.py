import importlib.util
from pathlib import Path
import numpy as np
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/hand_policy.py'
spec=importlib.util.spec_from_file_location('hand_policy',path)
policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)


@pytest.mark.parametrize('side,indices', [('left',[15,17,19]),('right',[16,18,20])])
def test_hidden_phase_cannot_change_spine_pelvis_legs_or_opposite_arm(side,indices):
    mask=policy.arm_parameter_mask(side).reshape(21,3)
    assert np.flatnonzero(mask.any(-1)).tolist()==indices
    assert int(mask.sum())==9


@pytest.mark.parametrize('error,drift,finite',[(13.,0.,True),(9.,1.1,True),(float('nan'),0.,True),(9.,0.,False)])
def test_candidate_rejected_on_body_regression_torso_motion_or_nonfinite(error,drift,finite):
    assert not policy.candidate_is_safe(10.,error,drift,finite)


def test_safe_candidate_is_accepted():
    assert policy.candidate_is_safe(10.,9.,0.)
