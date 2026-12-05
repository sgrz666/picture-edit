import numpy as np

from fusion import assign_people, project, refine_translation
from run_cached import NAMES, SLOTS


def test_camera_projection_uses_full_intrinsic_matrix():
    k = np.array([[200., 0, 30], [0, 100., 40], [0, 0, 1.]])
    np.testing.assert_allclose(project(np.array([[1., 2., 4.]]), k), [[80., 90.]])


def test_joint_mapping_matches_existing_dwpose_convention():
    assert dict(zip(SLOTS, NAMES)) == {
        2: 'right_shoulder', 3: 'right_elbow', 4: 'right_wrist',
        5: 'left_shoulder', 6: 'left_elbow', 7: 'left_wrist',
        8: 'right_hip', 9: 'right_knee', 10: 'right_ankle',
        11: 'left_hip', 12: 'left_knee', 13: 'left_ankle',
    }


def test_assignment_refuses_ambiguous_people():
    a = np.zeros((2, 12, 2))
    assert assign_people(a, a, np.ones((2, 12)), 100)[0] is None


def test_assignment_handles_swapped_people():
    a = np.zeros((2, 12, 2))
    a[1, :, 0] = 100
    assert assign_people(a, a[::-1], np.ones((2, 12)), 100)[0] == [1, 0]


def test_refine_rejects_conflicting_or_missing_observations():
    xyz = np.tile([0., 0., 2.], (12, 1))
    k = np.array([[100., 0, 0], [0, 100., 0], [0, 0, 1.]])
    for obs, score in [(np.ones((12, 2)) * 1000, np.ones(12)),
                       (np.zeros((12, 2)), np.zeros(12))]:
        result, info = refine_translation(xyz, obs, score, k, 100, 0.1)
        np.testing.assert_array_equal(result, xyz)
        assert info['status'] == 'unchanged'


def test_refine_translation_is_bounded_and_improves_projection():
    xyz = np.tile([0., 0., 2.], (12, 1))
    k = np.array([[100., 0, 0], [0, 100., 0], [0, 0, 1.]])
    obs = np.tile([4., 0.], (12, 1))
    result, info = refine_translation(xyz, obs, np.ones(12), k, 100, 0.1)
    assert info['status'] == 'refined'
    assert np.linalg.norm(result[0] - xyz[0]) <= 0.100001
    assert abs(result[0, 0] * 50 - 4) < 4
