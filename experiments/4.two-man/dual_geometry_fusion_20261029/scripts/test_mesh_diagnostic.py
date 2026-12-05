import numpy as np
import pytest

from mesh_diagnostic import require_same_image, shift_mesh


def test_same_pixels_accepts_identical_image_and_rejects_changed_pixel():
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    require_same_image(image, image.copy())
    changed = image.copy()
    changed[0, 0, 0] = 1
    with pytest.raises(ValueError, match='image pixels'):
        require_same_image(image, changed)


def test_shift_mesh_preserves_original_and_topology():
    original = {'vertices_cam': np.array([[1., 2., 3.]]), 'faces': np.array([[0, 0, 0]])}
    shifted = shift_mesh(original, np.array([.1, -.2, .3]))
    np.testing.assert_allclose(shifted['vertices_cam'], [[1.1, 1.8, 3.3]])
    np.testing.assert_array_equal(original['vertices_cam'], [[1., 2., 3.]])
    np.testing.assert_array_equal(shifted['faces'], original['faces'])
