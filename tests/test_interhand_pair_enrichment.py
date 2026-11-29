import numpy as np

from src.pose_control.contact_hand_adapter.interhand import JOINT_ORDER


def test_adapter_view_mask_roundtrips_to_official_interhand_order():
    from scripts.data.enrich_interhand_pairs import adapter_view_to_official

    view = np.zeros((2, 21), dtype=bool)
    view[0, 0] = True
    view[1, 4] = True
    official = adapter_view_to_official(view)
    assert official.shape == (42,)
    assert np.array_equal(official[JOINT_ORDER[0]], view[0])
    assert np.array_equal(official[JOINT_ORDER[1]], view[1])
