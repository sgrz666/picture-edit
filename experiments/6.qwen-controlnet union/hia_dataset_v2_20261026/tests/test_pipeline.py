import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v2_pipeline import raw_hand_alignment, save_png


def test_raw_root_match_does_not_validate_wrong_finger_points():
    mp=np.array([[10+i,10+i*.5] for i in range(21)],float)
    wrong=mp.copy(); wrong[1:]+=100
    assert raw_hand_alignment(wrong,np.ones(21),mp,100)[0] is False
    assert raw_hand_alignment(mp,np.ones(21),mp,100)[0] is True


def test_png_write_is_atomic_on_sync_failure(tmp_path,monkeypatch):
    import v2_pipeline
    target=tmp_path/'image.png'
    def failed_sync(fd): raise OSError('simulated disk sync failure')
    monkeypatch.setattr(v2_pipeline.os,'fsync',failed_sync)
    with pytest.raises(OSError): save_png(target,np.full((20,20,3),100,np.uint8))
    assert not target.exists()


def test_same_png_reuses_verified_output_and_rejects_changed_pixels(tmp_path):
    target=tmp_path/'image.png'; image=np.full((20,20,3),100,np.uint8)
    first=save_png(target,image)
    assert save_png(target,image)==first
    with pytest.raises(RuntimeError): save_png(target,np.zeros_like(image))
