"""Exact pixels at the native Qwen entry points, including odd-sized photos."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from src.pose_edit.common import canvas_size, letterbox
from src.data.canvas_contract import aspect_preserving, native_pad
from src.pose_control.qwen21_full.dual_data_runtime import pair_canvases
from src.pose_control.qwen21_full.native_v5.spatial_masks import canvas_for


@pytest.mark.parametrize("wh", [(1080,1441),(1080,1440),(1080,1620),(1024,1024),(1601,905),(31,17)])
def test_original_pixels(wh):
    import math
    w,h=wh
    image=Image.fromarray(np.random.default_rng(42).integers(0,256,(h,w,3),dtype=np.uint8))
    size=canvas_size(wh,0)
    assert size==canvas_for((h,w)).canvas_hw[::-1]
    assert all(n%32==0 for n in size)
    side=math.sqrt(size[0]*size[1])
    assert canvas_size(size,side)==size
    ref,meta=letterbox(image,size,native=True)
    assert meta['scale_xy']==[1,1]
    assert ref.crop(meta['content_box']).tobytes()==image.tobytes()
    spec=native_pad((h,w))
    assert spec.unpad(spec.image(image)).tobytes()==image.tobytes()
    assert round(spec.token_valid_coverage().sum().item()*256)==w*h


def test_independent_native_pair_and_stale_manifest():
    a,b={'original_hw':(1441,1080)},{'original_hw':(1051,1713)}
    src,tgt=pair_canvases({},a,b,0,0)
    assert src.canvas_hw==(1472,1088)
    assert tgt.canvas_hw==(1056,1728)
    stale=dict(source_canvas=aspect_preserving(a['original_hw'],max_pixels=512**2).metadata(),
               target_canvas=tgt.metadata())
    with pytest.raises(ValueError,match='Legacy resized'):
        pair_canvases(stale,a,b,0,0)


def test_workflow_defaults():
    for name in ('workflow','workflow-v2','workflow-multiple'):
        cfg=json.loads((Path(__file__).resolve().parents[1]/name/'config.json').read_text(encoding='utf8'))
        assert cfg['resolution']==0
        if name=='workflow-v2':
            assert cfg['canvas_policy']=='native_pad'


def test_old_cache_root_is_not_reused(tmp_path):
    from scripts.data.prepare_v911_single_xhs_10k import main
    (tmp_path/'old.ready.json').write_text('{}')
    for stage in ('screen_faceid','build_frames','encode_qwen','finalize'):
        with pytest.raises(ValueError,match='(?i)native'):
            main(['--stage',stage,'--out-dir',str(tmp_path)])
    assert not (tmp_path/'native_pad_v1.json').exists()
