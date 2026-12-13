"""Offline tests only. No CLI invocation or real image data."""
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/xiaohongshu-dual-single-sample-closed-loop-rollout/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import agy_review
    return agy_review


def result(api):
    rows = []
    for name in api.IDS.values():
        item = dict(id=name)
        for stage, regions in api.strict.PARTS.items():
            item[stage] = {}
            for key in regions:
                obs = dict(evidence="clear", error="none", score=4)
                if stage != "preserve":
                    obs["bbox"] = [10, 20, 55, 78]
                if stage == "structure":
                    obs.update(legs=2, arms=2)
                item[stage][key] = obs
            if stage == "structure":
                item[stage].update(orphan_legs=0, orphan_arms=0)
        item["preserve"]["overall"] = 4
        rows.append(item)
    return dict(candidates=rows, ranking=list(api.IDS.values()))


def test_reorders_group_and_keeps_null_boxes(study):
    data = result(study)
    data["candidates"][0]["structure"]["p2_body"]["legs"] = 3
    data["candidates"][0]["hands"]["p1_left_hand"]["bbox"] = None
    data["candidates"].reverse()
    original = deepcopy(data)
    out = study.decode(data)
    assert data == original
    first = out[47]
    assert first["rank"] == 1 and first["overall"] == 1
    assert first["boxes"]["p1_left_hand"] is None
    assert study.stats(out)["hits"] == [47]
    assert study.box_gallery({"results": {key: out for key in study.MODELS}}).count("<rect ") == 142


@pytest.mark.parametrize("bad", ["missing", "duplicate", "ranking", "inverted", "float"])
def test_invalid_groups_rejected(study, bad):
    data = result(study)
    if bad == "missing":
        data["candidates"].pop()
    elif bad == "duplicate":
        data["candidates"][0]["id"] = "C2"
    elif bad == "ranking":
        data["ranking"][2] = "C1"
    else:
        data["candidates"][0]["face"]["p1_face"]["bbox"] = [4, 5, 2 if bad == "inverted" else 6.2, 7]
    with pytest.raises(ValueError):
        study.decode(data)


def test_missing_image_read_not_success(study):
    model = study.MODELS["neon"]
    meta = dict(requested=model, init={"model":model}, status="SUCCESS", effort="high", code=0,
                session_sha="a"*64, unchanged=True, num_turns=1, calls={})
    with pytest.raises(ValueError, match="unverified"):
        study.check_session(meta, ["C1.png"], "neon")
    meta["calls"]["1"] = dict(tool="read_file", files=["C1.png"], state="DONE")
    study.check_session(meta, ["C1.png"], "neon")
    meta["init"]["model"] = "other"
    with pytest.raises(ValueError):
        study.check_session(meta, ["C1.png"], "neon")
